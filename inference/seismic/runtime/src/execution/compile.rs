//! Compilation and native formation of selected regions. A standalone entry
//! is a one-node composition. Inspection stops at the same emission boundary.

mod checked;
mod contract;
pub use contract::EntryContract;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::Hash;
use std::sync::{Arc, LazyLock, RwLock};

use seismic_codegen::lower::{LoweringContext, LoweringPolicy};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::BackendName;
use seismic_lang::types::DType;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, CheckError, MonomorphError, ParameterKind,
    ParseError, StagedBindings,
};
use seismic_loop_ir::compute::lift::{lift_monomorphized_entry, lower_nat_expr, LiftError};
use seismic_loop_ir::compute::{LoweredOriginTable, LoweredStmtOrigin, OriginRole, SourceOrigin};
use seismic_loop_ir::compute::to_loop_ir::{ContractLoweringDecision, LoweredContraction, LoweringPlan, ReduceLoweringDecision, StatementLoweringDecision};
use seismic_loop_ir::compute::SoftmaxHomomorphism;
use seismic_loop_ir::compute::to_loop_ir::{RingBoundary, RingTransport};
use super::dispatch::{RingAction, RingActionKind};
use seismic_loop_ir::{
    PureExpr, RegionParam, RegionValue, Stmt, StmtId, SymExpr, TensorDecl, TensorId, TensorRole,
    ValId, WorkDomainId,
};
use seismic_native_target::ProgramStatistic;
#[cfg(test)]
use seismic_operand::device_spec::CpuArchKind;
use seismic_operand::device_spec::{DeviceSpec, DialectVersionFloor};
use seismic_schedule::planning::partition::{
    derive_winning_launch_edges, ComposedLaunchUnit, RegionAlternative, RegionRecipe, WinningRegionExecution,
};
use seismic_schedule::planner::CandidateEligibility;
use seismic_schedule::planning::protocol::build_protocol_graph;
use seismic_schedule::planning::providers::{
    ContractMapPayload, ReduceAttentionPayload, ScanWyPayload, TypedOpExecutionPayload,
};
use seismic_schedule::planning::{EntryInstanceId, ProtocolGraph};
use seismic_schedule::verify::verify_artifact;
use seismic_schedule::{
    CompiledArtifact, DispatchGrid,
    ExecutionMapping, PlanBuilder, PlanOptimality, ResolvedLaunchPayload, ResultEdge,
    ScheduleError, ScheduleProgramOptions, ScheduledGraph, ScheduledKernel, ScheduledNode,
    ScheduledNodeKind, SplitReduceRole, SplitReduceSpec, StepNode, ValueResidency,
};
use sha2::{Digest, Sha256};

use crate::artifacts::ArtifactKey;
use crate::compile_bridge::{
    backend_name_from_device_spec, form_lowered_kernels_for_device,
    lower_kernel_to_source,
    plan_scratch_workspace_from_artifact, CompileBridgeError,
    FormationTarget, FormedCompiledRoute, LoweredKernelSource,
};
use crate::compile_cache::{
    compute_artifact_fingerprint, compute_compile_equiv_digest,
    compute_graph_compat_digest, hash_schedule_flags,
    SEISMIC_COMPILER_ABI_VERSION, SEISMIC_COMPILER_BUILD_ID,
};
use seismic_lang::precision::hash_precision_contract;
use crate::native::NativeArtifactIdentity;

use super::dispatch::{
    device_index_cache, DedicatedScratchBuffer, DispatchAuxPlane, DispatchDimParam, DispatchDomain,
    DispatchDimSource, DispatchExternalPortBinding, DispatchLaunch, DispatchLayout,
    DispatchMultiPlaneSpec, DispatchRegionBindings, DispatchRegionDimBinding,
    DispatchRegionScalarBinding, DispatchScalarParam, DispatchScalarSource, DispatchScratchTensorLayout,
    DispatchStepOp, DispatchTensorExtent, DispatchTensorParam, DispatchTensorSource, ExecutableManifest,
    ObligationTemplate, OriginLaunchManifest, RingProjection,
};
use super::{BindObligation, PreparedCompiledKernel, ValidatedIndexCache};

/// Enforce real hardware floor/capability invariants on a validated [`DeviceSpec`].
pub(crate) fn validate_device_spec_floor(spec: &DeviceSpec) -> Result<(), CompilationError> {
    let backend = backend_name_from_device_spec(spec);
    match spec.dialect_floor() {
        DialectVersionFloor::CudaPtx { sm_arch, .. } if sm_arch < 70 => {
            Err(CompilationError::UnsupportedTarget {
                backend,
                reason: format!("unsupported CUDA SM architecture sm_{sm_arch} (minimum sm_70)"),
            })
        }
        DialectVersionFloor::MetalMsl { gpu_family, .. } if gpu_family < 7 => {
            Err(CompilationError::UnsupportedTarget {
                backend,
                reason: format!("unsupported Metal GPU family {gpu_family} (minimum Apple7)"),
            })
        }
        DialectVersionFloor::VulkanSpirv { .. } => {
            if spec.capabilities().subgroup.width_bounds().is_none() {
                return Err(CompilationError::UnsupportedTarget {
                    backend,
                    reason: format!(
                        "invalid Vulkan subgroup_size range in {:?}",
                        spec.capabilities().subgroup
                    ),
                });
            }
            Ok(())
        }
        DialectVersionFloor::CpuIsa { .. } => {
            seismic_codegen::cpu::CpuTarget::from_device_spec(spec)
                .map(|_| ())
                .map_err(|reason| CompilationError::UnsupportedTarget { backend, reason })
        }
        _ => Ok(()),
    }
}

/// Fail-closed error returned by [`compile_for_device`] and [`compile_for_device_with_options`].
#[derive(Clone, Debug)]
pub enum CompilationError {
    UnsupportedTarget {
        backend: BackendName,
        reason: String,
    },
    Parse(ParseError),
    Check(CheckError),
    Monomorph(MonomorphError),
    Lift(LiftError),
    Schedule(ScheduleError),
    Codegen(CompileBridgeError),
}

impl fmt::Display for CompilationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTarget { backend, reason } => {
                write!(f, "unsupported target for {backend:?}: {reason}")
            }
            Self::Parse(e) => write!(f, "parse error: {e:?}"),
            Self::Check(e) => write!(f, "typecheck failed: {e:?}"),
            Self::Monomorph(e) => write!(f, "monomorphization error: {e:?}"),
            Self::Lift(e) => write!(f, "IR lift error: {e}"),
            Self::Schedule(e) => write!(f, "schedule error: {e}"),
            Self::Codegen(e) => write!(f, "production codegen error: {e}"),
        }
    }
}

impl std::error::Error for CompilationError {}

/// Deterministic SHA-256 compile cache key for Seismic compilation, hashing
/// compiler build/ABI identity, source text, entry name, canonicalized
/// [`StagedBindings`] (`spec.stable_digest()`), precision contract, single-owner
/// [`DeviceSpec`] including measured rates and resource topology,
/// and schedule options.
pub fn compile_cache_key_with_history(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    history_tokens: Option<&seismic_measure::pricing::ObservedHistory>,
) -> [u8; 32] {
    compile_cache_key_with_workload(
        source,
        entry_name,
        spec,
        precision,
        device_spec,
        options,
        history_tokens,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compile_cache_key_with_workload(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    history_tokens: Option<&seismic_measure::pricing::ObservedHistory>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
) -> [u8; 32] {
    let base = compile_cache_key(source, entry_name, spec, precision, device_spec, options);
    if history_tokens.is_none() && scan_visits.is_none() {
        return base;
    }
    let mut h = Sha256::new();
    if let Some(history) = history_tokens {
        h.update(b"seismic.compiler.compile-cache.history\0");
        h.update(base);
        h.update(history.digest());
    } else {
        h.update(base);
    }
    if let Some(visits) = scan_visits {
        h.update(b"seismic.compiler.compile-cache.scan_visits\0");
        h.update(visits.digest());
    }
    h.finalize().into()
}

pub fn compile_cache_key(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic.compiler.compile-cache\0");
    h.update(SEISMIC_COMPILER_BUILD_ID.as_bytes());
    h.update(SEISMIC_COMPILER_ABI_VERSION.to_le_bytes());
    h.update((source.len() as u64).to_le_bytes());
    h.update(source.as_bytes());
    h.update((entry_name.len() as u64).to_le_bytes());
    h.update(entry_name.as_bytes());
    h.update(spec.stable_digest());
    hash_precision_contract(&mut h, precision);
    h.update(hash_schedule_flags(options));
    h.update(backend_name_from_device_spec(device_spec).as_str().as_bytes());
    // A hit skips selection. Identical ISA permission does not make two
    // resource hierarchies or calibrations interchangeable. The derived wire
    // representation covers new target fields without a parallel field list.
    h.update(postcard::to_allocvec(device_spec).expect("a validated target serializes"));
    h.finalize().into()
}

pub(crate) struct CompiledRegion {
    precision: PrecisionContract,
    artifact: Arc<seismic_schedule::CompiledArtifact>,
    lowered_kernels: Vec<LoweredKernelSource>,
    bind_obligations: Vec<super::BindObligation>,
    protocol_graph: seismic_schedule::planning::ProtocolGraph,
    channel_abis: Vec<(seismic_loop_ir::compute::RingId, super::ChannelAbi)>,
    dispatch_layout: Arc<DispatchLayout>,
}

/// Live selections belong to their opening, including its objective and
/// driver observations. Closing the opening retires the entire authority.
#[derive(Default)]
pub(crate) struct OpenedSelections(RwLock<HashMap<[u8; 32], Arc<OpenedSelection>>>);

struct OpenedSelection {
    experiment_program: Option<usize>,
    body: Arc<CompiledRegion>,
    execution: [u8; 32],
    identity: NativeArtifactIdentity,
    reports: Option<Arc<[seismic_schedule::planner::FormedKernelResources]>>,
}

/// Deterministic FIFO-bounded map so process-global caches cannot grow without
/// bound across long-running serving or multi-scenario verification runs.
struct BoundedMap<K, V> {
    map: HashMap<K, V>,
    order: VecDeque<K>,
    max_entries: usize,
}

impl<K, V> BoundedMap<K, V>
where
    K: Eq + Hash + Clone,
{
    fn new(max_entries: usize) -> Self {
        assert!(max_entries > 0, "BoundedMap max_entries must be positive");
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            max_entries,
        }
    }

    fn get(&self, key: &K) -> Option<&V> {
        self.map.get(key)
    }

    fn get_or_insert_with(&mut self, key: K, make: impl FnOnce() -> V) -> &V {
        if !self.map.contains_key(&key) {
            while self.map.len() >= self.max_entries {
                let evicted = self
                    .order
                    .pop_front()
                    .expect("BoundedMap invariant: order and map lengths must match");
                let removed = self.map.remove(&evicted);
                debug_assert!(removed.is_some());
            }
            self.order.push_back(key.clone());
            self.map.insert(key.clone(), make());
        }
        self.map.get(&key).expect("BoundedMap key verified or inserted")
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        debug_assert_eq!(self.map.len(), self.order.len());
        self.map.len()
    }
}

const INSPECTION_CACHE_CAP: usize = 1024;
const LIFT_CACHE_CAP: usize = 2048;

/// Inspection shares only inert bodies. A hit cannot issue a live selection.
static INSPECTION_CACHE: LazyLock<RwLock<BoundedMap<[u8; 32], Arc<CompiledRegion>>>> =
    LazyLock::new(|| RwLock::new(BoundedMap::new(INSPECTION_CACHE_CAP)));

/// Kernel bindings and launch identities for a sealed program. Only kernels
/// formed on an opened device have a runnable route. Inspection retains the
/// emitted code and layout for binding and resource analysis.
pub struct FormedCompiledKernel {
    pub(super) experiment_program: Option<usize>,
    prepared: PreparedCompiledKernel,
    route: FormedCompiledRoute,
    launch_keys: Vec<ArtifactKey>,
    launch_stats: Vec<Vec<ProgramStatistic>>,
    artifact_identity: NativeArtifactIdentity,
    /// Formed against an enclosing step's selected wires and synchronization.
    /// Such an image may issue only as a member of that selection.
    pub(super) step_only: bool,
    pub(super) launch_identity: std::sync::OnceLock<super::step_graph::LaunchIdentity>,
}

impl FormedCompiledKernel {
    /// A cached body can occur at several positions and in several selected
    /// generations. Keep its handles but bind evidence to this occurrence.
    pub(super) fn for_experiment(&self, program: usize) -> Self {
        Self {
            experiment_program: Some(program),
            prepared: self.prepared.clone(),
            route: self.route.clone(),
            launch_keys: self.launch_keys.clone(),
            launch_stats: self.launch_stats.clone(),
            artifact_identity: self.artifact_identity.clone(),
            step_only: self.step_only,
            launch_identity: self.launch_identity.clone(),
        }
    }

    /// True only when an explicitly selected user shader implements the entry.
    pub fn is_native(&self) -> bool {
        self.prepared.artifact().is_authored()
    }

    pub fn prepared(&self) -> &PreparedCompiledKernel {
        &self.prepared
    }

    pub(crate) fn route(&self) -> &FormedCompiledRoute {
        &self.route
    }

    pub(crate) fn is_inspection(&self) -> bool {
        matches!(self.route, FormedCompiledRoute::Inspection)
    }

    pub fn launch_keys(&self) -> &[ArtifactKey] {
        &self.launch_keys
    }

    #[cfg(test)]
    pub(crate) fn into_with_decoded_weight_fits_f16_buffers(self, ordinals: Vec<usize>) -> Self {
        let mut layout = self.prepared.dispatch_layout().clone();
        if let Some(ref mut manifest) = layout.manifest {
            for &ord in &ordinals {
                if let Some(tp) = layout.tensor_params.iter().find(|tp| tp.buffer_ordinal == ord) {
                    let ob = seismic_schedule::planning::region_compose::ProofObligation::DecodedWeightFitsF16 {
                        origin: format!("{}::test_override", self.prepared.entry_name()),
                        tensor: tp.tensor_id,
                    };
                    if !manifest.proof_obligations.contains(&ob) {
                        manifest.proof_obligations.push(ob);
                    }
                }
            }
        }
        layout.decoded_weight_fits_f16_buffers = ordinals;
        let prepared = PreparedCompiledKernel::from_compiled(
            self.prepared.entry_name().to_owned(),
            self.prepared.bindings().clone(),
            self.prepared.precision().clone(),
            self.prepared.target(),
            Arc::clone(self.prepared.artifact()),
            self.prepared.lowered_kernels().to_vec(),
            self.prepared.bind_obligations().to_vec(),
            self.prepared.protocol_graph().clone(),
            self.prepared.channel_abis().to_vec(),
            Arc::new(layout),
            Arc::clone(self.prepared.index_cache()),
        );
        Self {
            prepared,
            launch_identity: std::sync::OnceLock::new(),
            ..self
        }
    }

    pub fn launch_stats(&self) -> &[Vec<ProgramStatistic>] {
        &self.launch_stats
    }

    pub fn artifact_identity(&self) -> &NativeArtifactIdentity {
        &self.artifact_identity
    }
}

/// Execution row-count regime (`M`) used to specialize Seismic kernel
/// scheduling (e.g. `StreamingVector` + serial recurrent scan for `Decode`,
/// multi-row warp for `Verify`, and Tensor Core `MatrixUnit` MMA + WY chunked
/// recurrent scan for `Prefill`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowRegime {
    /// Unconstrained / general regime (uses the device profile's default `batch_m`).
    #[default]
    General,
    /// Single-token autoregressive decode (`M = 1`, served row range `1..2`).
    Decode,
    /// Multi-row decode or speculative verification (`2 <= M <= 16`, served row range `2..17`).
    Verify,
    /// Prompt prefill (`M >= 17`, served row range `17..2049`, representative `M = 2048`).
    Prefill,
}

impl RowRegime {
    /// Half-open served row range forwarded to
    /// [`ScheduleProgramOptions::with_row_range`], or `None` for [`Self::General`].
    pub const fn served_row_range(self) -> Option<std::ops::Range<u64>> {
        match self {
            Self::General => None,
            Self::Decode => Some(1..2),
            Self::Verify => Some(2..17),
            Self::Prefill => Some(17..2049),
        }
    }

    /// A single specialized entry prices its actual M instead of the
    /// representative count for the full served regime. Both measurement
    /// and ordinary preparation resolve that intersection here.
    pub(crate) fn entry_options(
        self,
        device: &DeviceSpec,
        bindings: &StagedBindings,
        precision: &PrecisionContract,
    ) -> Result<ScheduleProgramOptions, CompilationError> {
        let options = self.apply_to_options(
            ScheduleProgramOptions::for_device(device).with_precision(precision.clone()),
        );
        let Some(&m) = bindings.known_dims.get("M") else {
            return Ok(options);
        };
        let rows = u64::from(m);
        if self.served_row_range().is_some_and(|range| !range.contains(&rows)) {
            return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
                detail: format!("M={rows} is outside the {self:?} row regime"),
            }));
        }
        // Zero is a valid logical extent, outside the nonempty scheduling
        // range type. Its exact value is still a staged dimension fact.
        Ok(if rows == 0 { options } else { options.with_row_range(rows..rows + 1) })
    }

    /// Apply this regime's served row range to `options`.
    pub fn apply_to_options(self, options: ScheduleProgramOptions) -> ScheduleProgramOptions {
        match self.served_row_range() {
            Some(range) => options.with_row_range(range),
            None => options,
        }
    }
}

/// Compile and form a Seismic kernel directly through an opened device's
/// [`DeviceSpec`], unified compile cache (keyed by [`StagedBindings`] and
/// [`RowRegime`]), and [`crate::formation::ProgramFormer`].
pub fn form_for_device(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
) -> Result<FormedCompiledKernel, CompilationError> {
    form_for_device_with_regime(
        device,
        source,
        entry_name,
        spec,
        precision,
        RowRegime::General,
    )
}

/// Compile and form a Seismic kernel specialized for an explicit
/// [`RowRegime`] (`Decode` / `Verify` / `Prefill` / `General`).
pub fn form_for_device_with_regime(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    regime: RowRegime,
) -> Result<FormedCompiledKernel, CompilationError> {
    form_for_device_with_regime_and_history(
        device,
        source,
        entry_name,
        spec,
        precision,
        regime,
        None,
    )
}

/// Compile and form a Seismic kernel specialized for an explicit
/// [`RowRegime`] and optional observed KV history depth.
pub fn form_for_device_with_regime_and_history(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    regime: RowRegime,
    history_tokens: Option<&seismic_measure::pricing::ObservedHistory>,
) -> Result<FormedCompiledKernel, CompilationError> {
    form_for_device_with_regime_and_workload(
        device,
        source,
        entry_name,
        spec,
        precision,
        regime,
        history_tokens,
        None,
    )
}

/// Compile and form a Seismic kernel specialized for an explicit
/// [`RowRegime`], optional observed KV history depth, and optional ragged
/// recurrent scan visits.
#[allow(clippy::too_many_arguments)]
pub fn form_for_device_with_regime_and_workload(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    regime: RowRegime,
    history_tokens: Option<&seismic_measure::pricing::ObservedHistory>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
) -> Result<FormedCompiledKernel, CompilationError> {
    let device_spec = device.device_spec();
    let options = regime.entry_options(device_spec, spec, &precision)?;
    form_for_device_with_options_and_workload(
        device,
        source,
        entry_name,
        spec,
        precision,
        device_spec,
        &options,
        history_tokens,
        scan_visits,
    )
}

/// Compile and form a Seismic kernel with explicit [`DeviceSpec`] and
/// [`ScheduleProgramOptions`] through `device`'s [`crate::formation::ProgramFormer`].
pub fn form_for_device_with_options(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> Result<FormedCompiledKernel, CompilationError> {
    form_for_device_with_options_and_workload(
        device,
        source,
        entry_name,
        spec,
        precision,
        device_spec,
        options,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn form_for_device_with_options_and_workload(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    history_tokens: Option<&seismic_measure::pricing::ObservedHistory>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
) -> Result<FormedCompiledKernel, CompilationError> {
    if device_spec != device.device_spec().as_ref() {
        return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
            detail: "live selection requires the opened device profile".into(),
        }));
    }
    validate_device_spec_floor(device_spec)?;
    let request = compile_cache_key_with_workload(
        source, entry_name, spec, &precision, device_spec, options, history_tokens, scan_visits,
    );
    let cache = &device.selections.0;
    let hit = cache.read().expect("selection cache poisoned").get(&request).cloned();
    let seed = if let Some(cached) = hit {
        let prepared = cached.body.prepare(entry_name, spec, device_spec, device_index_cache(device));
        match form_prepared(FormationTarget::Opened(device), prepared) {
            Ok(mut kernel) => {
                // Reload must reproduce both the image and the driver report.
                if kernel.artifact_identity() == &cached.identity
                    && kernel.route.cuda_reports() == cached.reports.as_ref()
                {
                    kernel.experiment_program = cached.experiment_program;
                    return Ok(kernel);
                }
                Some((cached.execution, super::step_graph::builder::EntryBody {
                    body: Arc::clone(&cached.body), kernel,
                }))
            }
            // A stale selection cannot hide a newly admissible rival.
            Err(CompilationError::Codegen(CompileBridgeError::Driver(
                crate::compile_bridge::DriverFormationError::Rejected(_),
            ))) => None,
            Err(err) => return Err(err),
        }
    } else {
        None
    };
    let (execution, entry) = super::step_graph::builder::form_live_entry_with_workload(
        device, source, entry_name, spec, &precision, options, history_tokens, scan_visits, seed,
    )?;
    let selection = OpenedSelection {
        experiment_program: entry.kernel.experiment_program,
        body: entry.body,
        execution,
        identity: entry.kernel.artifact_identity().clone(),
        reports: entry.kernel.route.cuda_reports().cloned(),
    };
    cache.write().expect("selection cache poisoned").insert(request, Arc::new(selection));
    Ok(entry.kernel)
}

pub(crate) fn form_prepared(
    target: FormationTarget<'_>,
    prepared: PreparedCompiledKernel,
) -> Result<FormedCompiledKernel, CompilationError> {
    let (route, launch_keys, launch_stats, artifact_identity) = form_lowered_kernels_for_device(
        target,
        prepared.lowered_kernels(),
        prepared.entry_name(),
        prepared.artifact().target(),
        prepared.artifact().is_authored(),
    )
    .map_err(CompilationError::Codegen)?;
    if let Some(reports) = route.cuda_reports() {
        // Witness/compiler-proof contradictions (dispatch count, block threads,
        // dynamic shared memory, or non-generated barrier emission) are hard
        // invariant violations and MUST panic rather than downgrade to Rejected.
        // Only a genuine driver residency ceiling returns Rejected.
        let layout = &prepared.dispatch_layout().launches;
        assert_eq!(layout.len(), reports.len(), "one loaded function per dispatch");
        let mut kernels = prepared.artifact().step_graph().nodes().iter().filter_map(|node| {
            if let StepNode::Kernel(kernel) = node { Some(kernel) } else { None }
        });
        for (i, (launch, report)) in layout.iter().zip(reports.iter()).enumerate() {
            assert_eq!(launch.block.into_iter().try_fold(1u32, u32::checked_mul), Some(report.block_threads));
            assert_eq!(launch.dynamic_smem_bytes, report.dynamic_shared_bytes);
            if !prepared.artifact().is_authored() {
                let kernel = kernels.next().expect("one scheduled kernel per dispatch");
                assert!(matches!(report.emission, seismic_schedule::planner::BarrierEmission::Generated(_)));
                let required = kernel.required_min_ctas_per_sm();
                if report.max_blocks_per_sm.get() < required {
                    return Err(CompilationError::Codegen(CompileBridgeError::Driver(
                        crate::compile_bridge::DriverFormationError::Rejected(crate::compile_bridge::RejectedLaunch {
                            entry: prepared.entry_name().into(),
                            launch: i,
                            detail: format!("{} active blocks per SM below {required}", report.max_blocks_per_sm),
                        }),
                    )));
                }
            }
        }
    }
    let kernel = FormedCompiledKernel {
        experiment_program: None,
        step_only: false,
        prepared,
        route,
        launch_keys,
        launch_stats,
        artifact_identity,
        launch_identity: std::sync::OnceLock::new(),
    };
    if let FormationTarget::Opened(device) = target {
        if let Some(log) = &device.qualification {
            if kernel.prepared().artifact().is_authored() {
                log.register(device, &kernel, std::iter::empty(), None);
            }
        }
        device.formation_trace.record(&kernel);
    }
    Ok(kernel)
}

/// Single end-to-end Seismic compilation entry point from source text directly to
/// a sealed [`PreparedCompiledKernel`] using the real opened device's [`DeviceSpec`]
/// and our ONE production `CompiledArtifact` + `compile_bridge::lower_kernel_to_source` pipeline.
pub fn compile_for_device(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_spec: &DeviceSpec,
) -> Result<PreparedCompiledKernel, CompilationError> {
    compile_for_device_with_regime(
        source,
        entry_name,
        spec,
        precision,
        device_spec,
        RowRegime::General,
    )
}

/// Compile an explicitly selected singleton through the same port, ABI,
/// scratch and emission pipeline as the normal entry. This bypasses the
/// compile cache so experiments cannot alter the production selection.
#[cfg(feature = "fixtures")]
pub fn inspect_selected_entry(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
    device: &DeviceSpec,
    regime: RowRegime,
    select: impl FnOnce(
        &seismic_schedule::planning::ComposedRegion,
        &ScheduleProgramOptions,
    ) -> WinningRegionExecution,
) -> Result<PreparedCompiledKernel, CompilationError> {
    validate_device_spec_floor(device)?;
    let options = regime.entry_options(device, spec, precision)?;
    let body = super::step_graph::builder::compile_selected_entry(
        source, entry_name, spec, precision, device, &options, select,
    )?;
    Ok(body.prepare(entry_name, spec, device, Arc::new(ValidatedIndexCache::new())))
}

/// End-to-end Seismic compilation entry point specialized for an explicit
/// [`RowRegime`] (`Decode` / `Verify` / `Prefill` / `General`).
pub fn compile_for_device_with_regime(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_spec: &DeviceSpec,
    regime: RowRegime,
) -> Result<PreparedCompiledKernel, CompilationError> {
    let options = regime.entry_options(device_spec, spec, &precision)?;
    compile_for_device_with_options(source, entry_name, spec, precision, device_spec, &options)
}

/// End-to-end Seismic compilation entry point with explicit production
/// [`ScheduleProgramOptions`] driven by the real opened device's [`DeviceSpec`].
pub fn compile_for_device_with_options(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> Result<PreparedCompiledKernel, CompilationError> {
    compile_cached_entry(
        source,
        entry_name,
        spec,
        precision,
        device_spec,
        options,
        Arc::new(ValidatedIndexCache::new()),
    )
}

pub(crate) fn compile_cached_entry(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    index_cache: Arc<ValidatedIndexCache>,
) -> Result<PreparedCompiledKernel, CompilationError> {
    prepare_entry(EntrySource::Program(source), entry_name, spec, precision,
                  device_spec, options, index_cache)
}

#[derive(Clone, Copy)]
pub(crate) enum EntrySource<'a> {
    Program(&'a str),
    Authored(super::native::AuthoredEntry<'a>),
}

impl EntrySource<'_> {
    pub(crate) fn source(&self) -> &str {
        match self {
            Self::Program(src) => src,
            Self::Authored(entry) => entry.program.source(),
        }
    }
}

pub(super) fn prepare_entry(
    source: EntrySource<'_>,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    index_cache: Arc<ValidatedIndexCache>,
) -> Result<PreparedCompiledKernel, CompilationError> {
    validate_device_spec_floor(device_spec)?;
    let mut cache_key =
        compile_cache_key(source.source(), entry_name, spec, &precision, device_spec, options);
    if let EntrySource::Authored(entry) = source {
        let mut h = Sha256::new();
        entry.hash_into(&mut h);
        h.update(cache_key);
        cache_key = h.finalize().into();
    }
    let hit = INSPECTION_CACHE.read().expect("compile cache poisoned").get(&cache_key).cloned();
    let cached = match hit {
        Some(body) => body,
        None => {
            let compiled = super::step_graph::builder::compile_entry(
                source, entry_name, spec, &precision, device_spec, options,
            )?;
            INSPECTION_CACHE.write().expect("compile cache poisoned")
                .get_or_insert_with(cache_key, || Arc::new(compiled))
                .clone()
        }
    };
    Ok(cached.prepare(entry_name, spec, device_spec, index_cache))
}

impl CompiledRegion {
    pub(crate) fn prepare(
        &self, entry_name: &str, spec: &StagedBindings,
        device_spec: &DeviceSpec,
        index_cache: Arc<ValidatedIndexCache>,
    ) -> PreparedCompiledKernel {
        PreparedCompiledKernel::from_compiled(
            entry_name.to_owned(), spec.clone(), self.precision.clone(),
            backend_name_from_device_spec(device_spec),
            Arc::clone(&self.artifact), self.lowered_kernels.clone(),
            self.bind_obligations.clone(), self.protocol_graph.clone(),
            self.channel_abis.clone(), Arc::clone(&self.dispatch_layout), index_cache,
        )
    }
}

fn collect_sym_expr_params(expr: &SymExpr, out: &mut HashSet<ValId>) {
    match expr {
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
        SymExpr::Param(vid) => {
            out.insert(*vid);
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            collect_sym_expr_params(a, out);
            collect_sym_expr_params(b, out);
        }
    }
}

/// Return the single unsolved `ValId` in an invertible extent expression
/// (`Param`, `Add`, `Sub`, `Mul`) when every other `ValId` in `expr` is
/// already in `solved`, matching `dispatch::try_solve_sym_extent`.
fn try_solve_extent_param(expr: &SymExpr, solved: &HashSet<ValId>) -> Option<ValId> {
    match expr {
        SymExpr::Param(vid) => (!solved.contains(vid)).then_some(*vid),
        SymExpr::Add(a, b) | SymExpr::Sub(a, b) | SymExpr::Mul(a, b) => {
            let mut a_vars = HashSet::new();
            let mut b_vars = HashSet::new();
            collect_sym_expr_params(a, &mut a_vars);
            collect_sym_expr_params(b, &mut b_vars);
            let a_known = a_vars.iter().all(|v| solved.contains(v));
            let b_known = b_vars.iter().all(|v| solved.contains(v));
            if a_known && !b_known {
                try_solve_extent_param(b, solved)
            } else if b_known && !a_known {
                try_solve_extent_param(a, solved)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn collect_view_domain_params(
    domain: &seismic_lang::program::ViewDomain,
    arena: &seismic_lang::expr::ExprArena,
    sym_map: &HashMap<seismic_lang::expr::SymbolId, SymExpr>,
    out: &mut HashSet<ValId>,
) {
    match domain {
        seismic_lang::program::ViewDomain::Rectangular(dims) => {
            for &d in dims {
                if let Ok(se) = lower_nat_expr(d, arena, sym_map) {
                    collect_sym_expr_params(&se, out);
                }
            }
        }
        seismic_lang::program::ViewDomain::Segmented {
            outer, inner_bound, ..
        } => {
            for &d in outer {
                if let Ok(se) = lower_nat_expr(d, arena, sym_map) {
                    collect_sym_expr_params(&se, out);
                }
            }
            if let Ok(se) = lower_nat_expr(*inner_bound, arena, sym_map) {
                collect_sym_expr_params(&se, out);
            }
        }
        seismic_lang::program::ViewDomain::Chained { segments } => {
            for seg in segments {
                collect_view_domain_params(seg, arena, sym_map, out);
            }
        }
    }
}

/// Derive structural multi-plane KV packing geometry (`codes` + `coeffs`)
/// directly from `seismic_lang::registry::multi_plane_projection` with zero
/// representation-name matching.
fn multi_plane_kv_spec(
    repr: seismic_lang::ids::RepresentationId,
) -> Option<DispatchMultiPlaneSpec> {
    let proj = seismic_lang::registry::multi_plane_projection(repr)?;
    Some(DispatchMultiPlaneSpec {
        codes_elems_per_u32: proj.elems_per_word,
        group: proj.group,
        coeffs_per_group: proj.coeffs_per_group,
    })
}

fn collect_specialized_extent_bounds(
    kernels: &[&seismic_schedule::ScheduledKernel],
) -> Vec<(SymExpr, u32)> {
    let mut bounds: Vec<(SymExpr, u32)> = Vec::new();
    let mut push_bound = |sym: &SymExpr, cap: u32| {
        let simp = sym.simplify();
        if let SymExpr::Const(_) = simp {
            return;
        }
        if !bounds.iter().any(|(s, c)| *s == simp && *c == cap) {
            bounds.push((simp, cap));
        }
    };
    for k in kernels {
        if let Some(split) = k.online_softmax_split() {
            if let Some(plan) = split.decode_plan() {
                if plan.w_proven_within_cap {
                    push_bound(&split.w_extent, plan.w_cap);
                }
            }
        }
        if let Some((w_sym, w_cap)) = k.known_head_dim_w() {
            if *w_cap <= seismic_schedule::DECODE_W_FAST_CAP {
                push_bound(w_sym, *w_cap);
            }
        }
    }
    bounds
}

fn collect_decoded_weight_fits_f16_buffers(
    entry_name: &str,
    artifact: &seismic_schedule::CompiledArtifact,
    kernels: &[&ScheduledKernel],
    tensor_ordinals: &HashMap<TensorId, usize>,
) -> Result<Vec<usize>, CompilationError> {
    let mut ordinals = Vec::new();
    for req in artifact
        .bind_requirements()
        .iter()
        .chain(kernels.iter().flat_map(|k| k.bind_requirements().iter()))
    {
        if req.requirement == seismic_operand::BindRequirement::DecodedWeightFitsF16 {
            let &ord = tensor_ordinals.get(&req.tensor).ok_or_else(|| {
                CompilationError::Codegen(CompileBridgeError::AbiMismatch {
                    entry_name: entry_name.to_owned(),
                    detail: format!(
                        "DecodedWeightFitsF16 required on tensor {:?} with no ABI buffer ordinal",
                        req.tensor
                    ),
                })
            })?;
            ordinals.push(ord);
        }
    }
    ordinals.sort_unstable();
    ordinals.dedup();
    Ok(ordinals)
}

/// A staged dimension is bound directly by DispatchDimParam before shape
/// solving. Keep every other equality on its original ABI symbols, even
/// when composition replaced their uses by one canonical representative.
fn collect_wire_obligations(
    facts: &seismic_loop_ir::compute::EntryValFacts,
    obligations: &[seismic_schedule::planning::ProofObligation],
    manifest: &mut Vec<seismic_schedule::planning::ProofObligation>,
) {
    use seismic_schedule::planning::ProofObligation;
    for ob in obligations {
        if matches!(ob, ProofObligation::DimEqual {
            lhs: SymExpr::Param(id), rhs: SymExpr::Const(n), ..
        } if facts.known_consts.get(id).copied().map(i64::from) == Some(*n)) {
            // Do not turn an otherwise dead absent port into a runtime argument.
            continue;
        }
        if !manifest.contains(ob) {
            manifest.push(ob.clone());
        }
    }
}

fn collect_proof_obligation_params(
    obligations: &[seismic_schedule::planning::region_compose::ProofObligation],
    out: &mut HashSet<ValId>,
) {
    use seismic_schedule::planning::region_compose::ProofObligation;
    for ob in obligations {
        match ob {
            ProofObligation::ExtentAtMost { expr, .. } => {
                collect_sym_expr_params(expr, out);
            }
            ProofObligation::DimEqual { lhs, rhs, .. } => {
                collect_sym_expr_params(lhs, out);
                collect_sym_expr_params(rhs, out);
            }
            ProofObligation::AlignedOrigin { .. }
            | ProofObligation::AlignedStride { .. }
            | ProofObligation::DecodedWeightFitsF16 { .. }
            | ProofObligation::NoAlias { .. } => {}
        }
    }
}

/// Compute the checked physical byte span of a (possibly strided) tensor view
/// from `extents`, `strides`, and `elem_bytes`:
/// - Any zero (or negative) extent produces `0` bytes.
/// - For non-empty strided views, computes
///   `(1 + sum_i max(extent_i - 1, 0) * max(stride_i, 0)) * elem_bytes`
///   gated by `non_empty = prod_i min(max(extent_i, 0), 1)`, so overlapping
///   strided scratch views (e.g. `f32 [2, 2]` with element strides `[4, 1]`
///   touching bytes `0..24`) never underestimate their span.
/// - Falls back to dense `prod_i max(extent_i, 0) * elem_bytes` only when
///   `strides` is absent/mismatched.
fn compute_scratch_physical_byte_span(
    extents: &[SymExpr],
    strides: &[SymExpr],
    elem_bytes: u64,
) -> SymExpr {
    let elem_bytes_i64 = i64::try_from(elem_bytes).unwrap_or(i64::MAX);
    let elem_bytes_expr = SymExpr::Const(elem_bytes_i64);
    if extents.is_empty() {
        return elem_bytes_expr;
    }
    if strides.len() == extents.len() {
        let mut non_empty = SymExpr::Const(1);
        for ext in extents {
            let ext_s = ext.simplify();
            if matches!(ext_s, SymExpr::Const(c) if c <= 0) {
                return SymExpr::Const(0);
            }
            if !matches!(ext_s, SymExpr::Const(c) if c >= 1) {
                let is_pos = SymExpr::Min(
                    Box::new(SymExpr::Max(Box::new(ext_s), Box::new(SymExpr::Const(0)))),
                    Box::new(SymExpr::Const(1)),
                )
                .simplify();
                non_empty = SymExpr::Mul(Box::new(non_empty), Box::new(is_pos)).simplify();
            }
        }
        let mut max_elem_offset = SymExpr::Const(0);
        for (ext, stride) in extents.iter().zip(strides.iter()) {
            let ext_minus_1 = SymExpr::Max(
                Box::new(SymExpr::Sub(
                    Box::new(ext.clone()),
                    Box::new(SymExpr::Const(1)),
                )),
                Box::new(SymExpr::Const(0)),
            )
            .simplify();
            let stride_nonneg =
                SymExpr::Max(Box::new(stride.clone()), Box::new(SymExpr::Const(0))).simplify();
            let term = SymExpr::Mul(Box::new(ext_minus_1), Box::new(stride_nonneg)).simplify();
            max_elem_offset = SymExpr::Add(Box::new(max_elem_offset), Box::new(term)).simplify();
        }
        let span_elems = SymExpr::Add(Box::new(max_elem_offset), Box::new(SymExpr::Const(1)))
            .simplify();
        let raw_bytes = SymExpr::Mul(Box::new(span_elems), Box::new(elem_bytes_expr)).simplify();
        SymExpr::Mul(Box::new(non_empty), Box::new(raw_bytes)).simplify()
    } else {
        let mut elems = SymExpr::Const(1);
        for ext in extents {
            let ext_s = ext.simplify();
            if matches!(ext_s, SymExpr::Const(c) if c <= 0) {
                return SymExpr::Const(0);
            }
            let ext_nonneg =
                SymExpr::Max(Box::new(ext_s), Box::new(SymExpr::Const(0))).simplify();
            elems = SymExpr::Mul(Box::new(elems), Box::new(ext_nonneg)).simplify();
        }
        SymExpr::Mul(Box::new(elems), Box::new(elem_bytes_expr)).simplify()
    }
}

/// Collect layout and exact backing-placement metadata for exclusively-internal
/// `TensorRole::Scratch` tensors (excluding any scratch view that aliases an
/// external/non-scratch storage) so single-owner manifest validation in
/// `dispatch.rs` can enforce `AlignedOrigin`, `AlignedStride`, and `NoAlias`
/// fail-closed without requiring external caller arguments.
fn collect_scratch_tensor_layouts(
    tensors: &[TensorDecl],
    lowering_ctx: &LoweringContext,
) -> Vec<DispatchScratchTensorLayout> {
    let non_scratch_storages: HashSet<seismic_loop_ir::StorageId> = tensors
        .iter()
        .filter(|d| d.role != TensorRole::Scratch)
        .map(|d| d.view.storage)
        .collect();
    tensors
        .iter()
        .filter(|d| d.role == TensorRole::Scratch && !non_scratch_storages.contains(&d.view.storage))
        .map(|d| {
            let elem_bytes = u64::from(d.view.decoded_dtype.bytes().max(1));
            let slot_offset = lowering_ctx
                .abi
                .tensor_byte_offsets
                .get(&d.id)
                .cloned()
                .unwrap_or(SymExpr::Const(0));
            let effective_byte_offset = SymExpr::Add(
                Box::new(slot_offset),
                Box::new(d.view.byte_offset.clone()),
            )
            .simplify();
            let byte_len =
                compute_scratch_physical_byte_span(&d.view.extents, &d.view.strides, elem_bytes);
            DispatchScratchTensorLayout {
                tensor_id: d.id,
                storage_id: d.view.storage,
                buffer_ordinal: lowering_ctx.abi.tensor_ordinals.get(&d.id).copied(),
                elem_bytes,
                effective_byte_offset,
                byte_len,
                strides: d.view.strides.clone(),
            }
        })
        .collect()
}

fn param_expected_aux_planes(kind: &seismic_lang::program::types::ParameterKind) -> usize {
    match kind {
        seismic_lang::program::types::ParameterKind::View(vt) => match &vt.elem {
            seismic_lang::program::types::ViewElem::MultiPlane(mp) => mp.planes.len().saturating_sub(1),
            seismic_lang::program::types::ViewElem::Packed(repr)
                if multi_plane_kv_spec(*repr).is_some() =>
            {
                1
            }
            _ => 0,
        },
        _ => 0,
    }
}

/// Identify IR-level auxiliary plane tensors emitted immediately after
/// `ViewElem::MultiPlane` parameters in `views`.
///
/// Keyed strictly by declared `expected_aux_counts` (derived from
/// `ViewElem::MultiPlane(mp)` -> `mp.planes.len().saturating_sub(1)`), so a
/// single-plane parameter (`0`) can never swallow an adjacent internal handoff
/// wire or non-parameter view as a bogus auxiliary plane.
fn collect_ir_aux_planes(
    views: &[seismic_loop_ir::compute::ViewDecl],
    expected_aux_counts: &HashMap<TensorId, usize>,
) -> HashMap<TensorId, Vec<TensorId>> {
    let mut ir_aux_planes: HashMap<TensorId, Vec<TensorId>> = HashMap::new();
    let mut current_primary: Option<(TensorId, usize)> = None;
    for view_decl in views {
        match view_decl {
            seismic_loop_ir::compute::ViewDecl::Physical { id, role, .. } => {
                if let Some(&expected_aux) = expected_aux_counts.get(id) {
                    current_primary = (expected_aux > 0).then_some((*id, expected_aux));
                } else if *role != TensorRole::Scratch {
                    if let Some((prim, remaining)) = current_primary {
                        ir_aux_planes.entry(prim).or_default().push(*id);
                        current_primary = if remaining > 1 {
                            Some((prim, remaining - 1))
                        } else {
                            None
                        };
                    }
                } else {
                    current_primary = None;
                }
            }
        }
    }
    ir_aux_planes
}

/// Build sealed auxiliary plane bindings with exact IR `TensorId` / `StorageId`
/// and `DirectLaunchAbi` buffer ordinals for a multi-plane tensor parameter.
///
/// Fails closed if any declared IR auxiliary plane is missing a `DirectLaunchAbi`
/// buffer ordinal — never silently dropping or compacting plane indices.
fn build_dispatch_aux_planes(
    primary_tid: TensorId,
    ir_aux_planes: &HashMap<TensorId, Vec<TensorId>>,
    kv_aux_ordinals: &HashMap<TensorId, Vec<usize>>,
    tensor_ordinals: &HashMap<TensorId, usize>,
    tensor_decls_by_id: &HashMap<TensorId, &TensorDecl>,
) -> Result<Vec<DispatchAuxPlane>, CompilationError> {
    if let Some(aux_tids) = ir_aux_planes.get(&primary_tid) {
        let mut out = Vec::with_capacity(aux_tids.len());
        for (plane_idx, aux_tid) in aux_tids.iter().enumerate() {
            let Some(&ord) = tensor_ordinals.get(aux_tid) else {
                return Err(CompilationError::Schedule(ScheduleError::PlanBuild {
                    detail: format!(
                        "primary tensor {primary_tid:?} auxiliary plane #{plane_idx} ({aux_tid:?}) is missing a DirectLaunchAbi buffer ordinal — refusing to silently compact aux_planes"
                    ),
                }));
            };
            // ABI ordinals are assigned from the lowered tensor declarations.
            let view = &tensor_decls_by_id[aux_tid].view;
            out.push(DispatchAuxPlane {
                repr: view.repr,
                tensor_id: Some(*aux_tid),
                storage_id: Some(view.storage),
                buffer_ordinal: ord,
            });
        }
        Ok(out)
    } else if let Some(ords) = kv_aux_ordinals.get(&primary_tid) {
        let projection = seismic_lang::registry::multi_plane_projection(
            tensor_decls_by_id[&primary_tid].view.repr,
        )
        .expect("only multi-plane KV declarations receive a coefficient ordinal");
        Ok(ords
            .iter()
            .map(|&ord| DispatchAuxPlane {
                repr: seismic_lang::registry::dense(projection.coeff_dtype),
                tensor_id: None,
                storage_id: None,
                buffer_ordinal: ord,
            })
            .collect())
    } else {
        Ok(Vec::new())
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Statically proven greatest common divisor of `expr` with `modulus` (`> 0`).
///
/// Sound over-approximation of divisibility: if this returns `g`, every concrete
/// evaluation of `expr` is divisible by `g` (with `g | modulus`). Unproven
/// symbolic leaves conservatively return `1`.
fn sym_expr_proven_gcd_mod(expr: &SymExpr, modulus: u64) -> u64 {
    if modulus <= 1 {
        return 1;
    }
    match expr {
        SymExpr::Const(0) => modulus,
        SymExpr::Const(c) => gcd_u64(c.unsigned_abs(), modulus),
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => gcd_u64(
            sym_expr_proven_gcd_mod(a, modulus),
            sym_expr_proven_gcd_mod(b, modulus),
        ),
        SymExpr::Mul(a, b) => {
            let ga = sym_expr_proven_gcd_mod(a, modulus);
            let gb = sym_expr_proven_gcd_mod(b, modulus);
            let prod = u128::from(ga) * u128::from(gb);
            let rem = (prod % u128::from(modulus)) as u64;
            if rem == 0 {
                modulus
            } else {
                gcd_u64(rem, modulus)
            }
        }
        SymExpr::Param(_)
        | SymExpr::Axis(_)
        | SymExpr::Extent { .. }
        | SymExpr::FloorDiv(_, _)
        | SymExpr::CeilDiv(_, _) => 1,
    }
}

/// Return `true` iff `(subview_offset - owner_offset)` is statically proven
/// congruent to `0 (mod 16)`.
fn sym_expr_relative_offset_aligned_16b(
    subview_offset: &SymExpr,
    owner_offset: &SymExpr,
) -> bool {
    if subview_offset == owner_offset {
        return true;
    }
    let delta = SymExpr::Sub(
        Box::new(subview_offset.clone()),
        Box::new(owner_offset.clone()),
    )
    .simplify();
    sym_expr_proven_gcd_mod(&delta, 16) == 16
}

fn require_extent_bound(
    proofs: &mut Vec<seismic_schedule::planning::region_compose::ProofObligation>,
    origin: &str,
    expr: &SymExpr,
    cap: u64,
) {
    use seismic_schedule::planning::region_compose::ProofObligation;
    if proofs.iter().any(|ob| matches!(
        ob,
        ProofObligation::ExtentAtMost { expr: bound, max_cap, .. }
            if expr == bound && *max_cap <= cap
    )) {
        return;
    }
    proofs.push(ProofObligation::ExtentAtMost {
        origin: origin.to_owned(),
        expr: expr.clone(),
        max_cap: cap,
    });
}

/// Collect and normalize EVERY [`ProofObligation`] and [`BindRequirement`]
/// consumed by a compiled artifact or composed region so that:
/// - `PlanGraph::proof_obligations` and `ScheduledKernel::proof_obligations`
///   are preserved verbatim (never dropped or synthesized from scratch;
///   single-owner enforcement lives in `dispatch::validate_manifest_obligations_inner`),
/// - legacy `specialized_extent_bounds` are bridged into `ProofObligation::ExtentAtMost`,
/// - every selected requirement retains its exact tensor, either as a proof
///   on the resolved physical axis or as a tensor-bound dispatch requirement,
/// - every tensor recorded in any lowered kernel's `used_origin_aligned_16b`
///   emits `ProofObligation::AlignedOrigin { align_bytes: 16 }` on the exact
///   bound/scratch view or a bound external tensor sharing its `StorageId` whose
///   relative view byte offset is statically proven `0 (mod 16)`, failing closed
///   with `CompilationError` if unresolved or not statically proven 16B-congruent.
#[allow(clippy::too_many_arguments)]
fn collect_normalized_manifest_obligations(
    name: &str,
    artifact: &seismic_schedule::CompiledArtifact,
    kernels: &[&ScheduledKernel],
    lowered_kernels: &[LoweredKernelSource],
    specialized_extent_bounds: &[(SymExpr, u32)],
    ir_aux_planes: &HashMap<TensorId, Vec<TensorId>>,
    lowered_tensors: &[TensorDecl],
    tensor_params: &[DispatchTensorParam],
    scratch_tensor_layouts: &[DispatchScratchTensorLayout],
) -> Result<
    (
        Vec<seismic_schedule::planning::region_compose::ProofObligation>,
        Vec<seismic_schedule::TensorBindRequirement>,
    ),
    CompilationError,
> {
    use seismic_operand::BindRequirement;
    use seismic_schedule::planning::region_compose::ProofObligation;

    let lowered_by_tensor: HashMap<TensorId, &TensorDecl> =
        lowered_tensors.iter().map(|d| (d.id, d)).collect();

    let mut proof_obligations: Vec<ProofObligation> = Vec::new();
    let push_proof = |list: &mut Vec<ProofObligation>, ob: ProofObligation| {
        if !list.contains(&ob) {
            list.push(ob);
        }
    };

    for kernel in kernels {
        for ob in kernel.proof_obligations() {
            push_proof(&mut proof_obligations, ob.clone());
        }
    }

    let origin = format!("{name}::specialized_extent_bound");
    for (expr, cap) in specialized_extent_bounds {
        require_extent_bound(&mut proof_obligations, &origin, expr, u64::from(*cap));
    }

    // Equal demands on distinct tensors must survive normalization.
    let mut seen_tensor_reqs: HashSet<(TensorId, BindRequirement)> = HashSet::new();
    let mut bind_requirements = Vec::new();
    for req in artifact
        .bind_requirements()
        .iter()
        .chain(kernels.iter().flat_map(|k| k.bind_requirements().iter()))
    {
        if !seen_tensor_reqs.insert((req.tensor, req.requirement.clone())) {
            continue;
        }
        match &req.requirement {
            BindRequirement::DecodedWeightFitsF16 => {
                let already_covered = proof_obligations.iter().any(|ob| {
                    matches!(
                        ob,
                        ProofObligation::DecodedWeightFitsF16 { tensor, .. }
                            if *tensor == req.tensor
                    )
                });
                if !already_covered {
                    push_proof(
                        &mut proof_obligations,
                        ProofObligation::DecodedWeightFitsF16 {
                            origin: format!("{name}::bind_req::t{}", req.tensor.0),
                            tensor: req.tensor,
                        },
                    );
                }
            }
            BindRequirement::AlignedStride {
                plane_index,
                align_bytes,
            } => {
                // Packed row planes share one row pitch by construction.
                // Their indices select byte ranges inside the same storage
                // unit, unlike independently bound auxiliary tensor planes.
                let packed_row_plane = |decl: &TensorDecl| {
                    matches!(&seismic_lang::registry::representation_info(decl.view.repr).kind,
                        seismic_lang::registry::RepresentationKind::PackedRows(layout)
                            if usize::from(*plane_index) < layout.planes.len())
                };
                let target_tid = if *plane_index == 0 || lowered_by_tensor
                    .get(&req.tensor).copied().is_some_and(packed_row_plane)
                {
                    req.tensor
                } else if tensor_params.iter().find(|tp| tp.tensor_id == req.tensor)
                    .and_then(|tp| tp.aux_planes.get(usize::from(*plane_index - 1)))
                    .is_some_and(|plane| plane.tensor_id.is_none())
                {
                    // An ABI-only plane has no IR TensorId. Keep its explicit
                    // owner and plane for the physical dispatch validator.
                    bind_requirements.push(req.clone());
                    continue;
                } else {
                    ir_aux_planes
                        .get(&req.tensor)
                        .and_then(|aux| aux.get(usize::from(*plane_index - 1)).copied())
                        .ok_or_else(|| CompilationError::Codegen(CompileBridgeError::AbiMismatch {
                            entry_name: name.to_owned(),
                            detail: format!("AlignedStride on {:?} has no plane {plane_index}", req.tensor),
                        }))?
                };
                // A selected vector on a separately bound plane needs
                // its own origin. The primary's aligned offset says nothing
                // about the coefficient allocation or its subview.
                if target_tid != req.tensor {
                    push_proof(
                        &mut proof_obligations,
                        ProofObligation::AlignedOrigin {
                            origin: format!("{name}::bind_req::t{}::plane{plane_index}", req.tensor.0),
                            tensor: target_tid,
                            align_bytes: *align_bytes,
                        },
                    );
                }
                let decl = lowered_by_tensor.get(&target_tid);
                let row_axis = decl.and_then(|d| d.view.extents.len().checked_sub(2))
                    .ok_or_else(|| {
                        let owners: Vec<_> = kernels.iter().filter(|k| k.bind_requirements().contains(req))
                            .filter_map(|k| k.resolved_alternative().map(|a| a.diagnostic_label))
                            .collect();
                        CompilationError::Codegen(CompileBridgeError::AbiMismatch {
                            entry_name: name.to_owned(),
                            detail: format!(
                                "AlignedStride on {target_tid:?} has no physical row axis for {req:?}, providers {owners:?}, declaration {decl:?}"
                            ),
                        })
                    })?;
                let already_covered = proof_obligations.iter().any(|ob| {
                    matches!(
                        ob,
                        ProofObligation::AlignedStride {
                            tensor,
                            axis,
                            align_bytes: existing_align,
                            ..
                        } if *tensor == target_tid
                            && *axis == row_axis
                            && *align_bytes != 0 && *existing_align != 0 && *existing_align % *align_bytes == 0
                    )
                });
                if !already_covered {
                    push_proof(
                        &mut proof_obligations,
                        ProofObligation::AlignedStride {
                            origin: format!(
                                "{name}::bind_req::t{}::plane{plane_index}",
                                req.tensor.0
                            ),
                            tensor: target_tid,
                            axis: row_axis,
                            align_bytes: *align_bytes,
                        },
                    );
                }
            }
            BindRequirement::RingSlotLayout { align_bytes, .. } => {
                if *align_bytes > 0 {
                    push_proof(
                        &mut proof_obligations,
                        ProofObligation::AlignedOrigin {
                            origin: format!("{name}::bind_req::t{}::ring_slot", req.tensor.0),
                            tensor: req.tensor,
                            align_bytes: *align_bytes,
                        },
                    );
                }
                bind_requirements.push(req.clone());
            }
            BindRequirement::AlignedPageBytes(_)
            | BindRequirement::ContiguousLayout
            | BindRequirement::NvFp4ScaleBit7Clear
            | BindRequirement::MlaHalfStagingAllowed
            | BindRequirement::G2CertifiedPartnerBounds
            | BindRequirement::VulkanCoopMatScope { .. }
            | BindRequirement::CpuSme2StreamingActive => {
                bind_requirements.push(req.clone());
            }
        }
    }

    // 5. Bridge codegen-consumed 16-byte origin-alignment assumptions
    //    (`LoweredKernelSource::used_origin_aligned_16b`) into manifest
    //    `ProofObligation::AlignedOrigin { align_bytes: 16 }` in deterministic
    //    `TensorId` order so `execution/dispatch.rs` fails closed with the exact tensor
    //    name and byte offset before launch.
    let mut used_aligned_tids: Vec<u32> = lowered_kernels
        .iter()
        .flat_map(|k| k.used_origin_aligned_16b.iter().map(|tid| tid.0))
        .collect();
    used_aligned_tids.sort_unstable();
    used_aligned_tids.dedup();
    if !used_aligned_tids.is_empty() {
        let mut bound_tensor_names: HashMap<TensorId, String> = HashMap::new();
        let mut bound_by_storage: HashMap<seismic_loop_ir::StorageId, Vec<TensorId>> =
            HashMap::new();
        for tp in tensor_params {
            bound_tensor_names.insert(tp.tensor_id, tp.name.clone());
            bound_by_storage
                .entry(tp.storage_id)
                .or_default()
                .push(tp.tensor_id);
            for (plane_idx, aux) in tp.aux_planes.iter().enumerate() {
                if let Some(aux_tid) = aux.tensor_id {
                    bound_tensor_names
                        .insert(aux_tid, format!("{}.plane{}", tp.name, plane_idx + 1));
                    if let Some(aux_sid) = aux.storage_id {
                        bound_by_storage.entry(aux_sid).or_default().push(aux_tid);
                    }
                }
            }
        }
        let scratch_tensor_ids: HashSet<TensorId> = scratch_tensor_layouts
            .iter()
            .map(|s| s.tensor_id)
            .collect();
        for raw_tid in used_aligned_tids {
            let tid = TensorId(raw_tid);
            let target_tid = if bound_tensor_names.contains_key(&tid)
                || scratch_tensor_ids.contains(&tid)
            {
                tid
            } else {
                let decl = lowered_by_tensor.get(&tid).copied().ok_or_else(|| {
                    CompilationError::Codegen(CompileBridgeError::AbiMismatch {
                        entry_name: name.to_owned(),
                        detail: format!(
                            "codegen recorded used_origin_aligned_16b on unresolved tensor {tid:?} \
                             (not a bound external tensor, scratch tensor, or lowered tensor declaration)"
                        ),
                    })
                })?;
                let matched_owner = bound_by_storage
                    .get(&decl.view.storage)
                    .and_then(|candidates| {
                        candidates.iter().copied().find(|owner_tid| {
                            lowered_by_tensor.get(owner_tid).is_some_and(|owner_decl| {
                                sym_expr_relative_offset_aligned_16b(
                                    &decl.view.byte_offset,
                                    &owner_decl.view.byte_offset,
                                )
                            })
                        })
                    });
                matched_owner.ok_or_else(|| {
                    CompilationError::Codegen(CompileBridgeError::AbiMismatch {
                        entry_name: name.to_owned(),
                        detail: format!(
                            "codegen recorded used_origin_aligned_16b on subview {tid:?} \
                             (storage {:?}, byte_offset {:?}) with no bound external tensor on \
                             that storage having a statically proven 0 mod 16 relative byte offset",
                            decl.view.storage, decl.view.byte_offset
                        ),
                    })
                })?
            };
            let already_covered = proof_obligations.iter().any(|ob| {
                matches!(
                    ob,
                    ProofObligation::AlignedOrigin {
                        tensor,
                        align_bytes: existing_align,
                        ..
                    } if *tensor == target_tid && *existing_align >= 16
                )
            });
            if !already_covered {
                let origin = match bound_tensor_names.get(&target_tid) {
                    Some(param_name) => {
                        format!("{name}::codegen::{param_name}(t{})::origin_align_16b", target_tid.0)
                    }
                    None => format!("{name}::codegen::t{}::origin_align_16b", target_tid.0),
                };
                push_proof(
                    &mut proof_obligations,
                    ProofObligation::AlignedOrigin {
                        origin,
                        tensor: target_tid,
                        align_bytes: 16,
                    },
                );
            }
        }
    }

    Ok((proof_obligations, bind_requirements))
}

/// Single-owner construction of [`ExecutableManifest`] for any compiled
/// entry or composed region.
///
/// Consumes normalized `proof_obligations` and `bind_requirements`, builds
/// replayable `OriginLaunchManifest`s, and computes three strictly distinct
/// SHA-256 digests (`compile_equiv_digest`, `graph_compat_digest`, `fingerprint`),
/// failing closed on any serialization error.
#[allow(clippy::too_many_arguments)]
fn build_executable_manifest(
    implementation: &RegionImplementation<'_, ()>,
    name: &str,
    source_or_wiring_digest: [u8; 32],
    per_entry_known_dims: &[(usize, BTreeMap<String, u32>)],
    precision: &PrecisionContract,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    artifact: &seismic_schedule::CompiledArtifact,
    kernels: &[&ScheduledKernel],
    step_ops: &[DispatchStepOp],
    tensor_params: &[DispatchTensorParam],
    scalar_params: &[DispatchScalarParam],
    explicit_dim_params: &[DispatchDimParam],
    elided_dim_vals: &[ValId],
    all_tensor_extents: &[DispatchTensorExtent],
    slab_rows_words: &[super::dispatch::DispatchSlabWord],
    param_words: &[(ValId, DType, usize)],
    buffer_count: usize,
    word_count: usize,
    scratch_workspace: Option<&(usize, SymExpr)>,
    dedicated_scratch_buffers: &[DedicatedScratchBuffer],
    check_status_ordinal: Option<usize>,
    launches: &[DispatchLaunch],
    proof_obligations: Vec<seismic_schedule::planning::region_compose::ProofObligation>,
    bind_requirements: Vec<seismic_schedule::TensorBindRequirement>,
) -> Result<ExecutableManifest, CompilationError> {
    // 1. Build replayable per-origin launch manifest verified against realized kernels.
    let mut origins = BTreeMap::new();
    match implementation {
        RegionImplementation::Scheduled(winning, _) => {
            for unit in &winning.launch_units {
                let launch = unit.launch_index as usize;
                let kernel = kernels[launch];
                for origin in &unit.owned_origins {
                    let key = (origin.entry_instance.0, origin.stmt_id.0);
                    let record = origins.entry(key).or_insert_with(|| OriginLaunchManifest {
                        origin: format!("{name}::inst{}::stmt{}", key.0, key.1),
                        node_idx: key.1 as usize, region_idx: winning.region_idx,
                        chosen_recipe: String::new(), rejected_reasons: vec![],
                        realized_kernels: vec![], smem_bytes: 0, barrier_count: seismic_schedule::planner::EventDemand::Exact(0),
                        bytes_by_tier: Default::default(), critical_path_ns: 0,
                    });
                    if record.realized_kernels.last() == Some(&launch) { continue; }
                    record.realized_kernels.push(launch);
                    record.smem_bytes = record.smem_bytes.max(kernel.budget().smem_bytes);
                    record.bytes_by_tier.smem_bytes = u64::from(record.smem_bytes);
                    record.barrier_count = record.barrier_count
                        .combine(unit.launch_payload.physical_spec.dynamic_barriers_per_cta);
                    if !record.chosen_recipe.is_empty() { record.chosen_recipe.push('+'); }
                    record.chosen_recipe.push_str(unit.diagnostic_label);
                }
            }
        }
        RegionImplementation::Authored(_) => {
            origins.insert((0, 0), OriginLaunchManifest {
                origin: name.into(), node_idx: 0, region_idx: 0,
                chosen_recipe: "user-supplied native entry".into(), rejected_reasons: vec![],
                realized_kernels: (0..kernels.len()).collect(),
                smem_bytes: kernels.iter().map(|k| k.budget().smem_bytes).max().unwrap_or(0),
                barrier_count: seismic_schedule::planner::EventDemand::Unresolved, bytes_by_tier: Default::default(), critical_path_ns: 0,
            });
        }
    }
    let origin_manifests: Vec<_> = origins.into_values().collect();

    // 2. Compute three strictly distinct digests (fail-closed on serialization error).
    let compile_equiv_digest = compute_compile_equiv_digest(
        source_or_wiring_digest,
        per_entry_known_dims,
        &proof_obligations,
        &bind_requirements,
        precision,
        device_spec,
        options.effective_batch_m(1),
        options,
    )
    .map_err(|detail| {
        CompilationError::Codegen(CompileBridgeError::AbiMismatch {
            entry_name: name.to_owned(),
            detail,
        })
    })?;
    let graph_compat_digest = compute_graph_compat_digest(
        step_ops,
        artifact.step_graph().edges(),
        tensor_params,
        scalar_params,
        explicit_dim_params,
        elided_dim_vals,
        all_tensor_extents,
        slab_rows_words,
        param_words,
        buffer_count,
        word_count,
        scratch_workspace,
        dedicated_scratch_buffers,
        check_status_ordinal,
        launches,
    )
    .map_err(|detail| {
        CompilationError::Codegen(CompileBridgeError::AbiMismatch {
            entry_name: name.to_owned(),
            detail,
        })
    })?;
    let fingerprint = compute_artifact_fingerprint(
        compile_equiv_digest,
        graph_compat_digest,
        &origin_manifests,
    );

    Ok(ExecutableManifest {
        fingerprint,
        compile_equiv_digest,
        graph_compat_digest,
        proof_obligations,
        bind_requirements,
        origin_manifests,
    })
}

/// Cached lifted representation of one operator entry prior to region composition.
pub(crate) struct LiftedRegionEntry {
    pub(crate) bindings: StagedBindings,
    pub(crate) mono_entry: seismic_lang::program::LogicalKernelEntry,
    pub(crate) lifted: seismic_loop_ir::compute::lift::LiftedKernelEntry,
}

#[cfg(feature = "fixtures")]
mod audit;
#[cfg(feature = "fixtures")]
pub use audit::FormationAudit;

static LIFT_CACHE: LazyLock<RwLock<BoundedMap<[u8; 32], Arc<LiftedRegionEntry>>>> =
    LazyLock::new(|| RwLock::new(BoundedMap::new(LIFT_CACHE_CAP)));

fn lift_cache_key(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic-lift-v1");
    h.update(source.as_bytes());
    h.update(b"\0");
    h.update(entry_name.as_bytes());
    h.update(b"\0");
    h.update(spec.stable_digest());
    h.update(b"\0");
    hash_precision_contract(&mut h, precision);
    h.finalize().into()
}

/// Parse, check, monomorphize, and lift one Seismic entry into `Computation`
/// (cached in-process by `(source, entry_name, spec, precision)`).
pub(crate) fn lift_computation_entry_for_region(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
) -> Result<Arc<LiftedRegionEntry>, CompilationError> {
    #[cfg(feature = "fixtures")]
    if let Some(lifted) = audit::active_lift(source, entry_name, spec, precision) {
        return lifted;
    }
    let key = lift_cache_key(source, entry_name, spec, precision);
    if let Ok(guard) = LIFT_CACHE.read() {
        if let Some(cached) = guard.get(&key) {
            return Ok(Arc::clone(cached));
        }
    }
    let ast = parse_module(source).map_err(CompilationError::Parse)?;
    let checked = check_module(source, &ast).map_err(CompilationError::Check)?;
    let entry = lift_checked_entry(&checked, entry_name, spec, precision)?;
    if let Ok(mut guard) = LIFT_CACHE.write() {
        let cached = guard.get_or_insert_with(key, || Arc::clone(&entry));
        return Ok(Arc::clone(cached));
    }
    Ok(entry)
}

pub(crate) fn lift_checked_entry(
    checked: &seismic_lang::program::CheckedProgram,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
) -> Result<Arc<LiftedRegionEntry>, CompilationError> {
    let mono = monomorphize_entry(checked, entry_name, spec.clone(), precision.clone())
        .map_err(CompilationError::Monomorph)?;
    let lifted = lift_monomorphized_entry(&mono).map_err(CompilationError::Lift)?;
    Ok(Arc::new(LiftedRegionEntry {
        bindings: spec.clone(),
        mono_entry: mono.entry,
        lifted,
    }))
}

pub(crate) use seismic_schedule::planning::partition::region_scoped_name;

/// The dispatch argument map has one namespace for all parameter kinds.
/// Tensor aliases have already been decided by the composer. Allocate every
/// remaining slot in local schema order against that exact set of names.
pub(super) struct RegionSlotNames {
    occupied: HashSet<String>,
    next_slot: usize,
}

impl RegionSlotNames {
    pub(super) fn new(occupied: HashSet<String>) -> Self {
        Self { occupied, next_slot: 0 }
    }

    pub(super) fn fresh_slot(&mut self) -> String {
        loop {
            let name = format!("__region_io_{}", self.next_slot);
            self.next_slot += 1;
            if self.occupied.insert(name.clone()) {
                return name;
            }
        }
    }

    pub(super) fn scoped(&mut self, count: usize, local: usize, original: &str) -> String {
        let name = region_scoped_name(count, local, original);
        if self.occupied.insert(name.clone()) {
            name
        } else {
            self.fresh_slot()
        }
    }

    fn parameters(
        &mut self,
        count: usize,
        local: usize,
        entry: &LiftedRegionEntry,
        bindings: &[seismic_schedule::planning::EntryPortBinding],
    ) -> HashMap<seismic_lang::ids::ParameterId, String> {
        use seismic_schedule::planning::RegionPortTarget;
        let tensors: HashMap<_, _> = bindings.iter()
            .map(|binding| (binding.local_tensor, &binding.target))
            .collect();
        entry.mono_entry.schema.parameters.iter().filter(|p| p.present).filter_map(|p| {
            let slot = match &p.kind {
                ParameterKind::View(_) => {
                    let tensor = &entry.lifted.param_tensors[&p.id];
                    match tensors[tensor] {
                        RegionPortTarget::External { name, .. } => name.clone(),
                        RegionPortTarget::Intermediate { .. } => return None,
                    }
                }
                ParameterKind::Ring(_) | ParameterKind::Lease(_)
                | ParameterKind::Scalar { .. } | ParameterKind::Refined(_) =>
                    self.scoped(count, local, &p.name),
            };
            Some((p.id, slot))
        }).collect()
    }
}

pub(super) fn remap_sym_expr(expr: &SymExpr, val_map: &HashMap<ValId, ValId>) -> SymExpr {
    match expr {
        SymExpr::Const(c) => SymExpr::Const(*c),
        SymExpr::Axis(a) => SymExpr::Axis(*a),
        SymExpr::Extent { tensor, axis } => SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        },
        SymExpr::Param(vid) => SymExpr::Param(val_map[vid]),
        SymExpr::Add(a, b) => SymExpr::Add(
            Box::new(remap_sym_expr(a, val_map)),
            Box::new(remap_sym_expr(b, val_map)),
        ),
        SymExpr::Sub(a, b) => SymExpr::Sub(
            Box::new(remap_sym_expr(a, val_map)),
            Box::new(remap_sym_expr(b, val_map)),
        ),
        SymExpr::Mul(a, b) => SymExpr::Mul(
            Box::new(remap_sym_expr(a, val_map)),
            Box::new(remap_sym_expr(b, val_map)),
        ),
        SymExpr::FloorDiv(a, b) => SymExpr::FloorDiv(
            Box::new(remap_sym_expr(a, val_map)),
            Box::new(remap_sym_expr(b, val_map)),
        ),
        SymExpr::CeilDiv(a, b) => SymExpr::CeilDiv(
            Box::new(remap_sym_expr(a, val_map)),
            Box::new(remap_sym_expr(b, val_map)),
        ),
        SymExpr::Max(a, b) => SymExpr::Max(
            Box::new(remap_sym_expr(a, val_map)),
            Box::new(remap_sym_expr(b, val_map)),
        ),
        SymExpr::Min(a, b) => SymExpr::Min(
            Box::new(remap_sym_expr(a, val_map)),
            Box::new(remap_sym_expr(b, val_map)),
        ),
    }
}

fn extract_linear_extent_dim(expr: &SymExpr) -> Option<(ValId, u64)> {
    match expr {
        SymExpr::Param(vid) => Some((*vid, 1)),
        SymExpr::Mul(a, b) => match (a.as_ref(), b.as_ref()) {
            (SymExpr::Const(k), SymExpr::Param(vid)) | (SymExpr::Param(vid), SymExpr::Const(k))
                if *k > 0 =>
            {
                Some((*vid, *k as u64))
            }
            _ => None,
        },
        _ => None,
    }
}

fn collect_stmt_work_domains(
    stmt: &Stmt,
    valid_domains: &HashSet<WorkDomainId>,
    out: &mut Vec<WorkDomainId>,
) {
    let mut push = |d: WorkDomainId| {
        if valid_domains.contains(&d) && !out.contains(&d) {
            out.push(d);
        }
    };
    match stmt {
        Stmt::For { domain, body, .. } => {
            push(*domain);
            push(body.domain);
            for (_, inner) in &body.stmts {
                collect_stmt_work_domains(inner, valid_domains, out);
            }
        }
        Stmt::While {
            domain,
            cond_block,
            body,
            ..
        } => {
            push(*domain);
            push(cond_block.domain);
            push(body.domain);
            for (_, inner) in &cond_block.stmts {
                collect_stmt_work_domains(inner, valid_domains, out);
            }
            for (_, inner) in &body.stmts {
                collect_stmt_work_domains(inner, valid_domains, out);
            }
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            push(then_block.domain);
            push(else_block.domain);
            for (_, inner) in &then_block.stmts {
                collect_stmt_work_domains(inner, valid_domains, out);
            }
            for (_, inner) in &else_block.stmts {
                collect_stmt_work_domains(inner, valid_domains, out);
            }
        }
        _ => {}
    }
}

fn collect_region_value_val_uses(rv: &RegionValue, out: &mut HashSet<ValId>) {
    match rv {
        RegionValue::Scalar(e, _) => collect_pure_expr_val_uses(e, out),
        RegionValue::Tuple(items) => {
            for it in items {
                collect_region_value_val_uses(it, out);
            }
        }
        RegionValue::Tensor(_) => {}
    }
}

fn is_pure_setup_stmt(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Let { .. } | Stmt::DivRem { .. })
}

fn collect_pure_expr_val_uses(expr: &PureExpr, out: &mut HashSet<ValId>) {
    match expr {
        PureExpr::Val(v) => {
            out.insert(*v);
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_pure_expr_val_uses(arg, out),
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_expr_val_uses(a, out);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_expr_val_uses(lhs, out);
            collect_pure_expr_val_uses(rhs, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_expr_val_uses(a, out);
            collect_pure_expr_val_uses(b, out);
            collect_pure_expr_val_uses(c, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_expr_val_uses(cond, out);
            collect_pure_expr_val_uses(then_val, out);
            collect_pure_expr_val_uses(else_val, out);
        }
    }
}

fn collect_sym_expr_val_uses(expr: &SymExpr, out: &mut HashSet<ValId>) {
    match expr {
        SymExpr::Param(v) => {
            out.insert(*v);
        }
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            collect_sym_expr_val_uses(a, out);
            collect_sym_expr_val_uses(b, out);
        }
    }
}

fn collect_stmt_defs_and_uses(
    stmt: &Stmt,
    defs: &mut HashSet<ValId>,
    uses: &mut HashSet<ValId>,
) {
    match stmt {
        Stmt::Let { dst, expr, .. } => {
            defs.insert(*dst);
            collect_pure_expr_val_uses(expr, uses);
        }
        Stmt::DivRem { dst, lhs, rhs, .. } => {
            defs.insert(*dst);
            collect_pure_expr_val_uses(lhs, uses);
            collect_pure_expr_val_uses(rhs, uses);
        }
        Stmt::Load { dst, indices, .. } => {
            defs.insert(*dst);
            for idx in indices {
                collect_pure_expr_val_uses(idx, uses);
            }
        }
        Stmt::Store { indices, value, .. } => {
            for idx in indices {
                collect_pure_expr_val_uses(idx, uses);
            }
            collect_pure_expr_val_uses(value, uses);
        }
        Stmt::Atomic {
            dst_val,
            indices,
            args,
            ..
        } => {
            defs.insert(*dst_val);
            for idx in indices {
                collect_pure_expr_val_uses(idx, uses);
            }
            for arg in args {
                collect_pure_expr_val_uses(arg, uses);
            }
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            collect_sym_expr_val_uses(start, uses);
            collect_sym_expr_val_uses(end, uses);
            collect_sym_expr_val_uses(step, uses);
            for (v, _, init, next) in carries {
                defs.insert(*v);
                collect_pure_expr_val_uses(init, uses);
                collect_pure_expr_val_uses(next, uses);
            }
            for (_, s) in &body.stmts {
                collect_stmt_defs_and_uses(s, defs, uses);
            }
            for y in &body.yields {
                collect_region_value_val_uses(y, uses);
            }
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            for (_, s) in &cond_block.stmts {
                collect_stmt_defs_and_uses(s, defs, uses);
            }
            collect_pure_expr_val_uses(cond, uses);
            for (v, _, init, next) in carries {
                defs.insert(*v);
                collect_pure_expr_val_uses(init, uses);
                collect_pure_expr_val_uses(next, uses);
            }
            for (_, s) in &body.stmts {
                collect_stmt_defs_and_uses(s, defs, uses);
            }
            for y in &body.yields {
                collect_region_value_val_uses(y, uses);
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
            ..
        } => {
            collect_pure_expr_val_uses(cond, uses);
            for (_, s) in then_block.stmts.iter().chain(else_block.stmts.iter()) {
                collect_stmt_defs_and_uses(s, defs, uses);
            }
            for y in then_block.yields.iter().chain(else_block.yields.iter()) {
                collect_region_value_val_uses(y, uses);
            }
            for (rp, tv, ev) in joins {
                if let RegionParam::Scalar(v, _) = rp {
                    defs.insert(*v);
                }
                collect_region_value_val_uses(tv, uses);
                collect_region_value_val_uses(ev, uses);
            }
        }
        Stmt::Repack {
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            for idx in src_batch_indices {
                collect_pure_expr_val_uses(idx, uses);
            }
            if let Some(off) = src_byte_offset {
                collect_pure_expr_val_uses(off, uses);
            }
            for idx in dst_batch_indices {
                collect_pure_expr_val_uses(idx, uses);
            }
            if let Some(ru) = row_unit {
                collect_pure_expr_val_uses(ru, uses);
            }
            collect_pure_expr_val_uses(k_unit, uses);
        }
        Stmt::Check { cond, .. } => {
            collect_pure_expr_val_uses(cond, uses);
        }
        Stmt::Return { value } => {
            collect_region_value_val_uses(value, uses);
        }
    }
}

/// Returns `true` if `block` contains any write or control side effect
/// (`Store`, `Repack`, `Atomic`, `Check`, `Return`). Note that `Stmt::Load`
/// has no write side effect, only a memory-read dependence; rematerializing
/// any statement containing a `Stmt::Load` into another launch MUST still be
/// proven safe via [`LoadRematContext::verify_stmt_loads_rematerializable`].
fn block_has_side_effect(block: &seismic_loop_ir::Block) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_has_side_effect(s))
}

fn stmt_has_side_effect(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => true,
        Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } => false,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_side_effect(then_block) || block_has_side_effect(else_block),
        Stmt::For { body, .. } => block_has_side_effect(body),
        Stmt::While {
            cond_block, body, ..
        } => block_has_side_effect(cond_block) || block_has_side_effect(body),
    }
}

struct StorageWrite {
    sid: StmtId,
    pos: usize,
    owner: Option<usize>,
    enclosing_seq_loops: Vec<StmtId>,
}

/// Typed outcome of launch slicing and launch-graph realization.
///
/// Separates legitimate candidate-level infeasibility (which pre-selection
/// admission may filter out so search can pick a legal candidate) from compiler
/// invariant violations (which MUST propagate and NEVER be silently swallowed
/// as an infeasible cut).
#[derive(Debug, Clone)]
pub(crate) enum LaunchRealizationError {
    Infeasible(String),
    Invariant(String),
}

impl std::fmt::Display for LaunchRealizationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Infeasible(detail) | Self::Invariant(detail) => write!(f, "{detail}"),
        }
    }
}

impl From<LaunchRealizationError> for ScheduleError {
    fn from(err: LaunchRealizationError) -> Self {
        match err {
            LaunchRealizationError::Infeasible(detail)
            | LaunchRealizationError::Invariant(detail) => ScheduleError::PlanBuild { detail },
        }
    }
}

type LoweredBody = seismic_loop_ir::compute::to_loop_ir::LoweredComputation;
type VerifiedLaunch = (ResolvedLaunchPayload, ScheduledGraph);

/// Lives for exactly one composed span. Program, origin remap, facts,
/// target and options are fixed throughout the traversal of its recipe pool.
#[derive(Default)]
pub(crate) struct LoweringPlanCache {
    inputs: std::cell::OnceCell<LoweringInputs>,
    entries: HashMap<Vec<(StmtId, StatementLoweringDecision)>, CachedLowering>,
    // Bound unused work by distinct decisions rather than their product.
    decisions: HashSet<(StmtId, StatementLoweringDecision)>,
    retained: usize,
}

struct LoweringInputs {
    transport: RingTransport,
    reverse: HashMap<SourceOrigin, Vec<StmtId>>,
    softmax: HashMap<StmtId, (SoftmaxHomomorphism, bool)>,
}

struct CachedLowering {
    lowered: Arc<LoweredBody>,
    scratch_pending: bool,
    slices: Vec<SliceFamily>,
}

/// Position within each owner's ordered launch list fixes the phase filter.
/// Explicit split roles additionally bind the physical partial and merge.
/// Payloads stay on the immutable recipe and never enter a shared slice.
struct SliceFamily {
    /// Distinct slice-bound lowered body when `checked::bind_slices` rewrote
    /// the base body; `None` means this family shares `CachedLowering::lowered`
    /// without holding an internal self-reference that would defeat eviction.
    lowered: Option<Arc<LoweredBody>>,
    owners: Vec<Vec<SourceOrigin>>,
    split_roles: HashMap<usize, (SourceOrigin, SplitReduceRole)>,
    plans: Vec<SlicedLaunchPlan>,
    resolved: HashMap<LaunchChoice, Result<LaunchEvidence, LaunchRealizationError>>,
}

impl SliceFamily {
    fn lowered_or<'a>(&'a self, base: &'a Arc<LoweredBody>) -> &'a Arc<LoweredBody> {
        self.lowered.as_ref().unwrap_or(base)
    }
}

/// The immutable group owns all contributing sub-DAGs, phases and layouts.
/// Absolute numbering fixes the physical indices of that group's phases.
/// The aggregate eligibility is carried by SharedRegionRealization.
#[derive(PartialEq, Eq, Hash)]
struct LaunchChoice {
    physical: usize,
    group: usize,
    local: usize,
}

struct LaunchEvidence {
    launch: Arc<VerifiedLaunch>,
    // Barrier pricing errors follow disjointness and edge validation in
    // the admission order, even when the graph came from an earlier tuple.
    barrier_error: Option<String>,
}

impl LoweringPlanCache {
    fn get_or_lower(
        &mut self,
        computation: &seismic_loop_ir::compute::Computation,
        entry_instance: EntryInstanceId,
        lowering_plan: &LoweringPlan,
    ) -> Result<&mut CachedLowering, LaunchRealizationError> {
        // All origins use this span's entry instance. Full equality of the
        // sorted assignment resolves hash collisions and ignores insertion order.
        let mut key: Vec<_> = lowering_plan.decisions.iter()
            .map(|(origin, decision)| (origin.stmt_id, decision.clone())).collect();
        key.sort_unstable_by_key(|&(sid, _)| sid);
        // A witness uses pointer identity for its lowered body. Never
        // evict that identity while any witness survives. Sweep only after
        // accumulating at least as many new entries as the previous live
        // set, amortizing the scan even when replay pins every choice.
        if self.entries.len() > self.decisions.len().max(self.retained) + self.retained {
            self.entries.retain(|k, v| {
                k == &key
                    || Arc::strong_count(&v.lowered) > 1
                    || v.slices.iter().any(|s| {
                        s.lowered
                            .as_ref()
                            .is_some_and(|l| Arc::strong_count(l) > 1)
                    })
            });
            self.retained = self.entries.len();
        }
        use std::collections::hash_map::Entry;
        let vacant = match self.entries.entry(key) {
            Entry::Occupied(entry) => return Ok(entry.into_mut()),
            Entry::Vacant(entry) => entry,
        };
        let transport = self.inputs.get().expect("span target established before lowering").transport;
        let lowered = seismic_loop_ir::compute::to_loop_ir::lower_with_transport(
            computation, entry_instance, lowering_plan, transport,
        ).map_err(|e| LaunchRealizationError::Invariant(format!(
            "lower_computation_to_loop_ir_with_plan failed: {e:?}"
        )))?;
        let scratch_pending = lowered.program.tensors.iter().any(|t| t.role == TensorRole::Scratch);
        self.decisions.extend(vacant.key().iter().cloned());
        Ok(vacant.insert(CachedLowering {
            lowered: Arc::new(lowered),
            scratch_pending,
            slices: Vec::new(),
        }))
    }
}

impl CachedLowering {
    fn slices(
        &mut self,
        candidate: &WinningRegionExecution,
        stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    ) -> Result<(&Arc<LoweredBody>, &mut SliceFamily), LaunchRealizationError> {
        // Validate phase provenance and the physical dependency on every
        // proposal, before consulting the projected assignment.
        let split_roles = split_contract_roles(candidate)?;
        let owners = || candidate.launch_units.iter().map(|u| &u.owned_origins);
        if !candidate.launch_units.is_empty() {
            if let Some(index) = self.slices.iter().position(|family| {
                family.split_roles == split_roles && family.owners.iter().eq(owners())
            }) {
                return Ok((&self.lowered, &mut self.slices[index]));
            }
        }
        let mut plans = slice_launches_from_winning(
            &self.lowered, candidate, stmt_origin_map, &split_roles,
        )?;
        let bound = checked::bind_slices(&self.lowered, &mut plans)?;
        let lowered = (!Arc::ptr_eq(&bound, &self.lowered)).then_some(bound);
        self.slices.push(SliceFamily {
            lowered,
            owners: owners().cloned().collect(),
            split_roles,
            plans,
            resolved: HashMap::new(),
        });
        Ok((&self.lowered, self.slices.last_mut().unwrap()))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SharedRegionRealization {
    // from_winning_region copies the region predicate into each launch.
    // Neither launch legality nor geometry uses it. Keep that predicate
    // once per witness so a peer's specialization cannot become part of
    // this launch's identity or survive in the emitted alternative.
    eligibility: CandidateEligibility,
    lowered: Arc<LoweredBody>,
    launches: Vec<Arc<VerifiedLaunch>>,
}

impl PartialEq for SharedRegionRealization {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.lowered, &other.lowered)
            && self.eligibility == other.eligibility
            && self.launches == other.launches
    }
}

pub(crate) struct VerifiedGroup {
    launches: Vec<Arc<VerifiedLaunch>>,
    device_local: bool,
}

enum SplitProjectionKind {
    SplitReduce,
    OnlineSoftmaxSplit {
        partial_coord_map: Option<seismic_schedule::ScheduledCoordinateMap>,
        partial_grid_xy: [SymExpr; 2],
    },
}

/// The private partition count is the last extent of one fresh partial.
/// Changing it leaves the launch ownership, participant axes and resource
/// budget unchanged. Re-legalize the partial grid for every count. The
/// merge traverses the same output grid, so only its traffic and work vary.
pub(crate) struct SplitProjection {
    source: Arc<VerifiedLaunch>,
    partial: ResolvedLaunchPayload,
    merge_grid: [u64; 3],
    merge_barriers: seismic_schedule::planner::EventDemand,
    device_local: bool,
    kind: SplitProjectionKind,
}

impl VerifiedGroup {
    pub(crate) fn split_projection(&self) -> Option<SplitProjection> {
        let [partial, merge] = self.launches.as_slice() else { return None };
        let kind = if partial
            .0
            .split_reduce
            .as_ref()
            .is_some_and(|s| s.role == SplitReduceRole::Partial)
            && merge
                .0
                .split_reduce
                .as_ref()
                .is_some_and(|s| s.role == SplitReduceRole::Merge)
            && partial.0.multi_row_warp_mapping.is_some()
        {
            SplitProjectionKind::SplitReduce
        } else if partial
            .0
            .online_softmax_split
            .as_ref()
            .is_some_and(|s| s.role == seismic_schedule::OnlineSoftmaxSplitRole::Partial)
            && merge
                .0
                .online_softmax_split
                .as_ref()
                .is_some_and(|s| s.role == seismic_schedule::OnlineSoftmaxSplitRole::Merge)
        {
            let DispatchGrid::Direct([x, y, _]) = &partial.0.grid else {
                return None;
            };
            SplitProjectionKind::OnlineSoftmaxSplit {
                partial_coord_map: partial.0.coordinate_map_override.clone(),
                partial_grid_xy: [x.clone(), y.clone()],
            }
        } else {
            return None;
        };
        Some(SplitProjection {
            source: partial.clone(),
            partial: partial.0.clone(),
            merge_grid: merge.0.launch_payload.physical_spec.estimated_grid,
            merge_barriers: merge.0.launch_payload.physical_spec.dynamic_barriers_per_cta,
            device_local: self.device_local,
            kind,
        })
    }
}

/// Copyable partial-launch geometry inputs needed to verify one split count
/// without cloning `PhysicalCandidateSpec` payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitGeometryInput {
    pub(crate) block_threads: u32,
    pub(crate) estimated_grid: [u64; 3],
    pub(crate) dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand,
}

impl SplitGeometryInput {
    pub(crate) fn from_spec(spec: &seismic_schedule::planner::PhysicalCandidateSpec) -> Self {
        Self {
            block_threads: spec.block_threads,
            estimated_grid: spec.estimated_grid,
            dynamic_barriers_per_cta: spec.dynamic_barriers_per_cta,
        }
    }
}

/// Verified partial-launch geometry and barrier demand for one split count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProjectedSplitGeometry {
    pub(crate) estimated_grid: [u64; 3],
    pub(crate) dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand,
}

/// Exact partition of a candidate split domain into proved-legal counts and
/// unproved/failed counts so callers can refine the residual domain instead of
/// collapsing the region to `NotFactorable`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SplitDomainProof {
    pub(crate) proved_ok: Vec<(u32, ProjectedSplitGeometry)>,
    pub(crate) unproved_or_failed: Vec<(u32, String)>,
}

#[cfg(test)]
impl SplitDomainProof {
    pub(crate) fn all_proved(&self) -> bool {
        self.unproved_or_failed.is_empty()
    }

    pub(crate) fn any_proved(&self) -> bool {
        !self.proved_ok.is_empty()
    }
}

/// Parametric legality proof over an inclusive split-count range `lo..=hi`.
///
/// For `OnlineSoftmaxSplit` with a fixed coordinate map, Z-axis grid limits are
/// monotone over `[1, max_grid_dim[2]]` and barrier demand is invariant in `s`,
/// allowing O(1) interval certification. Otherwise, exact per-count checking
/// classifies every `s` without cloning `PhysicalCandidateSpec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SplitRangeProof {
    Interval {
        proved: Option<(u32, u32)>,
        grid_xy: Option<[u64; 2]>,
        dynamic_barriers_per_cta: Option<seismic_schedule::planner::EventDemand>,
        unproved: Vec<(u32, u32, String)>,
    },
    Counts(SplitDomainProof),
}

#[cfg(test)]
impl SplitRangeProof {
    pub(crate) fn all_proved(&self) -> bool {
        match self {
            Self::Interval { unproved, .. } => unproved.is_empty(),
            Self::Counts(proof) => proof.all_proved(),
        }
    }

    pub(crate) fn any_proved(&self) -> bool {
        match self {
            Self::Interval { proved, .. } => proved.is_some(),
            Self::Counts(proof) => proof.any_proved(),
        }
    }

    pub(crate) fn is_proved(&self, partitions: u32) -> bool {
        self.geometry_for(partitions).is_some()
    }

    pub(crate) fn geometry_for(&self, partitions: u32) -> Option<ProjectedSplitGeometry> {
        match self {
            Self::Interval {
                proved: Some((lo, hi)),
                grid_xy: Some([gx, gy]),
                dynamic_barriers_per_cta: Some(barriers),
                ..
            } if partitions >= *lo && partitions <= *hi => Some(ProjectedSplitGeometry {
                estimated_grid: [*gx, *gy, u64::from(partitions)],
                dynamic_barriers_per_cta: *barriers,
            }),
            Self::Interval { .. } => None,
            Self::Counts(proof) => proof
                .proved_ok
                .iter()
                .find_map(|&(count, geom)| (count == partitions).then_some(geom)),
        }
    }
}

impl SplitProjection {
    /// Verify parametric geometry and grid-stride barrier invariants for one
    /// split count `partitions` without cloning `PhysicalCandidateSpec`.
    pub(crate) fn verify_count(
        &mut self,
        partitions: u32,
        input: SplitGeometryInput,
        grid: Option<&[SymExpr; 3]>,
        device: &DeviceSpec,
        facts: &seismic_schedule::planning::ValEquiv,
    ) -> Result<ProjectedSplitGeometry, String> {
        let graph = &self.source.1;
        let partial = &mut self.partial;
        match &self.kind {
            SplitProjectionKind::SplitReduce => {
                let Some(split) = partial.split_reduce.as_mut() else {
                    return Err("SplitProjection missing split_reduce payload".to_owned());
                };
                split.partitions = SymExpr::Const(i64::from(partitions));
                partial.coordinate_map_override = None;
                let Some(grid) = grid else {
                    return Err("SplitReduce projection requires explicit partial grid".to_owned());
                };
                partial.grid = DispatchGrid::Direct(grid.clone());
            }
            SplitProjectionKind::OnlineSoftmaxSplit {
                partial_coord_map,
                partial_grid_xy,
            } => {
                let Some(split) = partial.online_softmax_split.as_mut() else {
                    return Err("SplitProjection missing online_softmax_split payload".to_owned());
                };
                split.split_count = SymExpr::Const(i64::from(partitions));
                if let seismic_schedule::OnlineSoftmaxSplitImpl::Register { plan, .. } =
                    &mut split.implementation
                {
                    plan.split_count = partitions;
                }
                partial.coordinate_map_override = partial_coord_map.clone();
                partial.grid = DispatchGrid::Direct([
                    partial_grid_xy[0].clone(),
                    partial_grid_xy[1].clone(),
                    SymExpr::Const(i64::from(partitions)),
                ]);
            }
        }
        partial.launch_payload.physical_spec.block_threads = input.block_threads;
        partial.launch_payload.physical_spec.estimated_grid = input.estimated_grid;
        partial.launch_payload.physical_spec.dynamic_barriers_per_cta =
            input.dynamic_barriers_per_cta;
        partial.resolve_geometry(graph, device, Some(facts))?;
        let barriers = partial.grid_stride_barriers(graph, true, facts)?;
        Ok(ProjectedSplitGeometry {
            estimated_grid: partial.launch_payload.physical_spec.estimated_grid,
            dynamic_barriers_per_cta: barriers,
        })
    }

    /// Materialize `(partial, merge)` specs from a verified [`ProjectedSplitGeometry`].
    #[cfg(test)]
    pub(crate) fn materialize_specs(
        &self,
        geom: ProjectedSplitGeometry,
        specs: (&seismic_schedule::planner::PhysicalCandidateSpec,
                &seismic_schedule::planner::PhysicalCandidateSpec),
    ) -> Vec<seismic_schedule::planner::PhysicalCandidateSpec> {
        let mut first = specs.0.clone();
        first.estimated_grid = geom.estimated_grid;
        first.dynamic_barriers_per_cta = geom.dynamic_barriers_per_cta;
        let mut merge = specs.1.clone();
        merge.estimated_grid = self.merge_grid;
        merge.dynamic_barriers_per_cta = self.merge_barriers;
        if self.device_local {
            use seismic_schedule::planner::EventDemand;
            for spec in [&mut first, &mut merge] {
                if let EventDemand::IfDeviceLocal(count) = spec.instruction_demand.subgroup_barriers {
                    spec.instruction_demand.subgroup_barriers = EventDemand::Exact(count);
                }
            }
        }
        vec![first, merge]
    }

    /// Check parametric geometry and barrier invariants across an explicit slice
    /// of split counts without allocating `PhysicalCandidateSpec` clones per `s`.
    pub(crate) fn prove_counts<F>(
        &mut self,
        counts: &[u32],
        mut describe: F,
        device: &DeviceSpec,
        facts: &seismic_schedule::planning::ValEquiv,
    ) -> SplitDomainProof
    where
        F: FnMut(u32) -> (SplitGeometryInput, Option<[SymExpr; 3]>),
    {
        let mut proof = SplitDomainProof {
            proved_ok: Vec::with_capacity(counts.len()),
            unproved_or_failed: Vec::new(),
        };
        for &partitions in counts {
            let (input, grid) = describe(partitions);
            match self.verify_count(partitions, input, grid.as_ref(), device, facts) {
                Ok(geom) => proof.proved_ok.push((partitions, geom)),
                Err(reason) => proof.unproved_or_failed.push((partitions, reason)),
            }
        }
        proof
    }

    /// Check parametric geometry and barrier invariants across an inclusive
    /// split-count interval `lo..=hi` without cloning `PhysicalCandidateSpec`.
    ///
    /// Returns an O(1) [`SplitRangeProof::Interval`] when the projection is
    /// monotone in `s` (`OnlineSoftmaxSplit` with a fixed coordinate map), and
    /// falls back to exact per-count [`SplitRangeProof::Counts`] otherwise.
    pub(crate) fn prove_range(
        &mut self,
        lo: u32,
        hi: u32,
        base_input: SplitGeometryInput,
        base_grid: Option<&[SymExpr; 3]>,
        device: &DeviceSpec,
        facts: &seismic_schedule::planning::ValEquiv,
    ) -> SplitRangeProof {
        if lo > hi {
            return SplitRangeProof::Interval {
                proved: None,
                grid_xy: None,
                dynamic_barriers_per_cta: None,
                unproved: Vec::new(),
            };
        }
        let has_fixed_online_softmax_map = matches!(
            &self.kind,
            SplitProjectionKind::OnlineSoftmaxSplit {
                partial_coord_map: Some(_),
                ..
            }
        );
        if has_fixed_online_softmax_map {
            let max_z = device.limits().max_grid_dim[2];
            let input_for = |s: u32| SplitGeometryInput {
                estimated_grid: [
                    base_input.estimated_grid[0],
                    base_input.estimated_grid[1],
                    u64::from(s),
                ],
                ..base_input
            };
            let mut unproved = Vec::new();
            let mut interval_sound = true;
            if lo == 0 {
                match self.verify_count(0, input_for(0), None, device, facts) {
                    Ok(_) => interval_sound = false,
                    Err(err) => unproved.push((0, 0, err)),
                }
            }
            let mut proved = None;
            let mut grid_xy = None;
            let mut dynamic_barriers_per_cta = None;
            let in_lo = lo.max(1);
            let in_hi = hi.min(max_z);
            if interval_sound && in_lo <= in_hi {
                let res_lo = self.verify_count(in_lo, input_for(in_lo), None, device, facts);
                let res_hi = if in_hi == in_lo {
                    res_lo.clone()
                } else {
                    self.verify_count(in_hi, input_for(in_hi), None, device, facts)
                };
                match (res_lo, res_hi) {
                    (Ok(g_lo), Ok(g_hi))
                        if g_lo.dynamic_barriers_per_cta == g_hi.dynamic_barriers_per_cta
                            && g_lo.estimated_grid[0] == g_hi.estimated_grid[0]
                            && g_lo.estimated_grid[1] == g_hi.estimated_grid[1]
                            && g_lo.estimated_grid[2] == u64::from(in_lo)
                            && g_hi.estimated_grid[2] == u64::from(in_hi) =>
                    {
                        proved = Some((in_lo, in_hi));
                        grid_xy = Some([g_lo.estimated_grid[0], g_lo.estimated_grid[1]]);
                        dynamic_barriers_per_cta = Some(g_lo.dynamic_barriers_per_cta);
                    }
                    (Err(err_lo), Err(err_hi)) if err_lo == err_hi => {
                        unproved.push((in_lo, in_hi, err_lo));
                    }
                    _ => {
                        interval_sound = false;
                    }
                }
            }
            if interval_sound && hi > max_z {
                let over_lo = max_z.saturating_add(1).max(lo);
                match self.verify_count(over_lo, input_for(over_lo), None, device, facts) {
                    Ok(_) => interval_sound = false,
                    Err(err) => unproved.push((over_lo, hi, err)),
                }
            }
            if interval_sound {
                return SplitRangeProof::Interval {
                    proved,
                    grid_xy,
                    dynamic_barriers_per_cta,
                    unproved,
                };
            }
        }
        let mut proof = SplitDomainProof::default();
        for partitions in lo..=hi {
            let (input, grid) = match &self.kind {
                SplitProjectionKind::SplitReduce => {
                    let input = SplitGeometryInput {
                        estimated_grid: [
                            base_input.estimated_grid[0],
                            base_input.estimated_grid[1],
                            base_input.estimated_grid[2].saturating_mul(u64::from(partitions)),
                        ],
                        ..base_input
                    };
                    let grid = base_grid.map(|g| {
                        [
                            g[0].clone(),
                            g[1].clone(),
                            SymExpr::Mul(
                                Box::new(g[2].clone()),
                                Box::new(SymExpr::Const(i64::from(partitions))),
                            )
                            .simplify(),
                        ]
                    });
                    (input, grid)
                }
                SplitProjectionKind::OnlineSoftmaxSplit { .. } => {
                    let input = SplitGeometryInput {
                        estimated_grid: [
                            base_input.estimated_grid[0],
                            base_input.estimated_grid[1],
                            u64::from(partitions),
                        ],
                        ..base_input
                    };
                    (input, None)
                }
            };
            match self.verify_count(partitions, input, grid.as_ref(), device, facts) {
                Ok(geom) => proof.proved_ok.push((partitions, geom)),
                Err(reason) => proof.unproved_or_failed.push((partitions, reason)),
            }
        }
        SplitRangeProof::Counts(proof)
    }

    #[cfg(test)]
    pub(crate) fn project(
        &mut self,
        partitions: u32,
        specs: (&seismic_schedule::planner::PhysicalCandidateSpec,
                &seismic_schedule::planner::PhysicalCandidateSpec),
        grid: Option<&[SymExpr; 3]>,
        device: &DeviceSpec,
        facts: &seismic_schedule::planning::ValEquiv,
    ) -> Option<Vec<seismic_schedule::planner::PhysicalCandidateSpec>> {
        let geom = self
            .verify_count(
                partitions,
                SplitGeometryInput::from_spec(specs.0),
                grid,
                device,
                facts,
            )
            .ok()?;
        Some(self.materialize_specs(geom, specs))
    }
}

impl SharedRegionRealization {
    pub(crate) fn has_checks(&self) -> bool {
        self.lowered.origins.has_checks()
    }

    pub(crate) fn group(&self, range: std::ops::Range<usize>) -> VerifiedGroup {
        VerifiedGroup {
            launches: self.launches[range].to_vec(),
            device_local: seismic_codegen::lower::default_program_is_device_local(
                &self.lowered.program,
            ),
        }
    }

    pub(crate) fn materialize(&self) -> VerifiedRegionRealization {
        VerifiedRegionRealization {
            lowered: self.lowered.clone(),
            launches: self.launches.iter().map(|launch| {
                let (mut resolved, graph) = (**launch).clone();
                resolved.alternative.eligibility.clone_from(&self.eligibility);
                (resolved, graph)
            }).collect(),
        }
    }

    /// Search and replay use exactly the geometry and dynamic barriers
    /// from admission. Device-loaded resource facts are applied afterwards.
    pub(crate) fn project_into(&self, ra: &mut RegionAlternative) {
        assert_eq!(ra.launch_units.len(), self.launches.len());
        for (unit, launch) in ra.launch_units.iter_mut().zip(&self.launches) {
            let resolved = &launch.0;
            let spec = &mut unit.launch_payload.physical_spec;
            let realized = &resolved.launch_payload.physical_spec;
            spec.compute = realized.compute.clone();
            spec.instruction_demand.subgroup_barriers = realized.instruction_demand.subgroup_barriers;
            spec.instruction_demand.gpu_fma = realized.instruction_demand.gpu_fma;
            spec.estimated_grid = realized.estimated_grid;
            spec.smem_bytes = realized.smem_bytes;
            spec.workgroup_traffic = realized.workgroup_traffic;
            if spec.instruction_demand.cta_folds != realized.instruction_demand.cta_folds {
                spec.instruction_demand.cta_folds = realized.instruction_demand.cta_folds;
                spec.instruction_demand.unresolved |= realized.instruction_demand.unresolved;
            }
            spec.dynamic_barriers_per_cta = realized.dynamic_barriers_per_cta;
            if unit.local_layout.total_smem_bytes != resolved.local_layout.total_smem_bytes {
                unit.local_layout.clone_from(&resolved.local_layout);
                unit.local_temps.clone_from(&resolved.alternative.local_temps);
                unit.derived_fences.clone_from(&resolved.derived_fences);
            }
            if spec.block_threads != resolved.block[0] {
                spec.block_threads = resolved.block[0];
                spec.subgroup_width = realized.subgroup_width;
                unit.payload.clone_from(&resolved.alternative.payload);
            }
        }
    }
}

/// Pre-verified launch realization produced during pre-selection admission and
/// reused directly by `form_composed_region_for_device` so winning regions
/// never redo lowering, launch slicing, or `build_scheduled_launch_from_payload`.
#[derive(Clone, Debug)]
pub(crate) struct VerifiedRegionRealization {
    pub(crate) lowered: Arc<seismic_loop_ir::compute::to_loop_ir::LoweredComputation>,
    pub(crate) launches: Vec<(ResolvedLaunchPayload, ScheduledGraph)>,
}

impl PartialEq for VerifiedRegionRealization {
    fn eq(&self, other: &Self) -> bool {
        // Admission interns each distinct lowering once per composed span.
        Arc::ptr_eq(&self.lowered, &other.lowered) && self.launches == other.launches
    }
}

/// Whole-region memory-write summary used to prove that rematerializing a
/// `Stmt::Load` (or a pure `Stmt::For` / `Stmt::If` containing any `Stmt::Load`)
/// into `target_launch` cannot observe a mutated or potentially aliased storage
/// via an intervening/reordered write.
struct LoadRematContext {
    tensor_storage: HashMap<TensorId, seismic_loop_ir::StorageId>,
    awaited_storages: HashSet<seismic_loop_ir::StorageId>,
    load_sites: HashMap<StmtId, (usize, Vec<StmtId>)>,
    storage_writes: HashMap<seismic_loop_ir::StorageId, Vec<StorageWrite>>,
    unknown_writes: Vec<StorageWrite>,
}

impl LoadRematContext {
    fn build(
        tensors: &[TensorDecl],
        all_stmts: &[(StmtId, Stmt)],
        origins: &LoweredOriginTable,
        origin_to_launches: &HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>>,
        stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    ) -> Self {
        let mut tensor_storage = HashMap::with_capacity(tensors.len());
        let mut awaited_storages = HashSet::new();
        for decl in tensors {
            tensor_storage.insert(decl.id, decl.view.storage);
            if matches!(decl.view.access, seismic_loop_ir::StorageAccess::Awaited) {
                awaited_storages.insert(decl.view.storage);
            }
        }
        let mut load_sites = HashMap::new();
        let mut storage_writes: HashMap<seismic_loop_ir::StorageId, Vec<StorageWrite>> =
            HashMap::new();
        let mut unknown_writes = Vec::new();
        let mut next_pos = 0usize;
        let mut seq_loops = Vec::new();
        collect_region_memory_events(
            all_stmts,
            None,
            origins,
            origin_to_launches,
            stmt_origin_map,
            &tensor_storage,
            &mut next_pos,
            &mut seq_loops,
            &mut load_sites,
            &mut storage_writes,
            &mut unknown_writes,
        );
        Self {
            tensor_storage,
            awaited_storages,
            load_sites,
            storage_writes,
            unknown_writes,
        }
    }

    fn write_reorders_across_load(
        load_pos: usize,
        load_seq_loops: &[StmtId],
        write: &StorageWrite,
        target_launch: usize,
    ) -> bool {
        let Some(w_launch) = write.owner else {
            // Unowned write: execution order relative to `target_launch` is unknown.
            return true;
        };
        if w_launch == target_launch {
            // Within `target_launch`, slicing preserves exact original statement order.
            return false;
        }
        if load_seq_loops
            .iter()
            .any(|l| write.enclosing_seq_loops.contains(l))
        {
            // Shared sequential `For`/`While` loop split across launches reorders iterations.
            return true;
        }
        // Intervening/reordered write across the launch boundary:
        // - `write.pos > load_pos && w_launch < target_launch`: write originally came AFTER
        //   the load, but `w_launch` executes BEFORE `target_launch` rematerializes the load.
        // - `write.pos < load_pos && w_launch > target_launch`: write originally came BEFORE
        //   the load, but `w_launch` executes AFTER `target_launch` rematerializes the load.
        (write.pos > load_pos && w_launch < target_launch)
            || (write.pos < load_pos && w_launch > target_launch)
    }

    fn verify_stmt_loads_rematerializable(
        &self,
        sid: StmtId,
        stmt: &Stmt,
        target_launch: usize,
    ) -> Result<(), LaunchRealizationError> {
        let mut loads = Vec::new();
        collect_stmt_loads(sid, stmt, &mut loads);
        if loads.is_empty() {
            return Ok(());
        }
        for (load_sid, tensor) in loads {
            let Some((load_pos, load_seq_loops)) = self.load_sites.get(&load_sid) else {
                return Err(LaunchRealizationError::Invariant(format!(
                    "infeasible decomposition: refusing to rematerialize load {load_sid:?} into launch #{target_launch} (missing region position)"
                )));
            };
            if self
                .unknown_writes
                .iter()
                .any(|w| Self::write_reorders_across_load(*load_pos, load_seq_loops, w, target_launch))
            {
                return Err(LaunchRealizationError::Infeasible(format!(
                    "infeasible decomposition: refusing to rematerialize load {load_sid:?} into launch #{target_launch} because an intervening write to an undeclared tensor may alias"
                )));
            }
            let Some(&storage) = self.tensor_storage.get(&tensor) else {
                return Err(LaunchRealizationError::Invariant(format!(
                    "infeasible decomposition: refusing to rematerialize load {load_sid:?} from undeclared {tensor:?} into launch #{target_launch} (cannot prove storage non-aliasing)"
                )));
            };
            if self.awaited_storages.contains(&storage) {
                return Err(LaunchRealizationError::Infeasible(format!(
                    "infeasible decomposition: refusing to rematerialize load {load_sid:?} from awaited {tensor:?} ({storage:?}) into launch #{target_launch}"
                )));
            }
            if let Some(writes) = self.storage_writes.get(&storage) {
                if let Some(conflict) = writes.iter().find(|w| {
                    Self::write_reorders_across_load(*load_pos, load_seq_loops, w, target_launch)
                }) {
                    return Err(LaunchRealizationError::Infeasible(format!(
                        "infeasible decomposition: refusing to rematerialize load {load_sid:?} (pos={load_pos}, seq_loops={load_seq_loops:?}) from {tensor:?} ({storage:?}) into launch #{target_launch} because intervening write {:?} (pos={}, owner={:?}, seq_loops={:?}) writes to the same storage",
                        conflict.sid,
                        conflict.pos,
                        conflict.owner,
                        conflict.enclosing_seq_loops,
                    )));
                }
            }
        }
        Ok(())
    }
}

fn collect_stmt_loads(sid: StmtId, stmt: &Stmt, out: &mut Vec<(StmtId, TensorId)>) {
    match stmt {
        Stmt::Load { tensor, .. } => out.push((sid, *tensor)),
        Stmt::For { body, .. } => {
            for (isid, istmt) in &body.stmts {
                collect_stmt_loads(*isid, istmt, out);
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            for (isid, istmt) in cond_block.stmts.iter().chain(body.stmts.iter()) {
                collect_stmt_loads(*isid, istmt, out);
            }
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (isid, istmt) in then_block.stmts.iter().chain(else_block.stmts.iter()) {
                collect_stmt_loads(*isid, istmt, out);
            }
        }
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_region_memory_events(
    stmts: &[(StmtId, Stmt)],
    enclosing_owner: Option<usize>,
    origins: &LoweredOriginTable,
    origin_to_launches: &HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>>,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    tensor_storage: &HashMap<TensorId, seismic_loop_ir::StorageId>,
    next_pos: &mut usize,
    seq_loops: &mut Vec<StmtId>,
    load_sites: &mut HashMap<StmtId, (usize, Vec<StmtId>)>,
    storage_writes: &mut HashMap<seismic_loop_ir::StorageId, Vec<StorageWrite>>,
    unknown_writes: &mut Vec<StorageWrite>,
) {
    for (sid, stmt) in stmts {
        let pos = *next_pos;
        *next_pos += 1;
        let direct_owner = origins
            .stmt_origin(*sid)
            .and_then(|info| resolve_exact_owner_launch(info, origin_to_launches, stmt_origin_map));
        let effective_owner = direct_owner.or(enclosing_owner);
        match stmt {
            Stmt::Load { .. } => {
                load_sites.insert(*sid, (pos, seq_loops.clone()));
            }
            Stmt::Store { tensor, .. }
            | Stmt::Repack { dst: tensor, .. }
            | Stmt::Atomic { tensor, .. } => {
                let write = StorageWrite {
                    sid: *sid,
                    pos,
                    owner: effective_owner,
                    enclosing_seq_loops: seq_loops.clone(),
                };
                if let Some(&storage) = tensor_storage.get(tensor) {
                    storage_writes.entry(storage).or_default().push(write);
                } else {
                    unknown_writes.push(write);
                }
            }
            Stmt::For { parallel, body, .. } => {
                let block_owner = effective_owner.or_else(|| {
                    let mut child_owners = HashSet::new();
                    collect_owners_in_stmts(
                        &body.stmts,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        &mut child_owners,
                    );
                    (child_owners.len() == 1)
                        .then(|| *child_owners.iter().next().unwrap())
                });
                if !parallel {
                    seq_loops.push(*sid);
                }
                collect_region_memory_events(
                    &body.stmts,
                    block_owner,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    tensor_storage,
                    next_pos,
                    seq_loops,
                    load_sites,
                    storage_writes,
                    unknown_writes,
                );
                if !parallel {
                    seq_loops.pop();
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                let block_owner = effective_owner.or_else(|| {
                    let mut child_owners = HashSet::new();
                    collect_owners_in_stmts(
                        &cond_block.stmts,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        &mut child_owners,
                    );
                    collect_owners_in_stmts(
                        &body.stmts,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        &mut child_owners,
                    );
                    (child_owners.len() == 1)
                        .then(|| *child_owners.iter().next().unwrap())
                });
                seq_loops.push(*sid);
                collect_region_memory_events(
                    &cond_block.stmts,
                    block_owner,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    tensor_storage,
                    next_pos,
                    seq_loops,
                    load_sites,
                    storage_writes,
                    unknown_writes,
                );
                collect_region_memory_events(
                    &body.stmts,
                    block_owner,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    tensor_storage,
                    next_pos,
                    seq_loops,
                    load_sites,
                    storage_writes,
                    unknown_writes,
                );
                seq_loops.pop();
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let block_owner = effective_owner.or_else(|| {
                    let mut child_owners = HashSet::new();
                    collect_owners_in_stmts(
                        &then_block.stmts,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        &mut child_owners,
                    );
                    collect_owners_in_stmts(
                        &else_block.stmts,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        &mut child_owners,
                    );
                    (child_owners.len() == 1)
                        .then(|| *child_owners.iter().next().unwrap())
                });
                collect_region_memory_events(
                    &then_block.stmts,
                    block_owner,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    tensor_storage,
                    next_pos,
                    seq_loops,
                    load_sites,
                    storage_writes,
                    unknown_writes,
                );
                collect_region_memory_events(
                    &else_block.stmts,
                    block_owner,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    tensor_storage,
                    next_pos,
                    seq_loops,
                    load_sites,
                    storage_writes,
                    unknown_writes,
                );
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

fn collect_reduce_softmax_meta_in_block(
    block: &seismic_loop_ir::compute::ComputationBlock,
    out: &mut HashMap<StmtId, (SoftmaxHomomorphism, bool)>,
) {
    use seismic_loop_ir::compute::{CertifiedLaw, Statement};
    for (sid, st) in &block.stmts {
        match st {
            Statement::Reduce { law, pre_prune_body, element_body, .. } => {
                if let Some(body) = pre_prune_body {
                    collect_reduce_softmax_meta_in_block(body, out);
                }
                collect_reduce_softmax_meta_in_block(element_body, out);
                if let CertifiedLaw::OnlineSoftmaxMerge {
                    homomorphism, sink, ..
                } = law
                {
                    out.insert(*sid, (*homomorphism, sink.is_some()));
                }
            }
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => {
                collect_reduce_softmax_meta_in_block(body, out);
            }
            Statement::While {
                cond_block, body, ..
            } => {
                collect_reduce_softmax_meta_in_block(cond_block, out);
                collect_reduce_softmax_meta_in_block(body, out);
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                collect_reduce_softmax_meta_in_block(then_block, out);
                collect_reduce_softmax_meta_in_block(else_block, out);
            }
            _ => {}
        }
    }
}

pub(crate) fn ring_transport(device: &DeviceSpec) -> RingTransport {
    if device.limits().supports_in_dispatch_host_poll {
        RingTransport::Shared
    } else {
        RingTransport::Submission
    }
}

impl LoweringInputs {
    fn new(
        computation: &seismic_loop_ir::compute::Computation,
        stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
        transport: RingTransport,
    ) -> Self {
        let mut reverse = HashMap::<SourceOrigin, Vec<StmtId>>::new();
        for (&composed, &source) in stmt_origin_map.into_iter().flatten() {
            reverse.entry(source).or_default().push(composed);
        }
        let mut softmax = HashMap::new();
        collect_reduce_softmax_meta_in_block(&computation.body, &mut softmax);
        Self { reverse, softmax, transport }
    }
}

/// Only decisions observed by the loop lowerer or launch arithmetic enter
/// the span key. Geometry remains on each independently verified payload.
fn build_lowering_plan_from_winning(
    computation: &seismic_loop_ir::compute::Computation,
    winning: &WinningRegionExecution,
    program_entry_instance: EntryInstanceId,
    inputs: &LoweringInputs,
    remapped: bool,
    exact_mode: bool,
) -> LoweringPlan {
    // Resolve the scoped origin first. A local statement ID can collide with
    // another entry's composed ID, and distinct unrolled copies can have
    // different consumers. Every decision belongs to the composed identity.
    let mut plan = LoweringPlan::default();
    let mut recorded_origins: HashSet<SourceOrigin> = HashSet::new();
    let mut bind = |stmt_id: StmtId, payload: &TypedOpExecutionPayload| {
        let origin = SourceOrigin { entry_instance: program_entry_instance, stmt_id };
        if !recorded_origins.insert(origin) {
            return;
        }
        let mixed_exact = !exact_mode && computation.requires_exact_arithmetic(stmt_id);
        let exact_mode = exact_mode || mixed_exact;
        let (homomorphism, has_sink) = inputs.softmax.get(&stmt_id)
            .copied().unwrap_or((SoftmaxHomomorphism::Exp, false));
        let decision = match payload {
            TypedOpExecutionPayload::ContractMap(cm) => match cm {
                ContractMapPayload::ContractExactSerial { .. } => {
                    Some(StatementLoweringDecision::Contract(ContractLoweringDecision {
                        exact_required: true,
                        split_k: 1,
                    }))
                }
                ContractMapPayload::ContractTensorCoreMma { .. }
                | ContractMapPayload::ContractMultiRowWarp { .. } => {
                    let split_k = match cm {
                        ContractMapPayload::ContractMultiRowWarp { realization, .. } => {
                            // All `partitions > 1` share identical LoopIR and emitted code;
                            // concrete `partitions` is bound via a runtime `u32` parameter word.
                            if realization.split.as_ref().is_some_and(|split| split.partitions > 1) {
                                2
                            } else {
                                1
                            }
                        }
                        _ => 1,
                    };
                    Some(StatementLoweringDecision::Contract(ContractLoweringDecision {
                        exact_required: exact_mode,
                        split_k,
                    }))
                }
                ContractMapPayload::Map { .. } | ContractMapPayload::IndexedAccess { .. } => None,
            },
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(_)) if !exact_mode => {
                Some(StatementLoweringDecision::MatrixScan)
            }
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { row_capacity, .. }) => {
                Some(StatementLoweringDecision::TokenScan { row_capacity: *row_capacity })
            }
            TypedOpExecutionPayload::ScanWy(_) => None,
            TypedOpExecutionPayload::ReduceAttention(ra) => match ra {
                ReduceAttentionPayload::Fa2Prefill(cfg) => Some(StatementLoweringDecision::Reduce(
                    ReduceLoweringDecision::FlashAttentionTiled {
                        q_tile: cfg.layout.q_tile,
                        kv_tile: cfg.layout.kv_tile,
                        homomorphism,
                    },
                )),
                ReduceAttentionPayload::DecodeSplitKv(cfg) => Some(StatementLoweringDecision::Reduce(
                    ReduceLoweringDecision::SplitKvReduce {
                        // All `split_count > 1` share identical LoopIR and emitted code;
                        // concrete `split_count` is bound via a runtime `u32` parameter word.
                        split_count: if cfg.uses_split_merge_launch() { 2 } else { 1 },
                        homomorphism,
                        has_sink,
                    },
                )),
                ReduceAttentionPayload::PreparedKNorm { subgroup_width: 1, .. } => {
                    Some(StatementLoweringDecision::Reduce(
                        ReduceLoweringDecision::SerialReduce { preserve_order: true },
                    ))
                }
                ReduceAttentionPayload::PreparedKNorm {
                    block_threads,
                    subgroup_width,
                    ..
                } => Some(StatementLoweringDecision::Reduce(
                    ReduceLoweringDecision::SubgroupAndCtaTree {
                        block_threads: *block_threads,
                        subgroup_size: *subgroup_width,
                    },
                )),
                ReduceAttentionPayload::ProgressiveReadout {
                    preserves_exact_order,
                    block_threads,
                    subgroup_width,
                    ..
                } => {
                    if *preserves_exact_order || exact_mode {
                        Some(StatementLoweringDecision::Reduce(
                            ReduceLoweringDecision::SerialReduce {
                                preserve_order: true,
                            },
                        ))
                    } else {
                        Some(StatementLoweringDecision::Reduce(
                            ReduceLoweringDecision::SubgroupAndCtaTree {
                                block_threads: (*block_threads).max(1),
                                subgroup_size: (*subgroup_width).max(1),
                            },
                        ))
                    }
                }
                ReduceAttentionPayload::PartitionedReduce(real) => {
                    if real.block_threads <= 1 || exact_mode {
                        Some(StatementLoweringDecision::Reduce(
                            ReduceLoweringDecision::SerialReduce {
                                preserve_order: true,
                            },
                        ))
                    } else {
                        Some(StatementLoweringDecision::Reduce(
                            ReduceLoweringDecision::SubgroupAndCtaTree {
                                block_threads: real.block_threads,
                                subgroup_size: real.subgroup_width,
                            },
                        ))
                    }
                }
            },
            TypedOpExecutionPayload::OrderedProtocol(_)
            | TypedOpExecutionPayload::RegionComposite(_) => None,
        };

        if let Some(dec) = decision {
            match &dec {
                // Unsplit contractions lower identically. Mixed exactness
                // still needs its ordered marker in launch_arithmetic.
                StatementLoweringDecision::Contract(c) if c.split_k <= 1 && !mixed_exact => return,
                // Only online softmax inspects the lowering strategy for
                // reductions. Tree widths belong to the physical launch.
                StatementLoweringDecision::Reduce(ReduceLoweringDecision::SubgroupAndCtaTree { .. })
                    if !inputs.softmax.contains_key(&stmt_id) => return,
                StatementLoweringDecision::Reduce(ReduceLoweringDecision::SerialReduce { .. })
                    if !mixed_exact && !inputs.softmax.contains_key(&stmt_id) => return,
                _ => {}
            }
            plan.decisions.insert(origin, dec);
        }
    };
    let mut record_decision = |origin: SourceOrigin, payload: &TypedOpExecutionPayload| {
        if let Some(composed_sids) = inputs.reverse.get(&origin) {
            for &stmt_id in composed_sids {
                bind(stmt_id, payload);
            }
        } else if origin.entry_instance == program_entry_instance || !remapped {
            bind(origin.stmt_id, payload);
        }
    };

    // Always prefer per-origin `origin_sub_dags` first so every sibling in a
    // coupled launch group receives its OWN lowering decision (never overwritten
    // by the primary op's payload).
    for sub in &winning.origin_sub_dags {
        record_decision(sub.origin, &sub.alternative.payload);
    }
    for unit in &winning.launch_units {
        for &origin in &unit.owned_origins {
            record_decision(origin, &unit.payload);
        }
    }

    plan
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PhaseRoleFilter {
    All,
    ProducerOrPartial,
    ConsumerOrMerge,
}

fn phase_role_filter_for_unit(
    unit: &ComposedLaunchUnit,
    pos_in_origin: usize,
    total_for_origin: usize,
) -> PhaseRoleFilter {
    let _ = unit;
    if total_for_origin <= 1 {
        return PhaseRoleFilter::All;
    }
    // Typed causal launch ownership: within any multi-launch origin, launch 0
    // realizes producer/partial phases and subsequent launches realize
    // consumer/merge phases. Diagnostic labels are strictly human-readable and
    // semantically inert.
    if pos_in_origin == 0 {
        PhaseRoleFilter::ProducerOrPartial
    } else {
        PhaseRoleFilter::ConsumerOrMerge
    }
}

fn role_matches_filter(role: OriginRole, filter: PhaseRoleFilter) -> bool {
    // A fissioned consumer load names the producer for provenance, but its
    // destination SSA value belongs to the consuming expression. Preserve
    // the load through that use's setup closure, regardless of how many
    // launches the producer owns. The merge's own read of P is SplitMerge.
    if role == OriginRole::ConsumerLoad {
        return false;
    }
    match filter {
        PhaseRoleFilter::All => true,
        PhaseRoleFilter::ProducerOrPartial => matches!(
            role,
            OriginRole::SplitPartial
                | OriginRole::PrimaryCompute
                | OriginRole::RematerializedPrologue
                | OriginRole::SharedInputTransform
                | OriginRole::Publication
                | OriginRole::ProtocolSignal
                | OriginRole::Collective
                | OriginRole::ScalarOrControl
        ),
        PhaseRoleFilter::ConsumerOrMerge => matches!(
            role,
            OriginRole::SplitMerge
                | OriginRole::Epilogue { .. }
                | OriginRole::ProtocolWait
                | OriginRole::ProtocolBranch
                | OriginRole::ProtocolPeek
                | OriginRole::ProtocolRetire
                | OriginRole::ProtocolDrain
        ),
    }
}

/// Resolve the EXACT owning launch index for a lowered statement `(sid, info)`
/// strictly by scoped `(EntryInstanceId, StmtId)` + `OriginRole`/phase —
/// NEVER falling back to bare `StmtId`, NEVER guessing first/last, and NEVER
/// assigning unmatched units to a previous group!
fn resolve_exact_owner_launch(
    info: LoweredStmtOrigin,
    origin_to_launches: &HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>>,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
) -> Option<usize> {
    // Slicing and binding must resolve the same composed statement, even
    // when its numeric ID also occurs in a different entry.
    let owner = match info.role {
        OriginRole::Epilogue { contract } => contract,
        _ => info.origin,
    };
    let candidates = origin_to_launches.get(&scoped_origin(owner, stmt_origin_map))?;
    candidates
        .iter()
        .find_map(|&(li, filter)| role_matches_filter(info.role, filter).then_some(li))
}

fn collect_owners_in_stmts(
    stmts: &[(StmtId, Stmt)],
    origins: &LoweredOriginTable,
    origin_to_launches: &HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>>,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    out: &mut HashSet<usize>,
) {
    for (sid, stmt) in stmts {
        if let Some(info) = origins.stmt_origin(*sid) {
            if let Some(owner) = resolve_exact_owner_launch(info, origin_to_launches, stmt_origin_map)
            {
                out.insert(owner);
            }
        }
        match stmt {
            Stmt::For { body, .. } => {
                collect_owners_in_stmts(&body.stmts, origins, origin_to_launches, stmt_origin_map, out);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_owners_in_stmts(
                    &cond_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    out,
                );
                collect_owners_in_stmts(&body.stmts, origins, origin_to_launches, stmt_origin_map, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_owners_in_stmts(
                    &then_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    out,
                );
                collect_owners_in_stmts(
                    &else_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    out,
                );
            }
            _ => {}
        }
    }
}

/// Fail closed if two distinct launches are nested inside a non-separable
/// sequential loop with loop-carried state (`!parallel && !carries.is_empty()`)
/// or a `Stmt::While` loop where no legal global boundary can separate them!
fn verify_no_non_separable_nested_launches(
    stmts: &[(StmtId, Stmt)],
    origins: &LoweredOriginTable,
    origin_to_launches: &HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>>,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
) -> Result<(), LaunchRealizationError> {
    for (sid, stmt) in stmts {
        match stmt {
            Stmt::For {
                parallel,
                carries,
                body,
                ..
            } => {
                if !*parallel && !carries.is_empty() {
                    let mut owners = HashSet::new();
                    collect_owners_in_stmts(
                        &body.stmts,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        &mut owners,
                    );
                    if let Some(info) = origins.stmt_origin(*sid) {
                        if let Some(owner) =
                            resolve_exact_owner_launch(info, origin_to_launches, stmt_origin_map)
                        {
                            owners.insert(owner);
                        }
                    }
                    if owners.len() > 1 {
                        return Err(LaunchRealizationError::Infeasible(format!(
                            "infeasible decomposition: {sid:?} is a sequential carry loop containing {} distinct launches ({owners:?}) with no legal global boundary",
                            owners.len()
                        )));
                    }
                }
                verify_no_non_separable_nested_launches(
                    &body.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                )?;
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                let mut owners = HashSet::new();
                collect_owners_in_stmts(
                    &cond_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    &mut owners,
                );
                collect_owners_in_stmts(
                    &body.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    &mut owners,
                );
                if owners.len() > 1 {
                    return Err(LaunchRealizationError::Infeasible(format!(
                        "infeasible decomposition: {sid:?} is a While loop containing {} distinct launches ({owners:?}) with no legal global boundary",
                        owners.len()
                    )));
                }
                verify_no_non_separable_nested_launches(
                    &cond_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                )?;
                verify_no_non_separable_nested_launches(
                    &body.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                )?;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                verify_no_non_separable_nested_launches(
                    &then_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                )?;
                verify_no_non_separable_nested_launches(
                    &else_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Recursively slice `stmts` for exact launch `target_launch`, preserving
/// enclosing `If` guards, carry-free `For` loops, and only the pure `Let`/`DivRem`
/// setup definitions (plus provably non-mutated `Load`s) transitively required
/// by kept statements. Fails closed if a required `Load` reads from a storage
/// that may be written or aliased by another launch/statement.
fn slice_stmts_for_launch(
    stmts: &[(StmtId, Stmt)],
    target_launch: usize,
    origins: &LoweredOriginTable,
    origin_to_launches: &HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>>,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    remat_ctx: &LoadRematContext,
) -> Result<Vec<(StmtId, Stmt)>, LaunchRealizationError> {
    let mut kept_non_setup: Vec<(usize, (StmtId, Stmt))> = Vec::new();

    for (idx, (sid, stmt)) in stmts.iter().enumerate() {
        if is_pure_setup_stmt(stmt) {
            continue;
        }
        let direct_owner = origins
            .stmt_origin(*sid)
            .and_then(|info| resolve_exact_owner_launch(info, origin_to_launches, stmt_origin_map));

        match stmt {
            Stmt::For {
                axis,
                domain,
                start,
                end,
                step,
                parallel,
                carries,
                body,
                ..
            } => {
                let mut child_owners = HashSet::new();
                collect_owners_in_stmts(
                    &body.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    &mut child_owners,
                );
                let any_other = child_owners.iter().any(|&o| o != target_launch);
                if (direct_owner == Some(target_launch) || child_owners.contains(&target_launch))
                    && !any_other
                {
                    kept_non_setup.push((idx, (*sid, stmt.clone())));
                } else if child_owners.contains(&target_launch) {
                    let sliced_body_stmts = slice_stmts_for_launch(
                        &body.stmts,
                        target_launch,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        remat_ctx,
                    )?;
                    if !sliced_body_stmts.is_empty() {
                        let mut sliced_body = body.clone();
                        sliced_body.stmts = sliced_body_stmts;
                        kept_non_setup.push((
                            idx,
                            (
                                *sid,
                                Stmt::For {
                                    axis: *axis,
                                    domain: *domain,
                                    start: start.clone(),
                                    end: end.clone(),
                                    step: step.clone(),
                                    parallel: *parallel,
                                    carries: carries.clone(),
                                    body: sliced_body,
                                },
                            ),
                        ));
                    }
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let mut child_owners = HashSet::new();
                collect_owners_in_stmts(
                    &then_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    &mut child_owners,
                );
                collect_owners_in_stmts(
                    &else_block.stmts,
                    origins,
                    origin_to_launches,
                    stmt_origin_map,
                    &mut child_owners,
                );
                let any_other = child_owners.iter().any(|&o| o != target_launch);
                if (direct_owner == Some(target_launch) || child_owners.contains(&target_launch))
                    && !any_other
                {
                    kept_non_setup.push((idx, (*sid, stmt.clone())));
                } else if child_owners.contains(&target_launch) {
                    let sliced_then_stmts = slice_stmts_for_launch(
                        &then_block.stmts,
                        target_launch,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        remat_ctx,
                    )?;
                    let sliced_else_stmts = slice_stmts_for_launch(
                        &else_block.stmts,
                        target_launch,
                        origins,
                        origin_to_launches,
                        stmt_origin_map,
                        remat_ctx,
                    )?;
                    if !sliced_then_stmts.is_empty() || !sliced_else_stmts.is_empty() {
                        let mut sliced_then = then_block.clone();
                        sliced_then.stmts = sliced_then_stmts;
                        let mut sliced_else = else_block.clone();
                        sliced_else.stmts = sliced_else_stmts;
                        let sliced_joins =
                            if sliced_then.stmts.is_empty() || sliced_else.stmts.is_empty() {
                                if sliced_then.stmts.is_empty() {
                                    sliced_then.yields.clear();
                                }
                                if sliced_else.stmts.is_empty() {
                                    sliced_else.yields.clear();
                                }
                                Vec::new()
                            } else {
                                joins.clone()
                            };
                        kept_non_setup.push((
                            idx,
                            (
                                *sid,
                                Stmt::If {
                                    cond: cond.clone(),
                                    then_block: sliced_then,
                                    else_block: sliced_else,
                                    joins: sliced_joins,
                                },
                            ),
                        ));
                    }
                }
            }
            _ => {
                if direct_owner == Some(target_launch) {
                    kept_non_setup.push((idx, (*sid, stmt.clone())));
                }
            }
        }
    }

    if kept_non_setup.is_empty() {
        return Ok(Vec::new());
    }

    // Retain transitive closure of side-effect-free setup statements (`Let`,
    // `DivRem`, provably non-mutated `Load`, and pure value-producing `If`/`For`
    // with no scheduled child ops) referenced by `kept_non_setup`, preserving
    // original statement order.
    let mut needed_vals = HashSet::new();
    let mut local_defs = HashSet::new();
    let kept_non_setup_indices: HashSet<usize> =
        kept_non_setup.iter().map(|(idx, _)| *idx).collect();
    for (_, (_, s)) in &kept_non_setup {
        collect_stmt_defs_and_uses(s, &mut local_defs, &mut needed_vals);
    }
    let mut kept_setup_indices: HashSet<usize> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (idx, (sid, stmt)) in stmts.iter().enumerate() {
            if kept_setup_indices.contains(&idx) || kept_non_setup_indices.contains(&idx) {
                continue;
            }
            let defines_needed = match stmt {
                Stmt::Let { dst, .. }
                | Stmt::DivRem { dst, .. }
                | Stmt::Load { dst, .. } => needed_vals.contains(dst),
                Stmt::For { carries, body, .. }
                    if !carries.is_empty() && !block_has_side_effect(body) =>
                {
                    let is_pure_for = origins
                        .stmt_origin(*sid)
                        .and_then(|info| {
                            resolve_exact_owner_launch(info, origin_to_launches, stmt_origin_map)
                        })
                        .is_none()
                        && {
                            let mut owners = HashSet::new();
                            collect_owners_in_stmts(
                                &body.stmts,
                                origins,
                                origin_to_launches,
                                stmt_origin_map,
                                &mut owners,
                            );
                            owners.is_empty()
                        };
                    is_pure_for && carries.iter().any(|(v, _, _, _)| needed_vals.contains(v))
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } if !joins.is_empty()
                    && !block_has_side_effect(then_block)
                    && !block_has_side_effect(else_block) =>
                {
                    let is_pure_if = origins
                        .stmt_origin(*sid)
                        .and_then(|info| {
                            resolve_exact_owner_launch(info, origin_to_launches, stmt_origin_map)
                        })
                        .is_none()
                        && {
                            let mut owners = HashSet::new();
                            collect_owners_in_stmts(
                                &then_block.stmts,
                                origins,
                                origin_to_launches,
                                stmt_origin_map,
                                &mut owners,
                            );
                            collect_owners_in_stmts(
                                &else_block.stmts,
                                origins,
                                origin_to_launches,
                                stmt_origin_map,
                                &mut owners,
                            );
                            owners.is_empty()
                        };
                    is_pure_if
                        && joins.iter().any(|(param, _, _)| match param {
                            RegionParam::Scalar(v, _) => needed_vals.contains(v),
                            RegionParam::Tensor(_) => false,
                        })
                }
                _ => false,
            };
            if defines_needed {
                remat_ctx.verify_stmt_loads_rematerializable(*sid, stmt, target_launch)?;
                kept_setup_indices.insert(idx);
                let mut sdefs = HashSet::new();
                collect_stmt_defs_and_uses(stmt, &mut sdefs, &mut needed_vals);
                changed = true;
            }
        }
    }

    let mut non_setup_map: HashMap<usize, (StmtId, Stmt)> = kept_non_setup.into_iter().collect();
    let mut result = Vec::with_capacity(kept_setup_indices.len() + non_setup_map.len());
    for (idx, (sid, stmt)) in stmts.iter().enumerate() {
        if kept_setup_indices.contains(&idx) {
            result.push((*sid, stmt.clone()));
        } else if let Some(entry) = non_setup_map.remove(&idx) {
            result.push(entry);
        }
    }
    Ok(result)
}

/// Connect the two local phases of a split contraction to their physical
/// launches once. Other steps may precede, follow, or interleave this pair.
fn split_contract_roles(
    winning: &WinningRegionExecution,
) -> Result<HashMap<usize, (SourceOrigin, SplitReduceRole)>, LaunchRealizationError> {
    let mut roles = HashMap::new();
    for sub in &winning.origin_sub_dags {
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization,
            ..
        }) = &sub.alternative.payload
        else {
            continue;
        };
        let Some(split) = &realization.split else {
            continue;
        };
        let invalid = || {
            LaunchRealizationError::Invariant(format!(
                "split contraction {:?} must own a distinct partial and dependent merge",
                sub.origin
            ))
        };
        if split.partitions < 2 || sub.phase_provenance.len() != 2 || sub.launch_indices.len() != 2
        {
            return Err(invalid());
        }
        let mut launches = [None; 2];
        for phase in &sub.phase_provenance {
            let physical = phase.physical_launch_index as usize;
            let Some(local) = launches.get_mut(phase.local_launch_index as usize) else {
                return Err(invalid());
            };
            if phase.local_phase_index != 0
                || local.replace(physical).is_some()
                || !sub.launch_indices.contains(&phase.physical_launch_index)
                || !winning
                    .launch_units
                    .get(physical)
                    .is_some_and(|unit| unit.owned_origins.contains(&sub.origin))
            {
                return Err(invalid());
            }
            let role = split.role(phase.local_launch_index);
            if roles.insert(physical, (sub.origin, role)).is_some() {
                return Err(LaunchRealizationError::Infeasible(
                    "a split contraction requires its own partial and merge launches".into(),
                ));
            }
        }
        let [Some(partial), Some(merge)] = launches else {
            return Err(invalid());
        };
        // Artifact indices name kernels. The dependence orders submissions.
        if !winning
            .launch_edges
            .iter()
            .any(|edge| edge.from == partial && edge.to == merge)
        {
            return Err(invalid());
        }
    }
    Ok(roles)
}

struct SlicedLaunchPlan {
    arithmetic: std::sync::OnceLock<Result<LaunchArithmetic, LaunchRealizationError>>,
    launch_unit_idx: usize,
    split_role: Option<SplitReduceRole>,
    stmts: Vec<(StmtId, Stmt)>,
    domains: Vec<WorkDomainId>,
}

/// Strictly 1:1 launch slicing from `winning.launch_units` by exact scoped
/// `(EntryInstanceId, StmtId)` + `OriginRole`/phase — ZERO post-selection
/// coalescing, ZERO bare `StmtId` fallback, ZERO representative picking, and
/// ZERO unknown-domain dumping into group 0!
fn slice_launches_from_winning(
    lowered: &seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
    winning: &WinningRegionExecution,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    split_roles: &HashMap<usize, (SourceOrigin, SplitReduceRole)>,
) -> Result<Vec<SlicedLaunchPlan>, LaunchRealizationError> {
    let all_stmts = &lowered.program.body.stmts;
    if all_stmts.is_empty() {
        return Err(LaunchRealizationError::Invariant(
            "lowered LoopProgram has zero statements".to_string(),
        ));
    }

    if winning.launch_units.is_empty() && winning.launch_payloads.len() > 1 {
        return Err(LaunchRealizationError::Invariant(format!(
            "multi-launch WinningRegionExecution requested {} launches without explicit ComposedLaunchUnits — refusing post-selection heuristic partitioning",
            winning.launch_payloads.len()
        )));
    }
    if winning.launch_units.len() <= 1 {
        let all_domains: Vec<WorkDomainId> = lowered
            .program
            .work_domains
            .iter()
            .map(|wd| wd.id)
            .collect();
        return Ok(vec![SlicedLaunchPlan {
            arithmetic: Default::default(),
            launch_unit_idx: 0,
            split_role: None,
            stmts: all_stmts.clone(),
            domains: all_domains,
        }]);
    }

    // Build exact `(EntryInstanceId, StmtId) -> [(launch_idx, PhaseRoleFilter)]` map.
    let mut origin_counts: HashMap<SourceOrigin, usize> = HashMap::new();
    for unit in &winning.launch_units {
        if unit.owned_origins.is_empty() {
            return Err(LaunchRealizationError::Invariant(format!(
                "multi-launch ComposedLaunchUnit #{} ('{}') has empty owned_origins — refusing heuristic matching",
                unit.launch_index, unit.diagnostic_label
            )));
        }
        for &orig in &unit.owned_origins {
            *origin_counts.entry(orig).or_insert(0) += 1;
        }
    }

    let mut origin_seen: HashMap<SourceOrigin, usize> = HashMap::new();
    let mut origin_to_launches: HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>> = HashMap::new();
    for (li, unit) in winning.launch_units.iter().enumerate() {
        for &orig in &unit.owned_origins {
            let total = origin_counts[&orig];
            let pos = {
                let e = origin_seen.entry(orig).or_insert(0);
                let cur = *e;
                *e += 1;
                cur
            };
            let filter = match split_roles.get(&li) {
                Some((owner, role)) if *owner == orig => match role {
                    SplitReduceRole::Partial => PhaseRoleFilter::ProducerOrPartial,
                    SplitReduceRole::Merge => PhaseRoleFilter::ConsumerOrMerge,
                },
                _ => phase_role_filter_for_unit(unit, pos, total),
            };
            origin_to_launches.entry(orig).or_default().push((li, filter));
        }
    }

    // Fail closed if any two launches are nested inside a non-separable sequential/while loop!
    verify_no_non_separable_nested_launches(
        all_stmts,
        &lowered.origins,
        &origin_to_launches,
        stmt_origin_map,
    )?;

    // Collect scalar parameter ValIds (legal across all launches).
    let scalar_params: HashSet<ValId> = lowered
        .program
        .params
        .iter()
        .chain(lowered.program.body.params.iter())
        .filter_map(|p| match *p {
            RegionParam::Scalar(v, _) => Some(v),
            RegionParam::Tensor(_) => None,
        })
        .collect();

    let valid_domains: HashSet<WorkDomainId> =
        lowered.program.work_domains.iter().map(|wd| wd.id).collect();
    let mut sliced_plans: Vec<SlicedLaunchPlan> = Vec::with_capacity(winning.launch_units.len());
    let mut per_launch_defs: Vec<HashSet<ValId>> = Vec::with_capacity(winning.launch_units.len());
    let mut per_launch_uses: Vec<HashSet<ValId>> = Vec::with_capacity(winning.launch_units.len());
    let mut assigned_domains: HashSet<WorkDomainId> = HashSet::new();

    let remat_ctx = LoadRematContext::build(
        &lowered.program.tensors,
        all_stmts,
        &lowered.origins,
        &origin_to_launches,
        stmt_origin_map,
    );

    for (li, unit) in winning.launch_units.iter().enumerate() {
        let stmts = slice_stmts_for_launch(
            all_stmts,
            li,
            &lowered.origins,
            &origin_to_launches,
            stmt_origin_map,
            &remat_ctx,
        )?;
        if stmts.is_empty() {
            return Err(LaunchRealizationError::Invariant(format!(
                "infeasible decomposition: ComposedLaunchUnit #{li} ('{}', origins={:?}) matched zero lowered statements — refusing to coalesce or drop launch",
                unit.diagnostic_label, unit.owned_origins
            )));
        }
        let mut raw_domains = Vec::new();
        let mut defs = HashSet::new();
        let mut uses = HashSet::new();
        for (_, s) in &stmts {
            collect_stmt_work_domains(s, &valid_domains, &mut raw_domains);
            collect_stmt_defs_and_uses(s, &mut defs, &mut uses);
        }
        let mut domains = Vec::with_capacity(raw_domains.len());
        for wd in raw_domains {
            if assigned_domains.insert(wd) {
                domains.push(wd);
            }
        }
        per_launch_defs.push(defs);
        per_launch_uses.push(uses);
        sliced_plans.push(SlicedLaunchPlan {
            arithmetic: Default::default(),
            launch_unit_idx: li,
            split_role: split_roles.get(&li).map(|&(_, role)| role),
            stmts,
            domains,
        });
    }

    // Fail closed if any launch references an unmaterialized SSA ValId defined
    // strictly in ANOTHER launch (cannot cross a global launch boundary without
    // explicit memory materialization!).
    for (li, uses) in per_launch_uses.iter().enumerate() {
        for &v in uses {
            if per_launch_defs[li].contains(&v) || scalar_params.contains(&v) {
                continue;
            }
            if let Some(producer_li) = per_launch_defs
                .iter()
                .enumerate()
                .find_map(|(oi, d)| (oi != li && d.contains(&v)).then_some(oi))
            {
                return Err(LaunchRealizationError::Infeasible(format!(
                    "infeasible decomposition: launch #{li} ('{}') consumes unmaterialized SSA {v:?} produced by launch #{producer_li} ('{}') across a launch boundary",
                    winning.launch_units[li].diagnostic_label,
                    winning.launch_units[producer_li].diagnostic_label,
                )));
            }
            return Err(LaunchRealizationError::Infeasible(format!(
                "infeasible decomposition: launch #{li} ('{}') references SSA {v:?} with no local definition or scalar parameter after launch slicing",
                winning.launch_units[li].diagnostic_label,
            )));
        }
    }

    // Route the root program body's own container domain (`lowered.program.body.domain`,
    // which is not attached to any statement) to the launches slicing that root body,
    // and route any other unreferenced work domain strictly via exact `domain_origins`
    // (NEVER dumping unknown domains to launch 0!).
    let root_body_domain = lowered.program.body.domain;
    for wd in &lowered.program.work_domains {
        if assigned_domains.contains(&wd.id) {
            continue;
        }
        if wd.id == root_body_domain {
            if let Some(first) = sliced_plans.first_mut() {
                first.domains.push(wd.id);
            }
            continue;
        }
        let owner = lowered
            .origins
            .domain_origins
            .get(&wd.id)
            .and_then(|&info| {
                resolve_exact_owner_launch(info, &origin_to_launches, stmt_origin_map)
            })
            .ok_or_else(|| {
                LaunchRealizationError::Invariant(format!(
                    "unclaimed work domain {wd:?}, origin {:?}",
                    lowered.origins.domain_origins.get(&wd.id)
                ))
            })?;
        sliced_plans[owner].domains.push(wd.id);
    }

    Ok(sliced_plans)
}

fn collect_all_stmt_ids_in_stmt(sid: StmtId, stmt: &Stmt, out: &mut Vec<StmtId>) {
    out.push(sid);
    match stmt {
        Stmt::For { body, .. } => {
            for (isid, istmt) in &body.stmts {
                collect_all_stmt_ids_in_stmt(*isid, istmt, out);
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            for (isid, istmt) in cond_block.stmts.iter().chain(body.stmts.iter()) {
                collect_all_stmt_ids_in_stmt(*isid, istmt, out);
            }
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (isid, istmt) in then_block.stmts.iter().chain(else_block.stmts.iter()) {
                collect_all_stmt_ids_in_stmt(*isid, istmt, out);
            }
        }
        _ => {}
    }
}

/// Returns true iff `stmts` contains statements outside the located reduction
/// loop (e.g., fused RMSNorm epilogue stores after the reduction inside an
/// enclosing `ParFor`), in which case a standalone `PartitionedReduce` node
/// would omit the trailing epilogue.
fn stmts_have_non_reduction_siblings(stmts: &[(StmtId, Stmt)], red_stmts: &[StmtId]) -> bool {
    let red_set: HashSet<StmtId> = red_stmts.iter().copied().collect();
    fn walk(stmts: &[(StmtId, Stmt)], red_set: &HashSet<StmtId>) -> bool {
        for (sid, s) in stmts {
            if red_set.contains(sid) {
                continue;
            }
            match s {
                Stmt::For {
                    parallel: true,
                    body,
                    ..
                } => {
                    if walk(&body.stmts, red_set) {
                        return true;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if walk(&then_block.stmts, red_set) || walk(&else_block.stmts, red_set) {
                        return true;
                    }
                }
                _ => return true,
            }
        }
        false
    }
    walk(stmts, &red_set)
}

/// Locate the reduction loop statements inside `stmts` (either at top level or
/// nested inside an enclosing outer parallel loop or conditional guard) for an
/// already-realized `ReduceAttentionPayload::PartitionedReduce`.
fn locate_reduction_loop_stmts(stmts: &[(StmtId, Stmt)]) -> Option<Vec<StmtId>> {
    for (sid, s) in stmts {
        match s {
            Stmt::For {
                parallel: false,
                carries,
                ..
            } if !carries.is_empty() => {
                let mut out = Vec::new();
                collect_all_stmt_ids_in_stmt(*sid, s, &mut out);
                return Some(out);
            }
            Stmt::For {
                parallel: true,
                body,
                ..
            } => {
                if let Some(found) = locate_reduction_loop_stmts(&body.stmts) {
                    return Some(found);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = locate_reduction_loop_stmts(&then_block.stmts)
                    .or_else(|| locate_reduction_loop_stmts(&else_block.stmts))
                {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_parallel_axis_chain(stmt: &Stmt) -> Vec<(seismic_loop_ir::AxisId, SymExpr)> {
    let mut chain = Vec::new();
    let mut cur = stmt;
    while chain.len() < 3 {
        let Stmt::For {
            axis,
            start,
            end,
            step,
            parallel: true,
            carries,
            body,
            ..
        } = cur
        else {
            break;
        };
        if !carries.is_empty()
            || start.simplify() != SymExpr::Const(0)
            || step.simplify() != SymExpr::Const(1)
        {
            break;
        }
        chain.push((*axis, end.simplify()));
        if body.stmts.len() == 1 {
            cur = &body.stmts[0].1;
        } else {
            break;
        }
    }
    chain
}

/// Memory alias and write summary for a launch statement scope, derived from
/// `LoopProgram.tensors` (`StorageId` + `StorageAccess::Awaited`) and all
/// writes (`Store`, `Repack`, `Atomic`) in the scope.
struct LaunchScopeMemory {
    tensor_storage: HashMap<TensorId, seismic_loop_ir::StorageId>,
    tensor_views: HashMap<TensorId, seismic_loop_ir::PhysicalView>,
    awaited_storages: HashSet<seismic_loop_ir::StorageId>,
    written_storages: HashSet<seismic_loop_ir::StorageId>,
    has_unknown_write: bool,
}

impl LaunchScopeMemory {
    fn build(tensors: &[TensorDecl], stmts: &[(StmtId, Stmt)]) -> Self {
        let mut tensor_storage = HashMap::with_capacity(tensors.len());
        let mut tensor_views = HashMap::with_capacity(tensors.len());
        let mut awaited_storages = HashSet::new();
        for decl in tensors {
            tensor_storage.insert(decl.id, decl.view.storage);
            tensor_views.insert(decl.id, decl.view.clone());
            if matches!(decl.view.access, seismic_loop_ir::StorageAccess::Awaited) {
                awaited_storages.insert(decl.view.storage);
            }
        }
        let mut written_storages = HashSet::new();
        let mut has_unknown_write = false;
        for (_, stmt) in stmts {
            collect_stmt_written_storages(
                stmt,
                &tensor_storage,
                &mut written_storages,
                &mut has_unknown_write,
            );
        }
        Self {
            tensor_storage,
            tensor_views,
            awaited_storages,
            written_storages,
            has_unknown_write,
        }
    }

    fn storage_of(&self, tensor: TensorId) -> Option<seismic_loop_ir::StorageId> {
        self.tensor_storage.get(&tensor).copied()
    }

    fn view_of(&self, tensor: TensorId) -> Option<seismic_loop_ir::PhysicalView> {
        self.tensor_views.get(&tensor).cloned()
    }
}

fn collect_stmt_written_storages(
    stmt: &Stmt,
    tensor_storage: &HashMap<TensorId, seismic_loop_ir::StorageId>,
    written_storages: &mut HashSet<seismic_loop_ir::StorageId>,
    has_unknown_write: &mut bool,
) {
    match stmt {
        Stmt::Store { tensor, .. } | Stmt::Atomic { tensor, .. } => {
            if let Some(&sid) = tensor_storage.get(tensor) {
                written_storages.insert(sid);
            } else {
                *has_unknown_write = true;
            }
        }
        Stmt::Repack { dst, .. } => {
            if let Some(&sid) = tensor_storage.get(dst) {
                written_storages.insert(sid);
            } else {
                *has_unknown_write = true;
            }
        }
        Stmt::For { body, .. } => {
            for (_, inner) in &body.stmts {
                collect_stmt_written_storages(
                    inner,
                    tensor_storage,
                    written_storages,
                    has_unknown_write,
                );
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            for (_, inner) in cond_block.stmts.iter().chain(body.stmts.iter()) {
                collect_stmt_written_storages(
                    inner,
                    tensor_storage,
                    written_storages,
                    has_unknown_write,
                );
            }
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (_, inner) in then_block.stmts.iter().chain(else_block.stmts.iter()) {
                collect_stmt_written_storages(
                    inner,
                    tensor_storage,
                    written_storages,
                    has_unknown_write,
                );
            }
        }
        _ => {}
    }
}

/// A statement is pure launch setup ONLY when it has no side effects and, if it
/// is a `Stmt::Load`, its backing `StorageId` is known, non-`Awaited`, and
/// proven never written anywhere in the launch scope (including via any aliased
/// `TensorId` sharing the same `StorageId`, or any unknown-storage write).
fn stmt_is_pure_launch_setup_in_scope(stmt: &Stmt, mem: &LaunchScopeMemory) -> bool {
    match stmt {
        Stmt::Let { .. } | Stmt::DivRem { .. } => true,
        Stmt::Load { tensor, .. } => {
            if mem.has_unknown_write {
                return false;
            }
            let Some(storage) = mem.storage_of(*tensor) else {
                return false;
            };
            !mem.awaited_storages.contains(&storage) && !mem.written_storages.contains(&storage)
        }
        _ => false,
    }
}

struct RepackWriteSummary {
    has_dst_view: bool,
    has_row_index: bool,
    k_unit: PureExpr,
}

#[derive(Default)]
struct StmtMemorySummary {
    has_checks: bool,
    reads: Vec<seismic_schedule::planning::partition::ParticipantMemAccess>,
    writes: Vec<seismic_schedule::planning::partition::ParticipantMemAccess>,
    repack_writes: Vec<RepackWriteSummary>,
    let_axis_aliases: HashMap<ValId, seismic_loop_ir::AxisId>,
    let_expr_axes: HashMap<ValId, Vec<seismic_loop_ir::AxisId>>,
    defs: HashSet<ValId>,
    uses: HashSet<ValId>,
}

fn collect_pure_expr_axes(
    expr: &PureExpr,
    let_expr_axes: &HashMap<ValId, Vec<seismic_loop_ir::AxisId>>,
    out: &mut Vec<seismic_loop_ir::AxisId>,
) {
    match expr {
        PureExpr::Axis(ax) => {
            if !out.contains(ax) {
                out.push(*ax);
            }
        }
        PureExpr::Val(v) => {
            if let Some(axes) = let_expr_axes.get(v) {
                for ax in axes {
                    if !out.contains(ax) {
                        out.push(*ax);
                    }
                }
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_pure_expr_axes(arg, let_expr_axes, out),
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_expr_axes(lhs, let_expr_axes, out);
            collect_pure_expr_axes(rhs, let_expr_axes, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_expr_axes(a, let_expr_axes, out);
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_expr_axes(cond, let_expr_axes, out);
            collect_pure_expr_axes(then_val, let_expr_axes, out);
            collect_pure_expr_axes(else_val, let_expr_axes, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_expr_axes(a, let_expr_axes, out);
            collect_pure_expr_axes(b, let_expr_axes, out);
            collect_pure_expr_axes(c, let_expr_axes, out);
        }
        PureExpr::Const(_) | PureExpr::Extent { .. } => {}
    }
}

/// Returns `true` iff `expr` depends on at least one inner loop axis outside
/// `chain` and zero outer parallel axes in `chain`.
fn expr_owns_inner_axis(
    expr: &PureExpr,
    chain: &[(seismic_loop_ir::AxisId, SymExpr)],
    let_expr_axes: &HashMap<ValId, Vec<seismic_loop_ir::AxisId>>,
) -> bool {
    let mut axes = Vec::new();
    collect_pure_expr_axes(expr, let_expr_axes, &mut axes);
    !axes.is_empty() && axes.iter().all(|ax| !chain.iter().any(|(a, _)| a == ax))
}

impl StmtMemorySummary {
    fn from_stmts(stmts: &[(StmtId, Stmt)], mem: &LaunchScopeMemory) -> Self {
        let mut summary = Self::default();
        for (_, stmt) in stmts {
            collect_stmt_defs_and_uses(stmt, &mut summary.defs, &mut summary.uses);
            collect_stmt_memory_summary(stmt, mem, &mut summary);
        }
        summary
    }
}

fn collect_stmt_memory_summary(
    stmt: &Stmt,
    mem: &LaunchScopeMemory,
    out: &mut StmtMemorySummary,
) {
    use seismic_schedule::planning::partition::{resolve_exact_axis, ParticipantMemAccess};

    match stmt {
        Stmt::Check { .. } => out.has_checks = true,
        Stmt::Let { dst, expr, .. } => {
            if let Some(ax) = resolve_exact_axis(expr, &out.let_axis_aliases) {
                out.let_axis_aliases.insert(*dst, ax);
            }
            let mut axes = Vec::new();
            collect_pure_expr_axes(expr, &out.let_expr_axes, &mut axes);
            if !axes.is_empty() {
                out.let_expr_axes.insert(*dst, axes);
            }
        }
        Stmt::DivRem { dst, lhs, rhs, .. } => {
            let mut axes = Vec::new();
            collect_pure_expr_axes(lhs, &out.let_expr_axes, &mut axes);
            collect_pure_expr_axes(rhs, &out.let_expr_axes, &mut axes);
            if !axes.is_empty() {
                out.let_expr_axes.insert(*dst, axes);
            }
        }
        Stmt::Load {
            tensor, indices, ..
        } => {
            out.reads.push(ParticipantMemAccess {
                tensor: *tensor,
                view: mem.view_of(*tensor),
                indices: Some(indices.clone()),
                is_atomic: false,
            });
        }
        Stmt::Store {
            tensor, indices, ..
        } => {
            out.writes.push(ParticipantMemAccess {
                tensor: *tensor,
                view: mem.view_of(*tensor),
                indices: Some(indices.clone()),
                is_atomic: false,
            });
        }
        Stmt::Repack {
            src,
            dst,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            let dst_view = mem.view_of(*dst);
            out.reads.push(ParticipantMemAccess {
                tensor: *src,
                view: mem.view_of(*src),
                indices: None,
                is_atomic: false,
            });
            out.writes.push(ParticipantMemAccess {
                tensor: *dst,
                view: dst_view.clone(),
                indices: None,
                is_atomic: false,
            });
            out.repack_writes.push(RepackWriteSummary {
                has_dst_view: dst_view.is_some(),
                has_row_index: row_unit.is_some() || !dst_batch_indices.is_empty(),
                k_unit: k_unit.clone(),
            });
        }
        Stmt::Atomic {
            tensor, indices, ..
        } => {
            let acc = ParticipantMemAccess {
                tensor: *tensor,
                view: mem.view_of(*tensor),
                indices: Some(indices.clone()),
                is_atomic: true,
            };
            out.reads.push(acc.clone());
            out.writes.push(acc);
        }
        Stmt::For { body, .. } => {
            for (_, inner) in &body.stmts {
                collect_stmt_memory_summary(inner, mem, out);
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            for (_, inner) in cond_block.stmts.iter().chain(body.stmts.iter()) {
                collect_stmt_memory_summary(inner, mem, out);
            }
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (_, inner) in then_block.stmts.iter().chain(else_block.stmts.iter()) {
                collect_stmt_memory_summary(inner, mem, out);
            }
        }
        _ => {}
    }
}

struct ParallelLaunchEntry {
    stmts: Vec<(StmtId, Stmt)>,
    chain: Vec<(seismic_loop_ir::AxisId, SymExpr)>,
    summary: StmtMemorySummary,
}

fn parallel_entries_dependency_compatible(
    first: &ParallelLaunchEntry,
    second: &ParallelLaunchEntry,
    prefix_len: usize,
    allow_thread_axis: bool,
) -> bool {
    use seismic_schedule::planning::partition::accesses_proven_participant_local;

    let checked_len = if allow_thread_axis
        && first.chain.len() > prefix_len
        && second.chain.len() > prefix_len
    {
        prefix_len + 1
    } else {
        prefix_len
    };
    if checked_len == 0 || first.chain.len() < checked_len || second.chain.len() < checked_len {
        return false;
    }
    let axes_a: Vec<seismic_loop_ir::AxisId> = first
        .chain
        .iter()
        .take(checked_len)
        .map(|(ax, _)| *ax)
        .collect();
    let axes_b: Vec<seismic_loop_ir::AxisId> = second
        .chain
        .iter()
        .take(checked_len)
        .map(|(ax, _)| *ax)
        .collect();

    // RAW: first writes -> second reads
    for w in &first.summary.writes {
        for r in &second.summary.reads {
            if !accesses_proven_participant_local(
                w,
                r,
                &axes_a,
                &axes_b,
                &first.summary.let_axis_aliases,
                &second.summary.let_axis_aliases,
            ) {
                return false;
            }
        }
    }
    // WAR: first reads -> second writes
    for r in &first.summary.reads {
        for w in &second.summary.writes {
            if !accesses_proven_participant_local(
                r,
                w,
                &axes_a,
                &axes_b,
                &first.summary.let_axis_aliases,
                &second.summary.let_axis_aliases,
            ) {
                return false;
            }
        }
    }
    // WAW: first writes -> second writes
    for w1 in &first.summary.writes {
        for w2 in &second.summary.writes {
            if !accesses_proven_participant_local(
                w1,
                w2,
                &axes_a,
                &axes_b,
                &first.summary.let_axis_aliases,
                &second.summary.let_axis_aliases,
            ) {
                return false;
            }
        }
    }
    true
}

fn can_group_parallel_entry_into_run(
    existing: &[ParallelLaunchEntry],
    candidate: &ParallelLaunchEntry,
    new_prefix_len: usize,
    allow_thread_axis: bool,
) -> bool {
    if new_prefix_len == 0 {
        return false;
    }
    for (i, prev) in existing.iter().enumerate() {
        if !parallel_entries_dependency_compatible(
            prev,
            candidate,
            new_prefix_len,
            allow_thread_axis,
        ) {
            return false;
        }
        // If `new_prefix_len` shrank, re-verify compatibility between earlier pairs
        // under the smaller shared CTA prefix.
        for later in &existing[(i + 1)..] {
            if !parallel_entries_dependency_compatible(
                prev,
                later,
                new_prefix_len,
                allow_thread_axis,
            ) {
                return false;
            }
        }
    }
    true
}

fn common_parallel_prefix_extents(a: &[SymExpr], b: &[SymExpr]) -> Vec<SymExpr> {
    let mut out = Vec::new();
    for (ea, eb) in a.iter().zip(b.iter()) {
        if ea.simplify() == eb.simplify() {
            out.push(ea.simplify());
        } else {
            break;
        }
    }
    out
}

fn stmt_contains_any_id(sid: StmtId, stmt: &Stmt, targets: &HashSet<StmtId>) -> bool {
    if targets.contains(&sid) {
        return true;
    }
    match stmt {
        Stmt::For { body, .. } => body
            .stmts
            .iter()
            .any(|(isid, istmt)| stmt_contains_any_id(*isid, istmt, targets)),
        Stmt::While {
            cond_block, body, ..
        } => cond_block
            .stmts
            .iter()
            .chain(body.stmts.iter())
            .any(|(isid, istmt)| stmt_contains_any_id(*isid, istmt, targets)),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => then_block
            .stmts
            .iter()
            .chain(else_block.stmts.iter())
            .any(|(isid, istmt)| stmt_contains_any_id(*isid, istmt, targets)),
        _ => false,
    }
}

/// One dependency-valid, domain-complete launch group with its exact dispatch
/// grid, `ScheduledGraph`, and optional explicit `ScheduledCoordinateMap`
/// (populated when the innermost parallel axis is thread-tiled across `block_x`
/// via `CtaTiled(X, block_x)`). Used both to expose costable launch/grid/edge
/// counts to alternative costing and to enforce 1:1 realization post-selection.
#[derive(Clone, Debug)]
struct PlannedLaunchGroup {
    grid: DispatchGrid,
    graph: ScheduledGraph,
    coordinate_map_override: Option<seismic_schedule::ScheduledCoordinateMap>,
}

fn expr_mentions_axis(expr: &PureExpr, target: seismic_loop_ir::AxisId) -> bool {
    match expr {
        PureExpr::Axis(ax) => *ax == target,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => expr_mentions_axis(arg, target),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_axis(lhs, target) || expr_mentions_axis(rhs, target)
        }
        PureExpr::Math { args, .. } => args.iter().any(|a| expr_mentions_axis(a, target)),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_mentions_axis(cond, target)
                || expr_mentions_axis(then_val, target)
                || expr_mentions_axis(else_val, target)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_mentions_axis(a, target)
                || expr_mentions_axis(b, target)
                || expr_mentions_axis(c, target)
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
    }
}

fn block_reduction_loads_axis_innermost(
    block: &seismic_loop_ir::Block,
    col_ax: seismic_loop_ir::AxisId,
    in_reduction: bool,
) -> bool {
    block
        .stmts
        .iter()
        .any(|(_, s)| stmt_reduction_loads_axis_innermost(s, col_ax, in_reduction))
}

fn stmt_reduction_loads_axis_innermost(
    stmt: &Stmt,
    col_ax: seismic_loop_ir::AxisId,
    in_reduction: bool,
) -> bool {
    match stmt {
        Stmt::Load { indices, .. } if in_reduction => indices
            .last()
            .is_some_and(|idx| expr_mentions_axis(idx, col_ax)),
        Stmt::For { carries, body, .. } => {
            block_reduction_loads_axis_innermost(body, col_ax, in_reduction || !carries.is_empty())
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            block_reduction_loads_axis_innermost(cond_block, col_ax, in_reduction)
                || block_reduction_loads_axis_innermost(body, col_ax, in_reduction)
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            block_reduction_loads_axis_innermost(then_block, col_ax, in_reduction)
                || block_reduction_loads_axis_innermost(else_block, col_ax, in_reduction)
        }
        _ => false,
    }
}

fn block_has_local_scratch(block: &seismic_loop_ir::Block) -> bool {
    !block.local_scratches.is_empty()
        || block
            .stmts
            .iter()
            .any(|(_, s)| stmt_has_local_scratch(s))
}

fn stmt_has_local_scratch(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::For { body, .. } => block_has_local_scratch(body),
        Stmt::While {
            cond_block, body, ..
        } => block_has_local_scratch(cond_block) || block_has_local_scratch(body),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_local_scratch(then_block) || block_has_local_scratch(else_block),
        _ => false,
    }
}

fn block_has_any_loop(block: &seismic_loop_ir::Block) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_has_any_loop(s))
}

fn stmt_has_any_loop(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::For { .. } | Stmt::While { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_any_loop(then_block) || block_has_any_loop(else_block),
        _ => false,
    }
}

fn stmt_has_inner_loop_past_depth(stmt: &Stmt, depth: usize) -> bool {
    if depth == 0 {
        return stmt_has_any_loop(stmt);
    }
    match stmt {
        Stmt::For { body, .. } if body.stmts.len() == 1 => {
            stmt_has_inner_loop_past_depth(&body.stmts[0].1, depth - 1)
        }
        Stmt::For { body, .. } => {
            if depth == 1 {
                block_has_any_loop(body)
            } else {
                true
            }
        }
        _ => false,
    }
}

/// Complete dependency-driven grouping of a statement block into serialized
/// launch groups plus the implied inter-group `Data` edge count.
#[derive(Clone, Debug)]
struct PlannedLaunchGrouping {
    groups: Vec<PlannedLaunchGroup>,
    inter_group_edge_count: usize,
}

struct CpuLaunchGrouping {
    simd_lanes: u32,
    packet_axis: Option<usize>,
}

fn plan_parallel_or_control_launch_groups(
    lowered: &seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
    stmts: Vec<(StmtId, Stmt)>,
    domains: Vec<WorkDomainId>,
    block_x: u32,
    subgroup_size: u32,
    max_grid_dim: [u32; 3],
    cpu: Option<CpuLaunchGrouping>,
    facts: Option<&seismic_schedule::planning::ValEquiv>,
) -> Result<PlannedLaunchGrouping, LaunchRealizationError> {
    let packet_axis = cpu.as_ref().and_then(|c| c.packet_axis);
    let packet = block_x > 1 && packet_axis.is_some();
    let cpu_simd_lanes = cpu.map(|c| c.simd_lanes);
    let is_cpu = cpu_simd_lanes.is_some();
    let root_straight_line_domain = lowered
        .program
        .work_domains
        .iter()
        .find(|wd| {
            wd.id == lowered.program.body.domain
                && wd.kind == seismic_loop_ir::WorkDomainKind::StraightLine
        })
        .map(|wd| wd.id);
    let valid_domains: HashSet<WorkDomainId> = domains.iter().copied().collect();

    let scope_mem = LaunchScopeMemory::build(&lowered.program.tensors, &stmts);
    let allow_thread_axis = block_x > 1 && !packet;

    enum LaunchRun {
        Parallel {
            common_extents: Vec<SymExpr>,
            entries: Vec<ParallelLaunchEntry>,
        },
        Control {
            stmts: Vec<(StmtId, Stmt)>,
        },
    }

    let mut runs: Vec<LaunchRun> = Vec::new();
    let mut pending_setup: Vec<(StmtId, Stmt)> = Vec::new();

    for (sid, stmt) in stmts {
        if stmt_is_pure_launch_setup_in_scope(&stmt, &scope_mem) {
            pending_setup.push((sid, stmt));
            continue;
        }
        let chain = extract_parallel_axis_chain(&stmt);
        if !chain.is_empty() {
            let exts: Vec<SymExpr> = chain.iter().map(|(_, e)| e.clone()).collect();
            let mut entry_stmts = std::mem::take(&mut pending_setup);
            entry_stmts.push((sid, stmt));
            let summary = StmtMemorySummary::from_stmts(&entry_stmts, &scope_mem);
            let candidate = ParallelLaunchEntry {
                stmts: entry_stmts,
                chain,
                summary,
            };
            let merge_prefix_opt = match runs.last() {
                Some(LaunchRun::Parallel {
                    common_extents,
                    entries,
                }) => {
                    let prefix = common_parallel_prefix_extents(common_extents, &exts);
                    let can_merge = !prefix.is_empty()
                        && can_group_parallel_entry_into_run(
                            entries,
                            &candidate,
                            prefix.len(),
                            allow_thread_axis,
                        );
                    can_merge.then_some(prefix)
                }
                _ => None,
            };
            if let Some(prefix) = merge_prefix_opt {
                if let Some(LaunchRun::Parallel {
                    common_extents,
                    entries,
                }) = runs.last_mut()
                {
                    *common_extents = prefix;
                    entries.push(candidate);
                }
            } else {
                runs.push(LaunchRun::Parallel {
                    common_extents: exts,
                    entries: vec![candidate],
                });
            }
        } else {
            let mut ctrl_stmts = std::mem::take(&mut pending_setup);
            ctrl_stmts.push((sid, stmt));
            match runs.last_mut() {
                Some(LaunchRun::Control { stmts: prev }) => prev.extend(ctrl_stmts),
                _ => runs.push(LaunchRun::Control { stmts: ctrl_stmts }),
            }
        }
    }
    if !pending_setup.is_empty() {
        match runs.last_mut() {
            Some(LaunchRun::Control { stmts: prev }) => prev.extend(pending_setup),
            _ => runs.push(LaunchRun::Control {
                stmts: pending_setup,
            }),
        }
    }
    if runs.is_empty() {
        runs.push(LaunchRun::Control { stmts: Vec::new() });
    }

    let mut assigned_domains: HashSet<WorkDomainId> = HashSet::new();
    let mut groups = Vec::with_capacity(runs.len());

    for run in runs {
        match run {
            LaunchRun::Parallel {
                common_extents,
                entries,
            } => {
                // Trim degenerate trailing `Const(1)` CTA dimensions so `grid`
                // has no unused non-unit dimensions and every active CTA dim
                // maps 1-to-1 to a `CtaDirect` slot in `ExactOrderedParallelOut`.
                let checked = entries.iter().any(|e| e.summary.has_checks);
                if checked {
                    let [entry] = entries.as_slice() else {
                        return Err(LaunchRealizationError::Infeasible(
                            "checked parallel work cannot cross a node boundary".into(),
                        ));
                    };
                    checked::independent(entry, &scope_mem, lowered)?;
                }
                // Preserve unit axes so a tail of one keeps its mask.
                if packet {
                    for entry in &entries {
                        if packet_axis != common_extents.len().checked_sub(1) {
                            return Err(LaunchRealizationError::Infeasible(format!(
                                "CPU arithmetic axis {packet_axis:?} is not the innermost participant in {:?}", entry.chain
                            )));
                        }
                        if !parallel_entries_dependency_compatible(entry, entry, common_extents.len(), false) {
                            return Err(LaunchRealizationError::Infeasible(format!(
                                "CPU arithmetic requires independent participant coordinates for {:?}",
                                entry.chain
                            )));
                        }
                    }
                }
                let independent = checked || packet;
                let mut active_cta_extents = common_extents;
                while !independent && active_cta_extents.len() > 1
                    && active_cta_extents
                        .last()
                        .is_some_and(|e| e.simplify() == SymExpr::Const(1))
                {
                    active_cta_extents.pop();
                }
                let active_cta_dims = active_cta_extents.len();
                let all_entries_exact_rank =
                    entries.iter().all(|e| e.chain.len() == active_cta_dims);
                let innermost_ext = active_cta_extents
                    .last()
                    .map(|e| e.simplify())
                    .unwrap_or(SymExpr::Const(1));
                // Only true CTA-scoped `block.local_scratches` forbids `WarpTiled` /
                // `CtaTiled`. Global inter-launch `TensorRole::Scratch` buffers are
                // device-global tensors indexed per element and must never force
                // `WarpTiled` or `CtaTiled` kernels (such as `attention_output`)
                // onto `CtaLinearized`.
                let has_cta_local_scratch = entries
                    .iter()
                    .any(|e| e.stmts.iter().any(|(_, s)| stmt_has_local_scratch(s)));
                // A row-valued producer owns an inner store or repack packing
                // axis outside the parallel grid (including multi-plane KV
                // stores like `grp * 2` / `grp * words + w` and `Stmt::Repack`
                // `k_unit`). Leave its contiguous channels available for
                // cooperative work instead of serializing one row per lane.
                let owns_inner_row = !checked && active_cta_dims == 2 && all_entries_exact_rank
                    && entries.iter().any(|e| {
                        e.summary.writes.iter().any(|w| {
                            w.indices
                                .as_ref()
                                .and_then(|idx| idx.last())
                                .is_some_and(|index| {
                                    expr_owns_inner_axis(index, &e.chain, &e.summary.let_expr_axes)
                                })
                        }) || e.summary.repack_writes.iter().any(|rw| {
                            rw.has_dst_view
                                && rw.has_row_index
                                && expr_owns_inner_axis(
                                    &rw.k_unit,
                                    &e.chain,
                                    &e.summary.let_expr_axes,
                                )
                        })
                    });
                let needs_cta = has_cta_local_scratch || owns_inner_row;
                // Warp-tiled 2D `ExactOrderedParallelOut` (`WarpTiled`): when a 2D
                // GPU parallel launch over `[row(O), col(N)]` has a flat inner F32
                // carry-reduction (e.g. `readout_top_rows` / `readout_refine_rows`
                // bit-plane dot products or any wide-N GEMV reduction) under
                // `AdmitContract::Standard`, assign each warp `items_per_warp`
                // output columns across `grid.x = CeilDiv(N, warps_per_cta * items_per_warp)`
                // and `grid.y = O` so all 32 lanes coalesce along `K` (`uint4` /
                // `ld.global.v4.u32`), reuse activations across `items_per_warp`
                // tokens, and reduce via warp shuffles with 0 SMEM and 0 barriers.
                let sg = subgroup_size;
                let static_n_ok = match &innermost_ext {
                    SymExpr::Const(n) => *n >= i64::from(sg.max(1)),
                    _ => true,
                };
                let can_warp_tile_2d = !checked && !is_cpu
                    && active_cta_dims == 2
                    && all_entries_exact_rank
                    && !needs_cta
                    && !lowered.program.precision.has_any_exact_observable()
                    && sg >= 8
                    && sg.is_power_of_two()
                    && block_x >= sg
                    && block_x % sg == 0
                    && static_n_ok
                    && innermost_ext != SymExpr::Const(1)
                    && entries.iter().all(|e| {
                        let outer_axes = [e.chain[0].0, e.chain[1].0];
                        seismic_schedule::stmts_support_outer_2d_warp_tiled(&e.stmts, &outer_axes)
                            && !e
                                .stmts
                                .iter()
                                .any(|(_, s)| stmt_reduction_loads_axis_innermost(s, outer_axes[1], false))
                    });

                // Thread-tile the innermost parallel axis across `block_x` threads
                // (`CtaTiled(X, block_x)`) on GPU launches whenever every fused entry
                // has exact rank `active_cta_dims` (no extra `ThreadStrided` inner axis),
                // allocates no CTA-scoped `local_scratches` (preventing cross-lane
                // scratch aliasing when replacing 1 CTA/element with `block_x`
                // elements/CTA), and either:
                // - rank >= 2 (e.g. 2D `[M, F]` / `[M, CH]` or 3D `[M, G, N]`), OR
                // - rank == 1 pure elementwise leaf with no inner loops (preserving
                //   `row_coop_1d_grid` for 1D row-cooperative loops with inner reductions
                //   or inner parallel loops like RMSNorm).
                // Hardware `max_grid_dim` capping is delegated to the single owner
                // `LogicalParticipantMap::legalize_grid`.
                let can_tile_innermost = !can_warp_tile_2d
                    && (!is_cpu || independent)
                    && block_x > 1
                    // A coupled row packet owns the shared prefix. Unmapped
                    // trailing loops execute serially within each participant.
                    && (all_entries_exact_rank || packet)
                    && !needs_cta
                    && (independent || innermost_ext != SymExpr::Const(1))
                    && (independent || active_cta_dims >= 2
                        || entries.iter().all(|e| {
                            !e.stmts
                                .last()
                                .is_some_and(|(_, s)| stmt_has_inner_loop_past_depth(s, 1))
                        }));

                if independent && (has_cta_local_scratch || (block_x > 1 && !can_tile_innermost)) {
                    return Err(LaunchRealizationError::Infeasible(
                        "parallel work requires independent lane coordinates".into(),
                    ));
                }
                let (grid, coordinate_map_override) = if can_warp_tile_2d {
                    use seismic_schedule::participant::{
                        GridSpecializationBounds, LogicalParticipantMap, ParticipantAxis,
                        ParticipantBinding,
                    };
                    use seismic_schedule::{GpuAxisDim, RootExecutionMode};

                    let warps_per_cta = (block_x / sg).max(1);
                    let mut items_per_warp = 4u32;
                    if let SymExpr::Const(n) = innermost_ext {
                        if n > 0 {
                            while items_per_warp > 1
                                && (n as u64)
                                    .div_ceil(u64::from(warps_per_cta * items_per_warp))
                                    < 64
                            {
                                items_per_warp /= 2;
                            }
                        }
                    }
                    let tile_n = (warps_per_cta * items_per_warp).max(1);
                    let tiles_x = SymExpr::CeilDiv(
                        Box::new(innermost_ext.clone()),
                        Box::new(SymExpr::Const(i64::from(tile_n))),
                    )
                    .simplify();
                    let logical_gy = active_cta_extents[0].simplify();
                    let inner_binding = ParticipantBinding::WarpTiled {
                        subgroup_size: sg,
                        items_per_warp,
                    };
                    let mut lpm = LogicalParticipantMap {
                        root_mode: RootExecutionMode::ParallelGrid,
                        grid: DispatchGrid::Direct([tiles_x, logical_gy, SymExpr::Const(1)]),
                        block: [block_x, 1, 1],
                        subgroup_size: sg,
                        axes: Vec::new(),
                        coop_reduction: None,
                        multi_row_warp_mapping: None,
                        online_softmax_split_eligible: false,
                        promoted_output_axes: Vec::new(),
                        grid_stride_domains: Vec::new(),
                    };
                    let mut seen_axes = HashSet::new();
                    for entry in &entries {
                        let (ax0, ext0) = &entry.chain[0];
                        let (ax1, ext1) = &entry.chain[1];
                        if seen_axes.insert(*ax0) {
                            lpm.push_axis(ParticipantAxis::unit(
                                *ax0,
                                ext0.simplify(),
                                ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                            ));
                        }
                        if seen_axes.insert(*ax1) {
                            lpm.push_axis(ParticipantAxis::unit(
                                *ax1,
                                ext1.simplify(),
                                inner_binding.clone(),
                            ));
                        }
                    }
                    let bounds = GridSpecializationBounds::default();
                    lpm.legalize_grid(max_grid_dim, &bounds);
                    let legalized_grid = lpm.grid.clone();
                    (legalized_grid, Some(lpm.to_coordinate_map()))
                } else if can_tile_innermost {
                    use seismic_schedule::participant::{
                        GridSpecializationBounds, LogicalParticipantMap, ParticipantAxis,
                        ParticipantBinding,
                    };
                    use seismic_schedule::{GpuAxisDim, RootExecutionMode};

                    // Fission keeps the producer's axes first. A consumer
                    // can append singleton axes after the contiguous store
                    // axis. Keep every lexical coordinate and mask, but
                    // spend the CTA lanes on the useful store coordinate.
                    let last = active_cta_dims - 1;
                    let known = |e: &SymExpr| facts.and_then(|f| f.eval_sym_u64(e));
                    let tile_axis = if !is_cpu && !checked && known(&innermost_ext) == Some(1) {
                        active_cta_extents.iter().rposition(|e| known(e) != Some(1))
                            .filter(|&i| known(&active_cta_extents[i]).is_some_and(|n| n > 1)
                                && entries.iter().all(|entry| {
                                    !entry.summary.writes.is_empty() && entry.summary.writes.iter().all(|w| {
                                        !w.is_atomic && w.indices.as_ref().and_then(|idx| idx.last())
                                            .and_then(|index| seismic_schedule::planning::partition::resolve_exact_axis(
                                                index, &entry.summary.let_axis_aliases,
                                            )) == Some(entry.chain[i].0)
                                    })
                                })).unwrap_or(last)
                    } else {
                        last
                    };
                    let mut grid = [SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)];
                    let mut bindings = Vec::with_capacity(active_cta_dims);
                    for (i, extent) in active_cta_extents.iter().enumerate() {
                        if i == tile_axis {
                            grid[0] = SymExpr::CeilDiv(
                                Box::new(extent.clone()),
                                Box::new(SymExpr::Const(i64::from(block_x))),
                            ).simplify();
                            bindings.push(ParticipantBinding::CtaTiled {
                                dim: GpuAxisDim::X, tile_size: block_x,
                            });
                        } else {
                            let slot = active_cta_dims - i - usize::from(i < tile_axis);
                            grid[slot] = extent.simplify();
                            bindings.push(ParticipantBinding::CtaDirect {
                                dim: if slot == 1 { GpuAxisDim::Y } else { GpuAxisDim::Z },
                            });
                        }
                    }
                    let mut lpm = LogicalParticipantMap {
                        root_mode: RootExecutionMode::ParallelGrid,
                        grid: DispatchGrid::Direct(grid),
                        block: [block_x, 1, 1],
                        subgroup_size: subgroup_size.max(1),
                        axes: Vec::new(),
                        coop_reduction: None,
                        multi_row_warp_mapping: None,
                        online_softmax_split_eligible: false,
                        promoted_output_axes: Vec::new(),
                        grid_stride_domains: Vec::new(),
                    };
                    let mut seen_axes = HashSet::new();
                    for entry in &entries {
                        for ((axis, extent), binding) in entry.chain.iter().zip(&bindings) {
                            if seen_axes.insert(*axis) {
                                lpm.push_axis(ParticipantAxis::unit(
                                    *axis, extent.simplify(), binding.clone(),
                                ));
                            }
                        }
                    }
                    let bounds = GridSpecializationBounds::default();
                    lpm.legalize_grid(max_grid_dim, &bounds);
                    let legalized_grid = lpm.grid.clone();
                    (legalized_grid, Some(lpm.to_coordinate_map()))
                } else if !is_cpu && active_cta_dims == 2 && needs_cta && block_x > 1 {
                    use seismic_schedule::participant::{
                        GridSpecializationBounds, LogicalParticipantMap, ParticipantAxis,
                        ParticipantBinding,
                    };
                    use seismic_schedule::{GpuAxisDim, RootExecutionMode};

                    let ext0 = active_cta_extents[0].simplify();
                    let ext1 = active_cta_extents[1].simplify();
                    let mut lpm = LogicalParticipantMap {
                        root_mode: RootExecutionMode::ParallelGrid,
                        grid: DispatchGrid::Direct([ext1, ext0, SymExpr::Const(1)]),
                        block: [block_x, 1, 1],
                        subgroup_size: subgroup_size.max(1),
                        axes: Vec::new(),
                        coop_reduction: None,
                        multi_row_warp_mapping: None,
                        online_softmax_split_eligible: false,
                        promoted_output_axes: Vec::new(),
                        grid_stride_domains: Vec::new(),
                    };
                    let mut seen_axes = HashSet::new();
                    for entry in &entries {
                        if entry.chain.len() >= 2 {
                            let (ax0, e0) = &entry.chain[0];
                            let (ax1, e1) = &entry.chain[1];
                            if seen_axes.insert(*ax0) {
                                lpm.push_axis(ParticipantAxis::unit(
                                    *ax0,
                                    e0.simplify(),
                                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                                ));
                            }
                            if seen_axes.insert(*ax1) {
                                lpm.push_axis(ParticipantAxis::unit(
                                    *ax1,
                                    e1.simplify(),
                                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                                ));
                            }
                        }
                    }
                    let bounds = GridSpecializationBounds::default();
                    lpm.legalize_grid(max_grid_dim, &bounds);
                    let legalized_grid = lpm.grid.clone();
                    (legalized_grid, Some(lpm.to_coordinate_map()))
                } else {
                    let gx = active_cta_extents
                        .first()
                        .cloned()
                        .unwrap_or(SymExpr::Const(1));
                    let gy = active_cta_extents
                        .get(1)
                        .cloned()
                        .unwrap_or(SymExpr::Const(1));
                    let gz = active_cta_extents
                        .get(2)
                        .cloned()
                        .unwrap_or(SymExpr::Const(1));
                    (DispatchGrid::Direct([gx, gy, gz]), None)
                };
                let max_axes = if can_warp_tile_2d || can_tile_innermost {
                    active_cta_dims
                } else if allow_thread_axis {
                    active_cta_dims + 1
                } else {
                    active_cta_dims
                };
                let mut nodes = Vec::with_capacity(entries.len());
                for entry in entries {
                    let mut raw_domains = Vec::new();
                    let mut stmt_ids = Vec::with_capacity(entry.stmts.len());
                    for (esid, estmt) in &entry.stmts {
                        stmt_ids.push(*esid);
                        collect_stmt_work_domains(estmt, &valid_domains, &mut raw_domains);
                    }
                    let mut node_domains = Vec::new();
                    for wd in raw_domains {
                        if assigned_domains.insert(wd) {
                            node_domains.push(wd);
                        }
                    }
                    let parallel_output_axes: Vec<u32> = entry
                        .chain
                        .iter()
                        .take(max_axes)
                        .map(|(ax, _)| ax.0)
                        .collect();
                    let mapping = if let Some(simd_lanes) = cpu_simd_lanes {
                        ExecutionMapping::CpuSimd {
                            worker_axis: 0,
                            simd_axis: 0,
                            simd_lanes,
                        }
                    } else {
                        ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 0,
                        }
                    };
                    // A packet with the same proven participant coordinates
                    // executes consecutive stages locally. Keep the roots in
                    // one ordered node so no inter-node CTA fence is emitted.
                    if packet && !checked {
                        if let Some(ScheduledNode {
                            work_domains,
                            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                                stmts, parallel_output_axes: prior,
                            }, ..
                        }) = nodes.last_mut() {
                            if *prior == parallel_output_axes {
                                work_domains.extend(node_domains);
                                stmts.extend(stmt_ids);
                                continue;
                            }
                        }
                    }
                    nodes.push(ScheduledNode {
                        work_domains: node_domains,
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: stmt_ids,
                            parallel_output_axes,
                        },
                        mapping,
                        outputs: Vec::new(),
                    });
                }
                groups.push(PlannedLaunchGroup {
                    grid,
                    graph: ScheduledGraph { nodes },
                    coordinate_map_override,
                });
            }
            LaunchRun::Control { stmts: ctrl_stmts } => {
                // Correct-by-Construction: a true `ControlOrScalar` launch with no
                // CTA-bound parallel axes MUST execute on a unit `[1, 1, 1]` grid.
                let grid =
                    DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
                let mut raw_domains = Vec::new();
                for (_, estmt) in &ctrl_stmts {
                    collect_stmt_work_domains(estmt, &valid_domains, &mut raw_domains);
                }
                let mut node_domains = Vec::new();
                for wd in raw_domains {
                    if assigned_domains.insert(wd) {
                        node_domains.push(wd);
                    }
                }
                let mut launch_block = lowered.program.body.clone();
                launch_block.stmts = ctrl_stmts;
                let mapping = if is_cpu {
                    ExecutionMapping::CpuSimd {
                        worker_axis: 0,
                        simd_axis: 0,
                        simd_lanes: 1,
                    }
                } else {
                    ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 0,
                    }
                };
                let graph = ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: node_domains,
                        kind: ScheduledNodeKind::ControlOrScalar {
                            block: launch_block,
                        },
                        mapping,
                        outputs: Vec::new(),
                    }],
                };
                groups.push(PlannedLaunchGroup {
                    grid,
                    graph,
                    coordinate_map_override: None,
                });
            }
        }
    }

    // Assign the enclosing program root StraightLine domain (if present in `domains`)
    // to the first non-empty node, never dumping non-root orphan domains onto the last node.
    if let Some(root_wd) = root_straight_line_domain {
        if valid_domains.contains(&root_wd) && !assigned_domains.contains(&root_wd) {
            if let Some(first_node) = groups.first_mut().and_then(|g| g.graph.nodes.first_mut()) {
                assigned_domains.insert(root_wd);
                first_node.work_domains.push(root_wd);
            }
        }
    }

    let orphan_domains: Vec<WorkDomainId> = domains
        .iter()
        .copied()
        .filter(|wd| !assigned_domains.contains(wd))
        .collect();
    if !orphan_domains.is_empty() {
        return Err(LaunchRealizationError::Invariant(format!(
            "orphan WorkDomainId(s) {orphan_domains:?} not owned by any statement in launch — refusing to attach leftover domains to last node"
        )));
    }

    let inter_group_edge_count = groups.len().saturating_sub(1);
    Ok(PlannedLaunchGrouping {
        groups,
        inter_group_edge_count,
    })
}

fn build_parallel_or_control_launch(
    lowered: &seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
    winning: &WinningRegionExecution,
    launch_idx: usize,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    stmts: Vec<(StmtId, Stmt)>,
    domains: Vec<WorkDomainId>,
    device_spec: &DeviceSpec,
) -> Result<(ResolvedLaunchPayload, ScheduledGraph), LaunchRealizationError> {
    // Before `stmts` is moved into grouping, prove any symbolic innermost F32 scratch
    // extent via `val_equiv` so CTA-cooperative bounded-SMEM promotion (e.g. Gemma-4
    // `W = 2*P + S = 512` `prepared_k`/`prepared_v`) avoids global `PerCta` fallback.
    let proven_scratch_w: Option<(SymExpr, u32)> = val_equiv.and_then(|ve| {
        let tensor_storage: HashMap<TensorId, seismic_loop_ir::StorageId> = lowered
            .program
            .tensors
            .iter()
            .map(|d| (d.id, d.view.storage))
            .collect();
        let mut written_storages = HashSet::new();
        let mut has_unknown_write = false;
        for (_, stmt) in &stmts {
            collect_stmt_written_storages(
                stmt,
                &tensor_storage,
                &mut written_storages,
                &mut has_unknown_write,
            );
        }
        // Collect all written symbolic F32 scratch innermost extents proven by
        // `val_equiv` rather than stopping at declaration order; skip if unknown writes
        // are present and pick deterministically by maximum proven `w_val` (so e.g.
        // `W=512` `prepared_k`/`prepared_v` is never shadowed by an unrelated smaller
        // scratch declared earlier).
        if has_unknown_write {
            return None;
        }
        let mut best: Option<(SymExpr, u32, String)> = None;
        for decl in &lowered.program.tensors {
            if decl.role != TensorRole::Scratch
                || decl.view.decoded_dtype != seismic_lang::types::DType::F32
                || !written_storages.contains(&decl.view.storage)
            {
                continue;
            }
            let Some(ext) = decl.view.extents.last().map(|e| e.simplify()) else {
                continue;
            };
            if matches!(ext, SymExpr::Const(_)) {
                continue;
            }
            let Some(w_val) = ve
                .eval_sym_u32(&ext)
                .filter(|&w| w > 0 && w <= seismic_schedule::DECODE_W_FAST_CAP)
            else {
                continue;
            };
            let key = format!("{ext:?}");
            let replace = match &best {
                None => true,
                Some((_, best_w, best_key)) => w_val > *best_w || (w_val == *best_w && key < *best_key),
            };
            if replace {
                best = Some((ext, w_val, key));
            }
        }
        best.map(|(ext, w_val, _)| (ext, w_val))
    });
    let spec = winning.launch_units.get(launch_idx)
        .map(|unit| &unit.launch_payload)
        .or_else(|| winning.launch_payloads.get(launch_idx))
        .map(|payload| &payload.physical_spec)
        .ok_or_else(|| LaunchRealizationError::Invariant(format!(
            "missing physical launch specification for launch #{launch_idx}"
        )))?;
    let subgroup_size = spec.subgroup_width;
    let arithmetic = &spec.instruction_demand.arithmetic;
    if arithmetic.requires_scalar_scope() && arithmetic.packet_axis_slot().is_some()
        && device_spec.cpu_simd_lanes().is_some_and(|lanes| !arithmetic.fits(spec.block_threads, lanes))
    {
        return Err(LaunchRealizationError::Infeasible(format!(
            "CPU participant packet disagrees with coupled launch width {}", spec.block_threads
        )));
    }
    let grouping = plan_parallel_or_control_launch_groups(
        lowered,
        stmts,
        domains,
        spec.block_threads,
        subgroup_size,
        device_spec.limits().max_grid_dim,
        device_spec.cpu_simd_lanes().map(|simd_lanes| CpuLaunchGrouping {
            simd_lanes,
            packet_axis: spec.instruction_demand.arithmetic.packet_axis_slot(),
        }),
        val_equiv,
    )?;
    if grouping.groups.len() != 1 {
        let origins = winning
            .launch_units
            .get(launch_idx)
            .map(|u| u.owned_origins.as_slice())
            .unwrap_or(&[]);
        return Err(LaunchRealizationError::Infeasible(format!(
            "infeasible post-selection realization: priced launch #{launch_idx} (origins={origins:?}) requires {} serialized launch groups ({} inter-group Data edge(s)) due to dependencies, aliased setup loads, or disjoint parallel axes — refusing uncosted post-selection launch splitting",
            grouping.groups.len(),
            grouping.inter_group_edge_count,
        )));
    }
    let group = grouping.groups.into_iter().next().expect("checked len == 1");
    let mut resolved = ResolvedLaunchPayload::from_winning_region(winning, launch_idx, group.grid)
        .map_err(LaunchRealizationError::Invariant)?;
    if let Some(cmap) = group.coordinate_map_override {
        resolved = resolved.with_output_mapping(cmap, &group.graph);
    }
    if let Some((w_sym, w_val)) = proven_scratch_w {
        resolved = resolved.with_known_head_dim_w((w_sym, w_val));
    }
    Ok((resolved, group.graph))
}

/// Bind the chosen matrix schedule to the exact output of scan fission.
/// Statement traversal below is only for coverage, never operand discovery.
fn build_matrix_chunked_wy_launch(
    lowered: &seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
    winning: &WinningRegionExecution,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    plan: &SlicedLaunchPlan,
    phases: &seismic_schedule::planning::providers::scan_wy::MatrixWyPhasePlan,
) -> Result<(ResolvedLaunchPayload, ScheduledGraph), LaunchRealizationError> {
    let launch_idx = plan.launch_unit_idx;
    let [(outer_sid, outer_stmt)] = plan.stmts.as_slice() else {
        return Err(LaunchRealizationError::Infeasible(format!(
            "MatrixChunkedWy needs one fissioned stage, got {}", plan.stmts.len()
        )));
    };
    let scan = lowered.fissioned_matrix_scans.get(outer_sid).ok_or_else(|| {
        LaunchRealizationError::Infeasible(format!(
            "MatrixChunkedWy stage {outer_sid:?} has no eligible fissioned matrix scan"
        ))
    })?;
    let origin = stmt_origin_map
        .and_then(|m| m.get(&scan.source_origin.stmt_id))
        .copied()
        .unwrap_or(scan.source_origin);
    let Some(unit) = winning.launch_units.get(launch_idx) else {
        return Err(LaunchRealizationError::Invariant(format!(
            "MatrixChunkedWy has no launch unit #{launch_idx}"
        )));
    };
    if !unit.owned_origins.contains(&origin) {
        return Err(LaunchRealizationError::Invariant(format!(
            "MatrixChunkedWy launch #{launch_idx} does not own {origin:?}"
        )));
    }
    let find_decl = |tid: TensorId| -> Result<&seismic_loop_ir::TensorDecl, LaunchRealizationError> {
        lowered
            .program
            .tensors
            .iter()
            .find(|t| t.id == tid)
            .ok_or_else(|| {
                LaunchRealizationError::Infeasible(format!(
                    "MatrixChunkedWy missing TensorDecl for {tid:?}"
                ))
            })
    };
    let q_decl = find_decl(scan.q_tensor)?;
    let k_decl = find_decl(scan.k_tensor)?;
    let v_decl = find_decl(scan.v_tensor)?;
    let d_decl = find_decl(scan.d_tensor)?;
    let b_decl = find_decl(scan.b_tensor)?;
    let s0_decl = find_decl(scan.s0_tensor)?;
    let dst_decl = find_decl(scan.dst_state_tensor)?;
    let out_decl = find_decl(scan.out_tensor)?;

    if q_decl.view.extents.len() != 4
        || k_decl.view.extents.len() != 4
        || v_decl.view.extents.len() != 4
        || d_decl.view.extents.len() != 3
        || b_decl.view.extents.len() != 3
        || s0_decl.view.extents.len() != 4
        || dst_decl.view.extents.len() != 4
        || out_decl.view.extents.len() != 4
    {
        return Err(LaunchRealizationError::Infeasible(
            "MatrixChunkedWy requires promoted pooled scratch ranks ([B,NV,S,W], [B,NV,S], [B,NV,W,W], [B,NV,M,W])"
                .to_string(),
        ));
    }
    let pool_step_extent = q_decl.view.extents[2].simplify();
    if k_decl.view.extents[2].simplify() != pool_step_extent
        || v_decl.view.extents[2].simplify() != pool_step_extent
        || d_decl.view.extents[2].simplify() != pool_step_extent
        || b_decl.view.extents[2].simplify() != pool_step_extent
    {
        return Err(LaunchRealizationError::Infeasible(
            "MatrixChunkedWy requires matching pool_step_extent across q/k/v/d/b pooled scratches"
                .to_string(),
        ));
    }
    let out_step_extent = out_decl.view.extents[2].simplify();

    let grid_x = SymExpr::CeilDiv(
        Box::new(scan.w_extent.clone()),
        Box::new(SymExpr::Const(i64::from(phases.tile.bv))),
    ).simplify();
    let grid = DispatchGrid::Direct([grid_x, scan.nv_extent.clone(), scan.b_extent.clone()]);
    let resolved = ResolvedLaunchPayload::from_winning_region(winning, launch_idx, grid)
        .map_err(LaunchRealizationError::Invariant)?;
    if resolved.local_layout.total_smem_bytes != phases.smem_bytes {
        return Err(LaunchRealizationError::Invariant(
            "MatrixChunkedWy launch layout changed after tile selection".to_string(),
        ));
    }
    let mut stmts = Vec::new();
    collect_all_stmt_ids_in_stmt(*outer_sid, outer_stmt, &mut stmts);
    let spec = seismic_schedule::MatrixChunkedWyNodeSpec {
        stmts,
        phases: phases.clone(),
        scan: scan.clone(),
        pool_step_extent,
        out_step_extent,
    };
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: plan.domains.clone(),
            kind: ScheduledNodeKind::MatrixChunkedWy {
                spec: Box::new(spec),
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 0,
            },
            outputs: Vec::new(),
        }],
    };
    Ok((resolved, graph))
}

struct BoundContraction<'a> {
    contract: &'a LoweredContraction,
    stmts: &'a [StmtId],
    carry: ValId,
    output: TensorId,
}

/// Bind only the handle emitted for this scoped source and this launch slice.
/// An entry-local ID can collide with another entry's composed statement ID.
fn bind_lowered_contraction<'a>(
    contractions: &'a [LoweredContraction],
    owners: &[SourceOrigin],
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    launch_stmts: &HashSet<StmtId>,
    operands: [TensorId; 2],
    role: Option<SplitReduceRole>,
) -> Result<BoundContraction<'a>, LaunchRealizationError> {
    let reduction = |contract: &'a LoweredContraction| -> &'a [StmtId] {
        match role {
            Some(SplitReduceRole::Merge) => &contract.split_merge_stmts,
            _ => &contract.reduction_stmts,
        }
    };
    let mut matches = contractions.iter().filter(|&contract| {
        let origin = scoped_origin(contract.source_origin, stmt_origin_map);
        owners.contains(&origin)
            && reduction(contract)
                .first()
                .is_some_and(|sid| launch_stmts.contains(sid))
    });
    let Some(contract) = matches.next() else {
        return Err(LaunchRealizationError::Infeasible(format!(
            "scheduled contraction {owners:?} has no reduction in its launch slice"
        )));
    };
    if matches.next().is_some() {
        return Err(LaunchRealizationError::Invariant(format!(
            "multiple lowered contractions belong to one scheduled contraction {owners:?}"
        )));
    }
    if contract.operands != operands {
        return Err(LaunchRealizationError::Invariant(format!(
            "contraction {owners:?} lowered operands {:?} disagree with selected operands {operands:?}",
            contract.operands
        )));
    }
    let stmts = reduction(contract);
    if !stmts.iter().all(|sid| launch_stmts.contains(sid)) {
        return Err(LaunchRealizationError::Infeasible(format!(
            "launch slice splits the reduction of contraction {owners:?}"
        )));
    }
    if let Some(body) = &contract.output_body {
        let publishes_output = role != Some(SplitReduceRole::Partial);
        if body.stmts.iter().any(|sid| launch_stmts.contains(sid) != publishes_output) {
            return Err(LaunchRealizationError::Infeasible(format!(
                "launch slice disagrees with output ownership of contraction {owners:?}"
            )));
        }
    }
    if role.is_some() != contract.split_partial.is_some() {
        return Err(LaunchRealizationError::Invariant(format!(
            "contraction {owners:?} has inconsistent partition ownership"
        )));
    }
    let other_phase = match role {
        Some(SplitReduceRole::Partial) => &contract.split_merge_stmts[..],
        Some(SplitReduceRole::Merge) => &contract.reduction_stmts[..],
        None => &[],
    };
    if other_phase.iter().any(|sid| launch_stmts.contains(sid)) {
        return Err(LaunchRealizationError::Invariant(format!(
            "both reductions of split contraction {owners:?} occupy the same launch"
        )));
    }
    let (carry, output) = if role == Some(SplitReduceRole::Partial) {
        contract
            .split_partial_carry
            .zip(contract.split_partial)
            .ok_or_else(|| {
                LaunchRealizationError::Invariant(format!(
                    "split contraction {owners:?} lacks a partial result"
                ))
            })?
    } else {
        let output = contract.output_tensor.ok_or_else(|| {
            LaunchRealizationError::Infeasible(format!(
                "tiled contraction {owners:?} needs a materialized destination, got an inline SSA value"
            ))
        })?;
        (contract.carry, output)
    };
    Ok(BoundContraction {
        contract,
        stmts,
        carry,
        output,
    })
}

/// Both launches refer to the single storage declaration allocated by lowering.
/// Its first three dimensions enumerate output values, the last enumerates
/// contiguous F32 contributions for one output.
fn contract_split_spec(
    tensors: &[TensorDecl],
    contract: &LoweredContraction,
    role: SplitReduceRole,
    partitions: u32,
) -> Result<SplitReduceSpec, LaunchRealizationError> {
    let invalid = || {
        LaunchRealizationError::Invariant(format!(
            "split contraction {:?} needs a [M,G,N,P] F32 partial and partition axis (partitions={partitions})",
            contract.source_origin
        ))
    };
    let partial_tensor = contract.split_partial.ok_or_else(invalid)?;
    let axis = contract.split_partition_axis.ok_or_else(invalid)?;
    let count_param = contract.split_partitions_param.ok_or_else(invalid)?;
    let decl = tensors
        .iter()
        .find(|d| d.id == partial_tensor)
        .ok_or_else(invalid)?;
    let [m, g, n, count] = decl.view.extents.as_slice() else {
        return Err(invalid());
    };
    let partitions_expr = SymExpr::Param(count_param);
    if decl.role != TensorRole::Scratch
        || decl.view.decoded_dtype != DType::F32
        || *count != partitions_expr
    {
        return Err(invalid());
    }
    let outer_extent = [g, n].into_iter().fold(m.clone(), |extent, dim| {
        SymExpr::Mul(Box::new(extent), Box::new(dim.clone())).simplify()
    });
    Ok(SplitReduceSpec {
        role,
        partitions: partitions_expr,
        outer_extent,
        outer_axis: Some(axis),
        partial_tensor,
        state_len: 1,
    })
}

fn scoped_origin(
    origin: SourceOrigin,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
) -> SourceOrigin {
    stmt_origin_map
        .and_then(|map| map.get(&origin.stmt_id))
        .copied()
        .unwrap_or(origin)
}

/// Returns the first `ValId` transitively referenced by `body.stmts` that has
/// no producer inside `body.stmts`, is not `carry`, is not an external scalar
/// parameter of `program`, and cannot be rematerialized from a pure
/// `Let`/`DivRem`, an unguarded `TensorRole::Input` `Load`, or an unguarded
/// read-only cross-launch `TensorRole::Scratch` `Load` (not written by this
/// launch) in `program.body` (matching `ProgramIndex::val_defs` +
/// `read_only_scratch_tensors` in `seismic_codegen::lower`).
fn find_unbound_contract_output_body_val(
    program: &seismic_loop_ir::LoopProgram,
    carry: seismic_loop_ir::ValId,
    body: &seismic_loop_ir::compute::to_loop_ir::ContractOutputBody,
    launch_written_tensors: &HashSet<TensorId>,
) -> Option<seismic_loop_ir::ValId> {
    use seismic_loop_ir::{Block, PureExpr, RegionParam, RegionValue, Stmt, ValId};

    fn collect_pure_uses(expr: &PureExpr, uses: &mut Vec<ValId>) {
        match expr {
            PureExpr::Val(v) => uses.push(*v),
            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => collect_pure_uses(arg, uses),
            PureExpr::Math { args, .. } => {
                for a in args {
                    collect_pure_uses(a, uses);
                }
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                collect_pure_uses(lhs, uses);
                collect_pure_uses(rhs, uses);
            }
            PureExpr::Fma { a, b, c, .. } => {
                collect_pure_uses(a, uses);
                collect_pure_uses(b, uses);
                collect_pure_uses(c, uses);
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                collect_pure_uses(cond, uses);
                collect_pure_uses(then_val, uses);
                collect_pure_uses(else_val, uses);
            }
        }
    }

    fn collect_sym_uses(expr: &SymExpr, uses: &mut Vec<ValId>) {
        match expr {
            SymExpr::Param(v) => uses.push(*v),
            SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                collect_sym_uses(a, uses);
                collect_sym_uses(b, uses);
            }
        }
    }

    fn collect_stmt_defs_uses(stmt: &Stmt, defs: &mut HashSet<ValId>, uses: &mut Vec<ValId>) {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                collect_pure_uses(expr, uses);
                defs.insert(*dst);
            }
            Stmt::DivRem { dst, lhs, rhs, .. } => {
                collect_pure_uses(lhs, uses);
                collect_pure_uses(rhs, uses);
                defs.insert(*dst);
            }
            Stmt::Load { dst, indices, .. } => {
                for ix in indices {
                    collect_pure_uses(ix, uses);
                }
                defs.insert(*dst);
            }
            Stmt::Store { indices, value, .. } => {
                for ix in indices {
                    collect_pure_uses(ix, uses);
                }
                collect_pure_uses(value, uses);
            }
            Stmt::Atomic {
                dst_val,
                indices,
                args,
                ..
            } => {
                for ix in indices {
                    collect_pure_uses(ix, uses);
                }
                for a in args {
                    collect_pure_uses(a, uses);
                }
                defs.insert(*dst_val);
            }
            Stmt::Repack {
                src_batch_indices,
                dst_batch_indices,
                ..
            } => {
                for ix in src_batch_indices.iter().chain(dst_batch_indices) {
                    collect_pure_uses(ix, uses);
                }
            }
            Stmt::For {
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                collect_sym_uses(start, uses);
                collect_sym_uses(end, uses);
                collect_sym_uses(step, uses);
                for (v, _, init, next) in carries {
                    collect_pure_uses(init, uses);
                    defs.insert(*v);
                    collect_pure_uses(next, uses);
                }
                for (_, s) in &body.stmts {
                    collect_stmt_defs_uses(s, defs, uses);
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                collect_pure_uses(cond, uses);
                for (_, s) in &then_block.stmts {
                    collect_stmt_defs_uses(s, defs, uses);
                }
                for (_, s) in &else_block.stmts {
                    collect_stmt_defs_uses(s, defs, uses);
                }
                for (param, t_yld, e_yld) in joins {
                    if let RegionParam::Scalar(v, _) = *param {
                        defs.insert(v);
                    }
                    if let RegionValue::Scalar(e, _) = t_yld {
                        collect_pure_uses(e, uses);
                    }
                    if let RegionValue::Scalar(e, _) = e_yld {
                        collect_pure_uses(e, uses);
                    }
                }
            }
            Stmt::While {
                carries,
                cond_block,
                cond,
                body,
                ..
            } => {
                for (v, _, init, next) in carries {
                    collect_pure_uses(init, uses);
                    defs.insert(*v);
                    collect_pure_uses(next, uses);
                }
                for (_, s) in &cond_block.stmts {
                    collect_stmt_defs_uses(s, defs, uses);
                }
                collect_pure_uses(cond, uses);
                for (_, s) in &body.stmts {
                    collect_stmt_defs_uses(s, defs, uses);
                }
            }
            Stmt::Check { cond, .. } => collect_pure_uses(cond, uses),
            Stmt::Return { value } => {
                if let RegionValue::Scalar(e, _) = value {
                    collect_pure_uses(e, uses);
                }
            }
        }
    }

    fn block_has_store(block: &Block) -> bool {
        block.stmts.iter().any(|(_, s)| match s {
            Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
            Stmt::For { body, .. } => block_has_store(body),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => block_has_store(then_block) || block_has_store(else_block),
            Stmt::While { cond_block, body, .. } => {
                block_has_store(cond_block) || block_has_store(body)
            }
            _ => false,
        })
    }

    fn index_block<'a>(
        block: &'a Block,
        input_tensors: &HashSet<TensorId>,
        in_seq_or_guard: bool,
        stmts: &mut HashMap<StmtId, &'a Stmt>,
        val_defs: &mut HashMap<ValId, &'a Stmt>,
    ) {
        for (sid, stmt) in &block.stmts {
            stmts.insert(*sid, stmt);
            match stmt {
                Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } => {
                    val_defs.entry(*dst).or_insert(stmt);
                }
                Stmt::Load { dst, tensor, .. }
                    if !in_seq_or_guard && input_tensors.contains(tensor) =>
                {
                    val_defs.entry(*dst).or_insert(stmt);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    let pure_if = !joins.is_empty()
                        && !block_has_store(then_block)
                        && !block_has_store(else_block);
                    if pure_if {
                        for (p, _, _) in joins {
                            if let RegionParam::Scalar(v, _) = *p {
                                val_defs.entry(v).or_insert(stmt);
                            }
                        }
                    }
                    index_block(then_block, input_tensors, true, stmts, val_defs);
                    index_block(else_block, input_tensors, true, stmts, val_defs);
                }
                Stmt::For { parallel, body, .. } => {
                    index_block(body, input_tensors, in_seq_or_guard || !*parallel, stmts, val_defs);
                }
                Stmt::While { cond_block, body, .. } => {
                    index_block(cond_block, input_tensors, true, stmts, val_defs);
                    index_block(body, input_tensors, true, stmts, val_defs);
                }
                _ => {}
            }
        }
    }

    let remat_readable_tensors: HashSet<TensorId> = program
        .tensors
        .iter()
        .filter(|t| {
            t.role == TensorRole::Input
                || (t.role == TensorRole::Scratch && !launch_written_tensors.contains(&t.id))
        })
        .map(|t| t.id)
        .collect();
    let scalar_params: HashSet<ValId> = program
        .params
        .iter()
        .filter_map(|p| match *p {
            RegionParam::Scalar(v, _) => Some(v),
            RegionParam::Tensor(_) => None,
        })
        .collect();
    let mut stmt_map = HashMap::new();
    let mut val_defs = HashMap::new();
    index_block(
        &program.body,
        &remat_readable_tensors,
        false,
        &mut stmt_map,
        &mut val_defs,
    );

    let mut local_defs = HashSet::new();
    local_defs.insert(carry);
    let mut worklist = Vec::new();
    for sid in &body.stmts {
        if let Some(&stmt) = stmt_map.get(sid) {
            collect_stmt_defs_uses(stmt, &mut local_defs, &mut worklist);
        }
    }

    let mut visited = HashSet::new();
    while let Some(vid) = worklist.pop() {
        if local_defs.contains(&vid) || scalar_params.contains(&vid) || !visited.insert(vid) {
            continue;
        }
        let Some(&def_stmt) = val_defs.get(&vid) else {
            return Some(vid);
        };
        let mut ignore_defs = HashSet::new();
        collect_stmt_defs_uses(def_stmt, &mut ignore_defs, &mut worklist);
    }
    None
}

/// Grid and tile geometry are shared by all siblings. The logical map,
/// operands, reduction identity and result belong to each individual node.
fn build_tiled_contraction_launch(
    lowered: &seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
    winning: &WinningRegionExecution,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    plan: &SlicedLaunchPlan,
    contracts: &[(&[SourceOrigin], &ContractMapPayload)],
    device_spec: &DeviceSpec,
) -> Result<(ResolvedLaunchPayload, ScheduledGraph), LaunchRealizationError> {
    let launch_idx = plan.launch_unit_idx;
    let incompatible = || {
        LaunchRealizationError::Infeasible(format!(
            "launch #{launch_idx} has incompatible contraction grids or execution mappings"
        ))
    };
    let Some((_, first)) = contracts.first() else {
        return Err(LaunchRealizationError::Invariant(format!(
            "missing contraction payload for launch #{launch_idx}"
        )));
    };
    let grid = match (first, plan.split_role) {
        (ContractMapPayload::ContractTensorCoreMma { realization, .. }, None) => {
            &realization.symbolic_grid
        }
        (ContractMapPayload::ContractMultiRowWarp { realization, .. }, role) => {
            match (&realization.split, role) {
                (Some(split), Some(role)) if contracts.len() == 1 => match role {
                    SplitReduceRole::Partial => &split.partial_grid,
                    SplitReduceRole::Merge => &realization.symbolic_grid,
                },
                (None, None) => &realization.symbolic_grid,
                _ => return Err(incompatible()),
            }
        }
        _ => return Err(incompatible()),
    };
    let resolved = ResolvedLaunchPayload::from_winning_region(
        winning,
        launch_idx,
        DispatchGrid::Direct(grid.clone()),
    )
    .map_err(LaunchRealizationError::Invariant)?;
    let mut resolved = match first {
        ContractMapPayload::ContractTensorCoreMma { realization, .. } => {
            resolved.with_tile_pipeline(realization.tile_pipeline.clone())
        }
        ContractMapPayload::ContractMultiRowWarp { realization, .. } => {
            realization
                .mrw_mapping
                .validate(resolved.block)
                .map_err(LaunchRealizationError::Invariant)?;
            resolved.with_multi_row_warp_mapping((*realization.mrw_mapping).clone())
        }
        _ => return Err(incompatible()),
    };
    let effective_mapping = |real_mapping: ExecutionMapping| {
        match device_spec.cpu_simd_lanes() {
            Some(simd_lanes) => ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 0,
                simd_lanes,
            },
            None => real_mapping,
        }
    };

    let mut launch_stmts = Vec::new();
    let mut launch_written_tensors: HashSet<TensorId> = HashSet::new();
    for (sid, stmt) in &plan.stmts {
        collect_all_stmt_ids_in_stmt(*sid, stmt, &mut launch_stmts);
        fn collect_written(stmt: &seismic_loop_ir::Stmt, out: &mut HashSet<TensorId>) {
            match stmt {
                seismic_loop_ir::Stmt::Store { tensor, .. }
                | seismic_loop_ir::Stmt::Atomic { tensor, .. } => {
                    out.insert(*tensor);
                }
                seismic_loop_ir::Stmt::Repack { dst, .. } => {
                    out.insert(*dst);
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    for (_, s) in &body.stmts {
                        collect_written(s, out);
                    }
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    for (_, s) in &then_block.stmts {
                        collect_written(s, out);
                    }
                    for (_, s) in &else_block.stmts {
                        collect_written(s, out);
                    }
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    for (_, s) in &cond_block.stmts {
                        collect_written(s, out);
                    }
                    for (_, s) in &body.stmts {
                        collect_written(s, out);
                    }
                }
                _ => {}
            }
        }
        collect_written(stmt, &mut launch_written_tensors);
    }
    let launch_stmts: HashSet<_> = launch_stmts.into_iter().collect();
    for &(owners, payload) in contracts {
        let selected = match payload {
            ContractMapPayload::ContractTensorCoreMma { realization, .. } => {
                &realization.contract_map
            }
            ContractMapPayload::ContractMultiRowWarp { realization, .. } => {
                &realization.contract_map
            }
            _ => return Err(incompatible()),
        };
        if let Ok(bound) = bind_lowered_contraction(
            &lowered.contractions,
            owners,
            stmt_origin_map,
            &launch_stmts,
            [selected.a_tensor, selected.b_tensor],
            plan.split_role,
        ) {
            launch_written_tensors.insert(bound.output);
        }
    }
    let mut assigned_domains = HashSet::new();
    let mut contract_stmt_ids = HashSet::new();
    let mut owned_contract_stmts = HashSet::new();
    let mut contract_direct_stores = HashSet::new();
    let mut contract_direct_store_tensors = HashSet::new();
    let mut nodes = Vec::with_capacity(contracts.len());
    for &(owners, payload) in contracts {
        let selected = match payload {
            ContractMapPayload::ContractTensorCoreMma { realization, .. } => {
                &realization.contract_map
            }
            ContractMapPayload::ContractMultiRowWarp { realization, .. } => {
                &realization.contract_map
            }
            _ => return Err(incompatible()),
        };
        let BoundContraction {
            contract,
            stmts,
            carry,
            output,
        } = bind_lowered_contraction(
            &lowered.contractions,
            owners,
            stmt_origin_map,
            &launch_stmts,
            [selected.a_tensor, selected.b_tensor],
            plan.split_role,
        )?;
        let mut map = selected.clone();
        map.output_body = match plan.split_role {
            Some(SplitReduceRole::Partial) => None,
            _ => contract.output_body.clone(),
        };
        if let Some(body) = &map.output_body {
            if let Some(unbound) = find_unbound_contract_output_body_val(
                &lowered.program,
                carry,
                body,
                &launch_written_tensors,
            ) {
                return Err(LaunchRealizationError::Infeasible(format!(
                    "tiled contraction {owners:?} output body references unbound {unbound:?} outside accumulator, read-only tensors, and external scalar params"
                )));
            }
        }
        if let Some(batch) = &mut map.batched_rank3 {
            batch.cta_guards.clone_from(&contract.guards);
        } else if !contract.guards.is_empty() {
            return Err(LaunchRealizationError::Infeasible(format!(
                "guarded contraction {owners:?} requires a batch coordinate"
            )));
        }
        if seismic_schedule::planning::providers::CoupledContractLaunchKey::from_contract_payload(first)
            != seismic_schedule::planning::providers::CoupledContractLaunchKey::from_contract_payload(payload)
        {
            return Err(incompatible());
        }
        let (kind, mapping) = match (first, payload) {
            (
                ContractMapPayload::ContractTensorCoreMma { .. },
                ContractMapPayload::ContractTensorCoreMma {
                    realization: real, ..
                },
            ) => {
                let tp = &real.tile_pipeline;
                if &real.symbolic_grid != grid {
                    return Err(incompatible());
                }
                let mma = &tp.mma;
                if real.a_recipe.mma() != Some(mma) || real.b_recipe.mma() != Some(mma) {
                    return Err(LaunchRealizationError::Invariant(format!(
                        "MMA operand recipes disagree with tile pipeline {mma:?}"
                    )));
                }
                if !device_spec.capabilities().has_matrix_atom(mma)
                    || mma.required_subgroup_size.is_some_and(|width| {
                        width != resolved.launch_payload.physical_spec.subgroup_width
                    })
                {
                    return Err(LaunchRealizationError::Invariant(format!(
                        "MMA {mma:?} unsupported by device {:?}",
                        device_spec.dialect_floor()
                    )));
                }
                if tp.tile_m < mma.m
                    || tp.tile_n < mma.n
                    || tp.tile_k < mma.k
                    || !tp.tile_k.is_multiple_of(mma.k.max(1))
                {
                    return Err(LaunchRealizationError::Invariant(format!(
                        "tiles ({}x{}x{}) violate MMA shape ({}x{}x{})",
                        tp.tile_m, tp.tile_n, tp.tile_k, mma.m, mma.n, mma.k
                    )));
                }
                let kind = ScheduledNodeKind::Contract {
                    stmts: stmts.to_vec(),
                    recipes: vec![
                        (map.a_tensor, real.a_recipe.clone()),
                        (map.b_tensor, real.b_recipe.clone()),
                    ],
                    contract_map: Some(Box::new(map)),
                    tile_m: tp.tile_m,
                    tile_n: tp.tile_n,
                    tile_k: tp.tile_k,
                    stages: tp.stage_count,
                    use_cp_async: real.use_cp_async,
                    streaming_loads: real.streaming_loads,
                    smem_swizzle: real.smem_swizzle.clone(),
                };
                (kind, effective_mapping(real.mapping))
            }
            (
                ContractMapPayload::ContractMultiRowWarp { .. },
                ContractMapPayload::ContractMultiRowWarp {
                    realization: real, ..
                },
            ) => {
                let mrw = &real.mrw_mapping;
                if let (Some(split), Some(role)) = (&real.split, plan.split_role) {
                    resolved = resolved.with_split_reduce(contract_split_spec(
                        &lowered.program.tensors,
                        contract,
                        role,
                        split.partitions,
                    )?);
                }
                if real.a_recipe.mma().is_some() || real.b_recipe.mma().is_some() {
                    return Err(LaunchRealizationError::Invariant(
                        "multi-row warp contraction requires vector operand recipes".to_string(),
                    ));
                }
                let kind = ScheduledNodeKind::Contract {
                    stmts: stmts.to_vec(),
                    recipes: vec![
                        (map.a_tensor, real.a_recipe.clone()),
                        (map.b_tensor, real.b_recipe.clone()),
                    ],
                    contract_map: Some(Box::new(map)),
                    tile_m: mrw.tile_m,
                    tile_n: mrw.tile_n,
                    tile_k: real.tile_k,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                };
                (
                    kind,
                    effective_mapping(real.mapping),
                )
            }
            _ => return Err(incompatible()),
        };
        for &sid in stmts {
            if !contract_stmt_ids.insert(sid) {
                return Err(LaunchRealizationError::Invariant(format!(
                    "reduction statement {sid:?} is owned twice on launch #{launch_idx}"
                )));
            }
            owned_contract_stmts.insert(sid);
        }
        if plan.split_role != Some(SplitReduceRole::Partial) {
            if let Some(body) = &contract.output_body {
                owned_contract_stmts.extend(body.stmts.iter().copied());
            }
        }
        contract_direct_stores.insert((output, carry));
        contract_direct_store_tensors.insert(output);
        let work_domains = if contracts.len() == 1 {
            plan.domains.clone()
        } else {
            plan.domains
                .iter()
                .copied()
                .filter(|wd| {
                    lowered
                        .origins
                        .domain_origins
                        .get(wd)
                        .is_some_and(|info| info.origin == contract.source_origin)
                        && assigned_domains.insert(*wd)
                })
                .collect()
        };
        nodes.push(ScheduledNode {
            work_domains,
            kind,
            mapping,
            outputs: vec![ResultEdge {
                val: carry,
                residency: ValueResidency::Global(output),
                consumers: Vec::new(),
            }],
        });
    }
    let scope_mem = LaunchScopeMemory::build(&lowered.program.tensors, &plan.stmts);
    let valid_domains: HashSet<_> = plan.domains.iter().copied().collect();
    let mut enclosing_domains = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn verify_tiled_contract_launch_stmts(
        stmts: &[(StmtId, Stmt)],
        launch_idx: usize,
        multi_node: bool,
        owned_contract_stmts: &HashSet<StmtId>,
        contract_direct_stores: &HashSet<(TensorId, ValId)>,
        contract_direct_store_tensors: &HashSet<TensorId>,
        scope_mem: &LaunchScopeMemory,
        valid_domains: &HashSet<WorkDomainId>,
        enclosing_domains: &mut Vec<WorkDomainId>,
    ) -> Result<(), LaunchRealizationError> {
        for (sid, stmt) in stmts {
            if owned_contract_stmts.contains(sid) {
                if multi_node {
                    collect_stmt_work_domains(stmt, valid_domains, enclosing_domains);
                }
                continue;
            }
            if stmt_is_pure_launch_setup_in_scope(stmt, scope_mem) {
                continue;
            }
            if matches!(
                stmt,
                Stmt::Store { tensor, value: PureExpr::Val(v), .. }
                    if contract_direct_stores.contains(&(*tensor, *v))
            ) {
                continue;
            }
            if matches!(
                stmt,
                Stmt::Load { tensor, .. }
                    if contract_direct_store_tensors.contains(tensor)
            ) {
                continue;
            }
            match stmt {
                Stmt::For {
                    domain,
                    carries,
                    body,
                    ..
                } if carries.is_empty()
                    && stmt_contains_any_id(*sid, stmt, owned_contract_stmts) =>
                {
                    if multi_node {
                        if valid_domains.contains(domain) {
                            enclosing_domains.push(*domain);
                        }
                        if valid_domains.contains(&body.domain) {
                            enclosing_domains.push(body.domain);
                        }
                    }
                    verify_tiled_contract_launch_stmts(
                        &body.stmts,
                        launch_idx,
                        multi_node,
                        owned_contract_stmts,
                        contract_direct_stores,
                        contract_direct_store_tensors,
                        scope_mem,
                        valid_domains,
                        enclosing_domains,
                    )?;
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } if stmt_contains_any_id(*sid, stmt, owned_contract_stmts) => {
                    if multi_node {
                        if valid_domains.contains(&then_block.domain) {
                            enclosing_domains.push(then_block.domain);
                        }
                        if valid_domains.contains(&else_block.domain) {
                            enclosing_domains.push(else_block.domain);
                        }
                    }
                    verify_tiled_contract_launch_stmts(
                        &then_block.stmts,
                        launch_idx,
                        multi_node,
                        owned_contract_stmts,
                        contract_direct_stores,
                        contract_direct_store_tensors,
                        scope_mem,
                        valid_domains,
                        enclosing_domains,
                    )?;
                    verify_tiled_contract_launch_stmts(
                        &else_block.stmts,
                        launch_idx,
                        multi_node,
                        owned_contract_stmts,
                        contract_direct_stores,
                        contract_direct_store_tensors,
                        scope_mem,
                        valid_domains,
                        enclosing_domains,
                    )?;
                }
                _ => {
                    return Err(LaunchRealizationError::Infeasible(format!(
                        "contraction launch #{launch_idx} has unpriced residual effect at {sid:?}"
                    )));
                }
            }
        }
        Ok(())
    }
    verify_tiled_contract_launch_stmts(
        &plan.stmts,
        launch_idx,
        nodes.len() > 1,
        &owned_contract_stmts,
        &contract_direct_stores,
        &contract_direct_store_tensors,
        &scope_mem,
        &valid_domains,
        &mut enclosing_domains,
    )?;
    if nodes.len() > 1 {
        let root = lowered.program.body.domain;
        if valid_domains.contains(&root) {
            enclosing_domains.push(root);
        }
        nodes[0].work_domains.extend(
            enclosing_domains
                .into_iter()
                .filter(|wd| assigned_domains.insert(*wd)),
        );
        if let Some(wd) = plan
            .domains
            .iter()
            .find(|wd| !assigned_domains.contains(wd))
        {
            return Err(LaunchRealizationError::Invariant(format!(
                "unclaimed work domain {wd:?} in multi-contraction launch #{launch_idx}"
            )));
        }
    }
    Ok((resolved, ScheduledGraph { nodes }))
}

/// Consume `TypedOpExecutionPayload` exhaustively to construct the real
/// `(ResolvedLaunchPayload, ScheduledGraph)` for one launch — ZERO post-search
/// recipe re-derivation, ZERO tile enlargement, ZERO hardcoded stages/swizzle,
/// ZERO silent fallthrough to parallel-out/scalar when a committed realization
/// cannot be lowered cleanly.
#[allow(clippy::too_many_arguments)]
fn build_scheduled_launch_from_payload(
    lowered: &seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
    winning: &WinningRegionExecution,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    plan: &SlicedLaunchPlan,
    arithmetic: &LaunchArithmetic,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    is_cpu: bool,
) -> Result<(ResolvedLaunchPayload, ScheduledGraph), LaunchRealizationError> {
    let launch_idx = plan.launch_unit_idx;
    let payload = winning.launch_units.get(launch_idx)
        .map_or(&winning.alternative.payload, |unit| &unit.payload);
    let exact_mode = options.precision.is_exact()
        || lowered.program.precision.is_exact()
        || lowered.program.precision.has_any_exact_observable();

    // Collect per-origin `OriginLaunchSubDag`s belonging to this launch unit so
    // coupled multi-contract launches realize EVERY sibling with its own
    // contraction origin, reduction result, output storage, and payload.
    let launch_subs: Vec<&seismic_schedule::planning::partition::OriginLaunchSubDag> = winning
        .origin_sub_dags
        .iter()
        .filter(|sub| sub.launch_indices.contains(&(launch_idx as u32)))
        .collect();
    // LanePerRow on CPU retains the exact K order in each lane. Its
    // packet is a tile of the contraction, not an axis of a generic map.
    let cpu_panel = |p: &TypedOpExecutionPayload| matches!(
        p, TypedOpExecutionPayload::ContractMap(
            ContractMapPayload::ContractMultiRowWarp { realization, .. }
        ) if realization.mrw_mapping.row_layout.is_lane_per_row()
    );
    if !exact_mode || (is_cpu && (cpu_panel(payload)
        || launch_subs.iter().any(|s| cpu_panel(&s.alternative.payload))))
    {
        // Defense-in-depth: if any coupled sub-DAG in this launch selected `Fa2Prefill`,
        // the launch payload itself MUST be `Fa2Prefill` so `FlashAttentionMmaPlan` can
        // never be silently dropped by an inner `Contract`/`Map` primary.
        if !is_cpu
            && launch_subs.iter().any(|sub| {
                matches!(
                    sub.alternative.payload,
                    TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_))
                )
            })
            && !matches!(
                payload,
                TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_))
            )
        {
            return Err(LaunchRealizationError::Invariant(format!(
                "launch #{launch_idx} owns an Fa2Prefill sub-DAG but its primary payload is {:?} — refusing silent fallback to non-FA2",
                payload
            )));
        }
        // Prefer per-origin commitments for siblings. A standalone payload
        // without sub-DAGs must still name one unambiguous lowered contraction.
        let mut contracts: Vec<(&[SourceOrigin], &ContractMapPayload)> = launch_subs
            .iter()
            .filter_map(|sub| match &sub.alternative.payload {
                TypedOpExecutionPayload::ContractMap(payload @ (
                    ContractMapPayload::ContractTensorCoreMma { .. }
                    | ContractMapPayload::ContractMultiRowWarp { .. }
                    | ContractMapPayload::ContractExactSerial { .. }
                )) => Some((std::slice::from_ref(&sub.origin), payload)),
                _ => None,
            })
            .collect();
        let primary = match payload {
            TypedOpExecutionPayload::ContractMap(payload @ (
                ContractMapPayload::ContractTensorCoreMma { .. }
                | ContractMapPayload::ContractMultiRowWarp { .. }
            )) => Some(payload),
            _ => None,
        };
        if let Some(payload) = primary {
            if contracts.is_empty() {
                let owners = winning.launch_units.get(launch_idx)
                    .map(|unit| unit.owned_origins.as_slice())
                    .ok_or_else(|| LaunchRealizationError::Invariant(format!(
                        "tiled contraction on launch #{launch_idx} lacks a scoped owner"
                    )))?;
                contracts.push((owners, payload));
            } else if !contracts.iter().any(|(_, member)| *member == payload) {
                return Err(LaunchRealizationError::Invariant(format!(
                    "primary tiled contraction on launch #{launch_idx} is missing from its origin sub-DAGs"
                )));
            }
        }
        if contracts.iter().any(|(_, payload)| !matches!(payload, ContractMapPayload::ContractExactSerial { .. })) {
            if exact_mode && !contracts.iter().all(|(_, p)| matches!(
                p, ContractMapPayload::ContractMultiRowWarp { realization, .. }
                if realization.preserves_exact_order()
            )) {
                return Err(LaunchRealizationError::Infeasible(
                    "exact CPU contractions require ordered lane-local reductions".into(),
                ));
            }
            return build_tiled_contraction_launch(
                lowered, winning, stmt_origin_map, plan, &contracts, device_spec,
            );
        }
        if contracts.len() <= 1 {
            match payload {
                TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractTensorCoreMma { .. }
                    | ContractMapPayload::ContractMultiRowWarp { .. },
                ) => unreachable!("tiled payloads are realized above"),
                TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(phases)) if !is_cpu => {
                    return build_matrix_chunked_wy_launch(
                        lowered, winning, stmt_origin_map, plan, phases,
                    );
                }
                TypedOpExecutionPayload::ReduceAttention(
                    ReduceAttentionPayload::PartitionedReduce(realization),
                ) => {
                    let real = realization.as_ref();
                    let is_nontrivial_partitioned = real.merge.partitions.simplify()
                        != SymExpr::Const(1)
                        || real.split_reduce.is_some();
                    if arithmetic.ordered_reduce && is_nontrivial_partitioned {
                        return Err(LaunchRealizationError::Infeasible(
                            "partitioning changes the order of an exact reduction".into(),
                        ));
                    }
                    let red_stmts = (!arithmetic.ordered_reduce)
                        .then(|| locate_reduction_loop_stmts(&plan.stmts)).flatten();
                    if is_nontrivial_partitioned {
                        let red_stmts = red_stmts.ok_or_else(|| {
                            LaunchRealizationError::Invariant(
                                "ReduceAttention(PartitionedReduce) realization could not locate reduction loop in sliced launch statements".to_string(),
                            )
                        })?;
                        let grid = DispatchGrid::Direct(real.symbolic_grid.clone());
                        let mut resolved = ResolvedLaunchPayload::from_winning_region(
                            winning, launch_idx, grid,
                        )
                        .map_err(LaunchRealizationError::Invariant)?;
                        if let Some(split_spec) = &real.split_reduce {
                            resolved = resolved.with_split_reduce(split_spec.clone());
                        }
                        let graph = ScheduledGraph {
                            nodes: vec![ScheduledNode {
                                work_domains: plan.domains.clone(),
                                kind: ScheduledNodeKind::PartitionedReduce {
                                    stmts: red_stmts,
                                    merge: real.merge.clone(),
                                },
                                mapping: real.mapping,
                                outputs: Vec::new(),
                            }],
                        };
                        return Ok((resolved, graph));
                    }
                    if let Some(red_stmts) = red_stmts {
                        if !stmts_have_non_reduction_siblings(&plan.stmts, &red_stmts) {
                            let grid = DispatchGrid::Direct(real.symbolic_grid.clone());
                            let resolved = ResolvedLaunchPayload::from_winning_region(
                                winning, launch_idx, grid,
                            )
                            .map_err(LaunchRealizationError::Invariant)?;
                            let graph = ScheduledGraph {
                                nodes: vec![ScheduledNode {
                                    work_domains: plan.domains.clone(),
                                    kind: ScheduledNodeKind::PartitionedReduce {
                                        stmts: red_stmts,
                                        merge: real.merge.clone(),
                                    },
                                    mapping: real.mapping,
                                    outputs: Vec::new(),
                                }],
                            };
                            return Ok((resolved, graph));
                        }
                    }
                    // When a trivial merge=1 reduction is fused with trailing epilogue
                    // statements (e.g. RMSNorm store) inside an enclosing parallel loop,
                    // fall through to structured `ExactOrderedParallelOut` / `ControlOrScalar`
                    // while preserving `real.symbolic_grid`, `block`, `local_layout`, and fences.
                }
                TypedOpExecutionPayload::ReduceAttention(
                    ReduceAttentionPayload::Fa2Prefill(cfg),
                ) if !is_cpu => {
                    let unit_origins: &[SourceOrigin] = winning
                        .launch_units
                        .get(launch_idx)
                        .map(|u| u.owned_origins.as_slice())
                        .unwrap_or(&[]);
                    // Join ONE exact composed origin/domain to lowered FA2 metadata.
                    // Missing or ambiguous metadata is a compiler invariant violation.
                    let matching_metas: Vec<&seismic_loop_ir::compute::to_loop_ir::LoweredFlashAttentionTiledMeta> =
                        lowered
                            .planned_flash_attention
                            .iter()
                            .filter(|meta| {
                                plan.domains.contains(&meta.reduce_domain)
                                    || unit_origins.contains(&meta.source_origin)
                                    || stmt_origin_map.is_some_and(|m| {
                                        m.get(&meta.source_origin.stmt_id)
                                            .is_some_and(|orig| unit_origins.contains(orig))
                                    })
                            })
                            .collect();
                    let meta = match matching_metas.as_slice() {
                        [only] => *only,
                        [] => {
                            return Err(LaunchRealizationError::Invariant(format!(
                                "Fa2Prefill launch #{launch_idx} has no matching LoweredFlashAttentionTiledMeta (planned_flash_attention.len()={}, unit_origins={unit_origins:?})",
                                lowered.planned_flash_attention.len()
                            )));
                        }
                        many => {
                            return Err(LaunchRealizationError::Invariant(format!(
                                "Fa2Prefill launch #{launch_idx} matched {} ambiguous LoweredFlashAttentionTiledMeta entries (unit_origins={unit_origins:?})",
                                many.len()
                            )));
                        }
                    };
                    let committed_layout = cfg.layout;
                    if matches!(cfg.product, seismic_schedule::FlashAttentionProduct::Simt)
                        && !matches!(device_spec.dialect_floor(), seismic_operand::DialectVersionFloor::VulkanSpirv { .. })
                    {
                        return Err(LaunchRealizationError::Infeasible(format!(
                            "SIMT Fa2Prefill launch #{launch_idx} is unavailable on {:?}",
                            device_spec.dialect_floor()
                        )));
                    }
                    let sg = cfg.subgroup_width();
                    let bx = committed_layout.block_threads;
                    let max_bx = device_spec.limits().max_threads_per_cta.max(sg);
                    if bx < sg || bx > max_bx || !bx.is_power_of_two() || bx % sg != 0 {
                        return Err(LaunchRealizationError::Infeasible(format!(
                            "infeasible Fa2Prefill realization on launch #{launch_idx}: committed block_threads={bx} is invalid for subgroup_width={sg} / max_threads_per_cta={max_bx}"
                        )));
                    }
                    let avail_smem = device_spec
                        .limits()
                        .max_smem_bytes_per_cta
                        .saturating_sub(device_spec.limits().reserved_smem_bytes_per_cta);
                    let proven_w = val_equiv
                        .and_then(|ve| ve.eval_sym_u32(&meta.w_extent))
                        .or(options.known_head_dim_w);
                    let fa_plan =
                        seismic_schedule::FlashAttentionMmaPlan::from_committed_layout_with_known_w(
                            cfg.product.clone(),
                            sg,
                            committed_layout,
                            meta.clone(),
                            avail_smem,
                            proven_w,
                        )
                        .map_err(|err| {
                            LaunchRealizationError::Infeasible(format!(
                                "infeasible Fa2Prefill realization on launch #{launch_idx}: committed FlashAttentionMmaPlan validation failed ({err}) — refusing silent fallback to non-FA2"
                            ))
                        })?;
                    let q_blocks = SymExpr::CeilDiv(
                        Box::new(meta.m_extent.clone()),
                        Box::new(SymExpr::Const(i64::from(meta.q_tile))),
                    )
                    .simplify();
                    let grid = DispatchGrid::Direct([
                        q_blocks.clone(),
                        meta.kv_extent.clone(),
                        SymExpr::Const(1),
                    ]);
                    // Always bind `q_blk_axis` -> CTA X and `kv_axis` -> CTA Y
                    // explicitly (even when `KV == 1`, e.g. MQA or qualification),
                    // so `FlashAttentionMma` never loses its CTA binding when a
                    // grid dimension simplifies to `Const(1)`.
                    let coord_map = seismic_schedule::ScheduledCoordinateMap {
                        root_mode: seismic_schedule::RootExecutionMode::ParallelGrid,
                        subgroup_size: sg,
                        bindings: vec![
                            (
                                meta.q_blk_axis,
                                seismic_schedule::AxisBinding::CtaDirect {
                                    dim: seismic_schedule::GpuAxisDim::X,
                                    extent: q_blocks,
                                },
                            ),
                            (
                                meta.kv_axis,
                                seismic_schedule::AxisBinding::CtaDirect {
                                    dim: seismic_schedule::GpuAxisDim::Y,
                                    extent: meta.kv_extent.clone(),
                                },
                            ),
                        ],
                        grid_stride_domains: Vec::new(),
                    };
                    let mut resolved = ResolvedLaunchPayload::from_winning_region(
                        winning, launch_idx, grid,
                    )
                    .map_err(LaunchRealizationError::Invariant)?
                    .with_coordinate_map(coord_map)
                    .with_flash_attention_mma(fa_plan)
                    .map_err(LaunchRealizationError::Invariant)?;
                    if let Some(w_val) = proven_w {
                        resolved =
                            resolved.with_known_head_dim_w((meta.w_extent.simplify(), w_val));
                    }
                    let par_axes = vec![meta.q_blk_axis.0, meta.kv_axis.0];
                    let stmt_ids: Vec<StmtId> =
                        plan.stmts.iter().map(|(sid, _)| *sid).collect();
                    let graph = ScheduledGraph {
                        nodes: vec![ScheduledNode {
                            work_domains: plan.domains.clone(),
                            kind: ScheduledNodeKind::ExactOrderedParallelOut {
                                stmts: stmt_ids,
                                parallel_output_axes: par_axes,
                            },
                            mapping: ExecutionMapping::GpuSimt {
                                cta_axes: [0, 1, 2],
                                warp_axis: 0,
                                lane_axis: 0,
                            },
                            outputs: Vec::new(),
                        }],
                    };
                    return Ok((resolved, graph));
                }
                TypedOpExecutionPayload::ReduceAttention(
                    ReduceAttentionPayload::DecodeSplitKv(cfg),
                ) if !is_cpu => {
                    let unit_opt = winning.launch_units.get(launch_idx);
                    let unit_origins: &[SourceOrigin] = unit_opt
                        .map(|u| u.owned_origins.as_slice())
                        .unwrap_or(&[]);
                    let matching_meta = lowered.planned_online_softmax.iter().find(|meta| {
                        plan.domains.contains(&meta.reduce_domain)
                            || unit_origins.contains(&meta.source_origin)
                            || stmt_origin_map.is_some_and(|m| {
                                m.get(&meta.source_origin.stmt_id)
                                    .is_some_and(|orig| unit_origins.contains(orig))
                            })
                    });
                    use seismic_schedule::planning::providers::reduce_attention::DecodeExecution;
                    use seismic_schedule::{OnlineSoftmaxSplitImpl, OnlineSoftmaxSplitRole};
                    if cfg.uses_split_merge_launch() {
                        let Some(meta) = matching_meta else {
                            return Err(LaunchRealizationError::Infeasible(format!(
                                "infeasible DecodeSplitKv realization on launch #{launch_idx}: uses_split_merge_launch=true (split_count={}) but no LoweredOnlineSoftmaxMeta was emitted — refusing silent fallback to generic CTA-coop",
                                cfg.split_count
                            )));
                        };
                        let split_count = cfg.split_count;
                        if split_count <= 1 {
                            return Err(LaunchRealizationError::Infeasible(format!(
                                "infeasible DecodeSplitKv realization on launch #{launch_idx}: uses_split_merge_launch=true requires split_count > 1, got {split_count}"
                            )));
                        }
                        if meta.split_count <= 1 {
                            return Err(LaunchRealizationError::Infeasible(format!(
                                "infeasible DecodeSplitKv realization on launch #{launch_idx}: uses_split_merge_launch=true requires split-KV lowered meta (meta.split_count > 1), got {}",
                                meta.split_count
                            )));
                        }
                        let local_phase = launch_subs.iter()
                            .filter(|sub| matches!(
                                &sub.alternative.payload,
                                TypedOpExecutionPayload::ReduceAttention(
                                    ReduceAttentionPayload::DecodeSplitKv(selected)
                                ) if selected == cfg
                            ))
                            .flat_map(|sub| &sub.phase_provenance)
                            .find(|phase| phase.physical_launch_index == launch_idx as u32);
                        let role = match local_phase.map(|phase| phase.local_launch_index) {
                            Some(0) => OnlineSoftmaxSplitRole::Partial,
                            Some(1) => OnlineSoftmaxSplitRole::Merge,
                            other => return Err(LaunchRealizationError::Invariant(format!(
                                "DecodeSplitKv launch #{launch_idx} has invalid phase provenance {other:?}"
                            ))),
                        };
                        let exp_base = match meta.homomorphism {
                            SoftmaxHomomorphism::Exp => {
                                seismic_schedule::OnlineSoftmaxExpBase::Exp
                            }
                            SoftmaxHomomorphism::Exp2 => {
                                seismic_schedule::OnlineSoftmaxExpBase::Exp2
                            }
                        };
                        let implementation = match cfg.execution {
                            DecodeExecution::Direct => unreachable!("single-launch decode"),
                            DecodeExecution::CooperativeSplit => OnlineSoftmaxSplitImpl::Cooperative,
                            DecodeExecution::RegisterSplit(plan) => {
                                let loops = meta.register_loops.clone().ok_or_else(|| {
                                    LaunchRealizationError::Infeasible(format!(
                                        "register DecodeSplitKv launch #{launch_idx} requires staged Q/K/V, a scalar dot and a per-head epilogue"
                                    ))
                                })?;
                                OnlineSoftmaxSplitImpl::Register { plan, loops }
                            }
                        };
                        let sg_width = cfg.sg_width;
                        let grid = match role {
                            seismic_schedule::OnlineSoftmaxSplitRole::Partial => {
                                DispatchGrid::Direct(
                                    cfg.partial_grid_expr(&meta.outer1_extent, &meta.outer0_extent),
                                )
                            }
                            seismic_schedule::OnlineSoftmaxSplitRole::Merge => {
                                DispatchGrid::Direct(cfg.merge_grid_expr(
                                    &meta.outer1_extent,
                                    &meta.outer0_extent,
                                    &meta.g_extent,
                                ))
                            }
                        };
                        let split_spec = seismic_schedule::OnlineSoftmaxSplitSpec {
                            role,
                            exp_base,
                            split_count: SymExpr::Const(i64::from(split_count)),
                            outer0_extent: meta.outer0_extent.clone(),
                            outer1_extent: meta.outer1_extent.clone(),
                            split_token_axis: meta.split_token_axis,
                            m_tensor: meta.m_tensor,
                            l_tensor: meta.l_tensor,
                            acc_tensor: meta.acc_tensor,
                            g_extent: meta.g_extent.clone(),
                            w_extent: meta.w_extent.clone(),
                            neg_inf_nan_finalizer_stmts: Vec::new(),
                            split0_only_stmts: Vec::new(),
                            implementation,
                        };
                        let coord_map = seismic_schedule::ScheduledCoordinateMap {
                            root_mode: seismic_schedule::RootExecutionMode::ParallelGrid,
                            subgroup_size: sg_width,
                            bindings: vec![
                                (
                                    meta.outer0_axis,
                                    seismic_schedule::AxisBinding::CtaDirect {
                                        dim: seismic_schedule::GpuAxisDim::Y,
                                        extent: meta.outer0_extent.clone(),
                                    },
                                ),
                                (
                                    meta.outer1_axis,
                                    seismic_schedule::AxisBinding::CtaDirect {
                                        dim: seismic_schedule::GpuAxisDim::X,
                                        extent: meta.outer1_extent.clone(),
                                    },
                                ),
                            ],
                            grid_stride_domains: Vec::new(),
                        };
                        let mut resolved = ResolvedLaunchPayload::from_winning_region(
                            winning, launch_idx, grid,
                        )
                        .map_err(LaunchRealizationError::Invariant)?
                        .with_coordinate_map(coord_map)
                        .with_online_softmax_split(split_spec);
                        if let Some(w_val) = cfg.w_cap {
                            resolved =
                                resolved.with_known_head_dim_w((meta.w_extent.simplify(), w_val));
                        }
                        let phase_stmts = match role {
                            seismic_schedule::OnlineSoftmaxSplitRole::Partial => {
                                meta.partial_stmts.clone()
                            }
                            seismic_schedule::OnlineSoftmaxSplitRole::Merge => {
                                meta.epilogue_stmts.clone()
                            }
                        };
                        let graph = ScheduledGraph {
                            nodes: vec![ScheduledNode {
                                work_domains: plan.domains.clone(),
                                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                                    stmts: phase_stmts,
                                    parallel_output_axes: vec![
                                        meta.outer0_axis.0,
                                        meta.outer1_axis.0,
                                    ],
                                },
                                mapping: ExecutionMapping::GpuSimt {
                                    cta_axes: [0, 1, 2],
                                    warp_axis: 0,
                                    lane_axis: 0,
                                },
                                outputs: Vec::new(),
                            }],
                        };
                        return Ok((resolved, graph));
                    }
                }
                TypedOpExecutionPayload::ReduceAttention(
                    ReduceAttentionPayload::ProgressiveReadout { .. }
                    | ReduceAttentionPayload::PreparedKNorm { .. }
                    | ReduceAttentionPayload::Fa2Prefill(_)
                    | ReduceAttentionPayload::DecodeSplitKv(_),
                )
                | TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::ContractExactSerial { .. }
                    | ContractMapPayload::Map { .. }
                    | ContractMapPayload::IndexedAccess { .. },
                )
                | TypedOpExecutionPayload::ScanWy(
                    ScanWyPayload::TokenByToken { .. } | ScanWyPayload::MatrixChunkedWy(_),
                )
                | TypedOpExecutionPayload::OrderedProtocol(_)
                | TypedOpExecutionPayload::RegionComposite(_) => {}
            }
        }
    }

    // 2. General parallel-out or unit-grid structured control/scalar realization.
    //    NEVER emit a non-unit GPU grid on a `ControlOrScalar` node without CTA
    //    axis bindings; always bind every active CTA dimension on `ExactOrderedParallelOut`.
    build_parallel_or_control_launch(
        lowered,
        winning,
        launch_idx,
        val_equiv,
        plan.stmts.clone(),
        plan.domains.clone(),
        device_spec,
    )
}

/// A submission observes only the protocol sites its own executable body
/// accesses. Nested control and by-ID scheduled bodies participate equally.
fn ring_sites<'a>(lowered: &'a LoweredBody, graph: &ScheduledGraph) -> Vec<(StmtId, &'a RingBoundary)> {
    if lowered.ring_boundaries.is_empty() {
        return Vec::new();
    }
    struct Sites<'a> {
        lowered: &'a LoweredBody,
        sites: Vec<(StmtId, &'a RingBoundary)>,
        root: Option<StmtId>,
    }
    impl seismic_loop_ir::IrVisitor for Sites<'_> {
        fn visit_stmt(&mut self, id: StmtId, stmt: &Stmt) {
            let parent = self.root;
            if parent == Some(id) {
                self.root = None;
            }
            if self.root.is_none() {
                if let Some(site) = self.lowered.ring_boundaries.get(&id) {
                    self.sites.push((id, site));
                }
            }
            seismic_loop_ir::analysis::walk_stmt(self, id, stmt);
            self.root = parent;
        }
    }
    let mut visitor = Sites { lowered, sites: Vec::new(), root: None };
    for node in &graph.nodes {
        if let ScheduledNodeKind::ControlOrScalar { block } = &node.kind {
            seismic_loop_ir::analysis::walk_block(&mut visitor, block);
        }
        for &id in node.statement_ids() {
            visitor.root = Some(id);
            seismic_loop_ir::analysis::walk_block(&mut visitor, &lowered.program.body);
            visitor.root = None;
        }
    }
    visitor.sites
}

fn verify_ring_boundaries(
    lowered: &LoweredBody,
    launches: &[Arc<VerifiedLaunch>],
) -> Result<(), LaunchRealizationError> {
    if lowered.ring_boundaries.is_empty() {
        return Ok(());
    }
    let mut covered = HashSet::new();
    for (_, graph) in launches.iter().map(Arc::as_ref) {
        let sites = ring_sites(lowered, graph);
        for &(id, site) in &sites {
            if !covered.insert(id) {
                return Err(LaunchRealizationError::Infeasible(format!(
                    "ring action {id:?} has multiple physical owners"
                )));
            }
            if site.kind == RingActionKind::Signal && sites.iter().any(|(_, next)| {
                // Independent records can share a header. Resolve any
                // additional dynamic aliases when binding its allocation.
                next.tensor == site.tensor && next.record == site.record
                    && matches!(next.kind, RingActionKind::Wait | RingActionKind::Retire)
            }) {
                return Err(LaunchRealizationError::Infeasible(format!(
                    "ring signal {id:?} must retire before its host wait"
                )));
            }
        }
    }
    if covered.len() != lowered.ring_boundaries.len() {
        return Err(LaunchRealizationError::Infeasible(format!(
            "unowned ring actions {:?}", lowered.ring_boundaries.keys()
                .filter(|id| !covered.contains(*id)).collect::<Vec<_>>()
        )));
    }
    Ok(())
}

/// Fail-closed structural invariant: when any launch owns a `FlashAttentionMma`
/// plan (`outer_par_for_sid`), `lower_flash_attention_mma_kernel` executes the
/// ENTIRE `outer_par_for_sid` (prologue, Two-MMA KV loop, and epilogue). No other
/// launch may reference that same `outer_par_for_sid` by ID in any by-ID
/// `ScheduledNodeKind` (`ExactOrderedParallelOut`, `PartitionedReduce`, `Contract`,
/// `ChunkedWy`, or a second `FlashAttentionMma`), or codegen would re-execute the
/// entire attention loop in scalar mode.
fn verify_disjoint_referenced_stmts_across_launches(
    launches: &[impl std::borrow::Borrow<VerifiedLaunch>],
) -> Result<(), LaunchRealizationError> {
    let mut fa_owned_outer: HashMap<StmtId, usize> = HashMap::new();
    for (li, launch) in launches.iter().enumerate() {
        let (resolved, _) = launch.borrow();
        if let Some(ref fa) = resolved.flash_attention_mma {
            let sid = fa.meta.outer_par_for_sid;
            if let Some(&prev_li) = fa_owned_outer.get(&sid) {
                return Err(LaunchRealizationError::Infeasible(format!(
                    "infeasible decomposition: launch #{li} and launch #{prev_li} both own FlashAttentionMma outer loop {sid:?}"
                )));
            }
            fa_owned_outer.insert(sid, li);
        }
    }
    if fa_owned_outer.is_empty() {
        return Ok(());
    }
    for (li, launch) in launches.iter().enumerate() {
        let (_, graph) = launch.borrow();
        for node in &graph.nodes {
            for &sid in node.statement_ids() {
                if let Some(&fa_li) = fa_owned_outer.get(&sid) {
                    if fa_li != li {
                        return Err(LaunchRealizationError::Infeasible(format!(
                            "infeasible decomposition: launch #{li} references FlashAttentionMma outer loop {sid:?} already owned by launch #{fa_li} (would re-execute entire attention loop in scalar mode)"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Pre-selection admission gate: verify that a candidate [`RegionAlternative`]
/// lowers, slices 1:1 into explicit priced launches, and realizes every launch
/// into a single legal `ScheduledGraph` without requiring unpriced post-selection
/// launch splitting.
///
/// This returns the realized graphs that compilation will consume. Illegal
/// multi-group or unpriced-split alternatives are rejected before selection.
#[cfg(test)]
pub(crate) fn verify_region_alternative_realization_legality(
    computation: &seismic_loop_ir::compute::Computation,
    ra: &seismic_schedule::planning::partition::RegionAlternative,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    lowering_cache: Option<&mut LoweringPlanCache>,
) -> Result<VerifiedRegionRealization, LaunchRealizationError> {
    verify_region_alternative_realization_legality_with_val_equiv(
        computation,
        ra,
        stmt_origin_map,
        None,
        device_spec,
        options,
        lowering_cache,
    )
}

#[cfg(test)]
fn verify_region_alternative_realization_legality_with_val_equiv(
    computation: &seismic_loop_ir::compute::Computation,
    ra: &seismic_schedule::planning::partition::RegionAlternative,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    lowering_cache: Option<&mut LoweringPlanCache>,
) -> Result<VerifiedRegionRealization, LaunchRealizationError> {
    let candidate = ra.clone().into_execution(0, Vec::new());
    realize_launches(computation, &candidate, stmt_origin_map, val_equiv, device_spec, options, lowering_cache)
}

fn effective_options(
    program: &seismic_loop_ir::compute::Computation,
    options: &ScheduleProgramOptions,
) -> ScheduleProgramOptions {
    let precision = if program.exact_floors.whole_entry {
        PrecisionContract::Exact
    } else {
        program.precision.clone()
    };
    options.clone().with_precision(precision)
}

/// Math flags are shared by a launch. Project demands after slicing so that
/// duplicated setup, structured branches and fissioned stages all retain the
/// requirements of their actual producers. Algorithm choices remain per op.
#[derive(Default)]
struct LaunchArithmetic {
    exact_math: bool,
    ordered_reduce: bool,
}

fn launch_arithmetic(
    computation: &seismic_loop_ir::compute::Computation,
    origins: &LoweredOriginTable,
    lowering: &LoweringPlan,
    stmts: &[(StmtId, Stmt)],
) -> Result<LaunchArithmetic, LaunchRealizationError> {
    if computation.exact_floors.whole_entry || computation.precision.is_exact() {
        return Ok(LaunchArithmetic { exact_math: true, ordered_reduce: true });
    }
    let mut arithmetic = LaunchArithmetic::default();
    if computation.provenance.exact_arithmetic.is_empty() {
        return Ok(arithmetic);
    }
    let mut ids = Vec::new();
    for (sid, stmt) in stmts {
        collect_all_stmt_ids_in_stmt(*sid, stmt, &mut ids);
    }
    for sid in ids {
        let origin = origins.stmt_origin(sid)
            .filter(|info| Some(info.origin.entry_instance) == origins.entry_instance)
            .ok_or_else(|| LaunchRealizationError::Invariant(format!(
                "missing producer identity for mixed-precision statement {sid:?}"
            )))?.origin;
        if computation.requires_exact_arithmetic(origin.stmt_id) {
            arithmetic.exact_math = true;
            arithmetic.ordered_reduce |= matches!(
                lowering.decisions.get(&origin),
                Some(StatementLoweringDecision::Reduce(
                    ReduceLoweringDecision::SerialReduce { preserve_order: true },
                ) | StatementLoweringDecision::Contract(
                    ContractLoweringDecision { exact_required: true, .. },
                ))
            );
        }
    }
    Ok(arithmetic)
}

/// Consume a proposal without cloning its entire physical description.
/// The recipe belongs to this cache's immutable span-local choice pool.
#[cfg(test)]
pub(crate) fn verify_region_for_search(
    computation: &seismic_loop_ir::compute::Computation,
    ra: RegionAlternative,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    cache: &mut LoweringPlanCache,
    recipe: &RegionRecipe,
) -> Result<(RegionAlternative, SharedRegionRealization), LaunchRealizationError> {
    verify_region_for_search_inner(
        computation,
        ra,
        stmt_origin_map,
        val_equiv,
        device_spec,
        options,
        cache,
        Some(recipe),
    )
}

pub(crate) fn verify_region_alternative_for_search(
    computation: &seismic_loop_ir::compute::Computation,
    ra: RegionAlternative,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    cache: &mut LoweringPlanCache,
) -> Result<(RegionAlternative, SharedRegionRealization), LaunchRealizationError> {
    verify_region_for_search_inner(
        computation,
        ra,
        stmt_origin_map,
        val_equiv,
        device_spec,
        options,
        cache,
        None,
        None,
    )
}

/// Like [`verify_region_alternative_for_search`], also reporting the single
/// failing launch index (`Some(li)`) when a launch fails lowering independently
/// (no cross-launch checked alias scopes).
pub(crate) fn verify_region_alternative_for_search_with_launch_hint(
    computation: &seismic_loop_ir::compute::Computation,
    ra: RegionAlternative,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    cache: &mut LoweringPlanCache,
) -> Result<(RegionAlternative, SharedRegionRealization), (LaunchRealizationError, Option<usize>)> {
    let mut failed_launch = None;
    verify_region_for_search_inner(
        computation,
        ra,
        stmt_origin_map,
        val_equiv,
        device_spec,
        options,
        cache,
        None,
        Some(&mut failed_launch),
    )
    .map_err(|err| (err, failed_launch))
}

fn verify_region_for_search_inner(
    computation: &seismic_loop_ir::compute::Computation,
    ra: RegionAlternative,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    cache: &mut LoweringPlanCache,
    recipe: Option<&RegionRecipe>,
    failed_launch: Option<&mut Option<usize>>,
) -> Result<(RegionAlternative, SharedRegionRealization), LaunchRealizationError> {
    let bytes = ra.internal_global_bytes;
    let candidate = ra.into_execution(0, Vec::new());
    let verified = realize_shared_launches(
        computation, &candidate, stmt_origin_map, val_equiv, device_spec, options,
        cache, true, recipe, failed_launch,
    )?;
    let mut ra = candidate.into_alternative(bytes);
    verified.project_into(&mut ra);
    Ok((ra, verified))
}

pub(super) fn realize_launches(
    computation: &seismic_loop_ir::compute::Computation,
    candidate: &WinningRegionExecution,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    lowering_cache: Option<&mut LoweringPlanCache>,
) -> Result<VerifiedRegionRealization, LaunchRealizationError> {
    let mut local = LoweringPlanCache::default();
    let shared = realize_shared_launches(
        computation, candidate, stmt_origin_map, val_equiv, device_spec, options,
        lowering_cache.unwrap_or(&mut local), false, None, None,
    )?;
    Ok(VerifiedRegionRealization {
        lowered: shared.lowered,
        launches: shared.launches.into_iter().map(Arc::unwrap_or_clone).collect(),
    })
}

fn realize_shared_launches(
    computation: &seismic_loop_ir::compute::Computation,
    candidate: &WinningRegionExecution,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    val_equiv: Option<&seismic_schedule::planning::ValEquiv>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    cache: &mut LoweringPlanCache,
    from_search: bool,
    recipe: Option<&RegionRecipe>,
    mut failed_launch: Option<&mut Option<usize>>,
) -> Result<SharedRegionRealization, LaunchRealizationError> {
    let effective_options = effective_options(computation, options);
    let exact_mode = effective_options.precision.is_exact();
    let entry_instance = EntryInstanceId(computation.source_hash);
    let lowering_plan = build_lowering_plan_from_winning(
        computation,
        candidate,
        entry_instance,
        cache.inputs.get_or_init(|| LoweringInputs::new(
            computation, stmt_origin_map, ring_transport(device_spec),
        )),
        stmt_origin_map.is_some(),
        exact_mode,
    );
    if lowering_plan.decisions.values().any(|decision| matches!(
        decision,
        StatementLoweringDecision::Contract(ContractLoweringDecision {
            exact_required: true, split_k,
        }) if *split_k > 1
    )) {
        return Err(LaunchRealizationError::Infeasible(
            "split K changes the required exact reduction order".into(),
        ));
    }
    let entry = cache.get_or_lower(computation, entry_instance, &lowering_plan)?;
    let scratch_pending = entry.scratch_pending;
    let is_cpu = matches!(device_spec.dialect_floor(), DialectVersionFloor::CpuIsa { .. });
    let (base_lowered, family) = entry.slices(candidate, stmt_origin_map)?;
    let lowered = Arc::clone(family.lowered_or(base_lowered));
    let launch_count = family.plans.len();
    // Checked scopes also inspect the full inter-launch dependency graph.
    // Revalidate them before even a completely cached sequence of launches.
    let checks = checked::Effects::for_slices(&lowered, &family.plans, candidate)?;
    if matches!(device_spec.dialect_floor(), DialectVersionFloor::MetalMsl { .. }) {
        // Apple Silicon Metal direct launch ABI allows at most 31 `[[buffer(...)]]`
        // slots (including scratch workspace, check status, and the `seismic_words`
        // scalar table) and 4 KiB of `setBytes` words. Reject over-ceiling fused
        // regions during search verification so the scheduler cleanly splits them
        // instead of failing at codegen.
        let mut seen_storages = HashSet::new();
        let mut has_scratch = false;
        let mut buffer_slots = 0usize;
        let mut word_count = 0usize;
        for decl in &lowered.program.tensors {
            if decl.role == TensorRole::Scratch {
                has_scratch = true;
            } else if seen_storages.insert(decl.view.storage) {
                buffer_slots += 1;
            }
            word_count += decl.view.extents.len();
            if decl.view.slab.is_some() {
                word_count += 1;
            }
        }
        for param in &lowered.program.params {
            if let RegionParam::Scalar(_, dtype) = *param {
                word_count += if matches!(dtype, DType::U64) { 2 } else { 1 };
            }
        }
        if has_scratch {
            buffer_slots += 1;
        }
        if checks.is_some() {
            buffer_slots += 1;
        }
        let total_buffer_slots = buffer_slots + usize::from(word_count > 0);
        if total_buffer_slots > seismic_codegen::msl::METAL_MAX_BUFFER_SLOTS {
            return Err(LaunchRealizationError::Infeasible(format!(
                "Metal region requires at least {total_buffer_slots} [[buffer(...)]] slots, exceeding Apple Silicon {}-slot ABI ceiling",
                seismic_codegen::msl::METAL_MAX_BUFFER_SLOTS,
            )));
        }
        let word_bytes = word_count.saturating_mul(8);
        if word_bytes > seismic_codegen::msl::METAL_MAX_WORD_BYTES {
            return Err(LaunchRealizationError::Infeasible(format!(
                "Metal region requires {word_bytes}B of seismic_words, exceeding Metal's {}B setBytes limit",
                seismic_codegen::msl::METAL_MAX_WORD_BYTES,
            )));
        }
    }
    let mut choices = recipe.map(RegionRecipe::launch_choices);
    let mut launches = Vec::with_capacity(launch_count);
    let mut barrier_error = None;
    for (li, plan) in family.plans.iter().enumerate() {
        let resolve = || -> Result<LaunchEvidence, LaunchRealizationError> {
            let arithmetic = plan.arithmetic.get_or_init(||
                launch_arithmetic(computation, &lowered.origins, &lowering_plan, &plan.stmts)
            ).as_ref().map_err(Clone::clone)?;
            let (mut resolved, graph) = build_scheduled_launch_from_payload(
                &lowered,
                candidate,
                stmt_origin_map,
                val_equiv,
                plan,
                arithmetic,
                device_spec,
                &effective_options,
                is_cpu,
            )?;
            if matches!(device_spec.dialect_floor(), seismic_operand::DialectVersionFloor::CudaPtx { .. }) {
                resolved.budget.min_ctas_per_sm = effective_options.min_ctas_per_sm.max(1);
            }
            if let Some(scopes) = &checks {
                scopes[li].admit(&mut resolved, &graph, arithmetic.ordered_reduce)?;
            }
            if arithmetic.exact_math {
                resolved.require_exact_math();
            }
            resolved.resolve_geometry(&graph, device_spec, val_equiv)
                .map_err(|e| LaunchRealizationError::Infeasible(format!(
                    "launch #{} geometry: {e}", li
                )))?;
            if arithmetic.ordered_reduce {
                let map = resolved.coordinate_map_override.as_mut()
                    .expect("geometry resolution assigns the launch participant map");
                map.root_mode = map.root_mode.with_reduction_order(
                    seismic_schedule::ReductionOrder::ExactSerial,
                );
            }
            resolved.resolve_matrix_service(device_spec);
            // This resolver builds kernels without any attached dispatch
            // wait. Lowering uses the program's default tensor ABI.
            use seismic_schedule::planner::EventDemand;
            let demand = &mut resolved.launch_payload.physical_spec.instruction_demand;
            if !arithmetic.ordered_reduce && resolved.coordinate_map_override.as_ref().is_some_and(|map|
                map.bindings.iter().any(|(_, binding)| matches!(binding, seismic_schedule::AxisBinding::WarpTiled { .. }))
            ) {
                demand.gpu_fma = demand.gpu_fma.warp_tiled();
                resolved.alternative.physical_spec.instruction_demand.gpu_fma = demand.gpu_fma;
            }
            if let EventDemand::IfDeviceLocal(count) = demand.subgroup_barriers {
                if seismic_codegen::lower::default_program_is_device_local(&lowered.program) {
                    demand.subgroup_barriers = EventDemand::Exact(count);
                    resolved.alternative.physical_spec.instruction_demand.subgroup_barriers =
                        demand.subgroup_barriers;
                }
            }
            let mut barrier_error = None;
            if from_search {
                resolved.alternative.eligibility = CandidateEligibility::generic();
            }
            if let Some(facts) = val_equiv {
                match resolved.realized_cta_barriers(
                    &graph,
                    &lowered.program,
                    &computation.dim_facts.present_indices,
                    scratch_pending,
                    is_cpu,
                    facts,
                ) {
                    Ok(count) => {
                        resolved.launch_payload.physical_spec.dynamic_barriers_per_cta = count;
                        resolved.alternative.physical_spec.dynamic_barriers_per_cta = count;
                    }
                    Err(detail) => barrier_error = Some(detail),
                }
            } else if from_search {
                unreachable!("search verification has composed valuation facts");
            }
            Ok(LaunchEvidence { launch: Arc::new((resolved, graph)), barrier_error })
        };
        if let Some(choices) = &mut choices {
            let (group, local) = choices.next().ok_or_else(|| LaunchRealizationError::Invariant(
                "region recipe has fewer launches than its sliced program".into(),
            ))?;
            let key = LaunchChoice { physical: li, group, local };
            let evidence = match family.resolved.entry(key).or_insert_with(resolve) {
                Ok(ev) => ev,
                Err(err) => {
                    if checks.is_none() && matches!(err, LaunchRealizationError::Infeasible(_)) {
                        if let Some(slot) = failed_launch.as_deref_mut() {
                            *slot = Some(li);
                        }
                    }
                    return Err(err.clone());
                }
            };
            if barrier_error.is_none() {
                barrier_error.clone_from(&evidence.barrier_error);
            }
            launches.push(Arc::clone(&evidence.launch));
        } else {
            // Unpooled inspection has no stable variant identity.
            let evidence = match resolve() {
                Ok(ev) => ev,
                Err(err) => {
                    if checks.is_none() && matches!(err, LaunchRealizationError::Infeasible(_)) {
                        if let Some(slot) = failed_launch.as_deref_mut() {
                            *slot = Some(li);
                        }
                    }
                    return Err(err);
                }
            };
            if from_search && barrier_error.is_none() {
                barrier_error = evidence.barrier_error;
            }
            launches.push(evidence.launch);
        }
    }
    if choices.is_some_and(|mut iter| iter.next().is_some()) {
        return Err(LaunchRealizationError::Invariant(
            "region recipe has more launches than its sliced program".into(),
        ));
    }

    verify_disjoint_referenced_stmts_across_launches(&launches)?;
    verify_ring_boundaries(&lowered, &launches)?;

    for edge in &candidate.launch_edges {
        if edge.from >= launch_count || edge.to >= launch_count || edge.from == edge.to {
            return Err(LaunchRealizationError::Invariant(format!(
                "invalid candidate launch edge ({} -> {}) for {} resolved launch(es)",
                edge.from, edge.to, launch_count
            )));
        }
    }

    if let Some(detail) = barrier_error {
        return Err(LaunchRealizationError::Invariant(detail));
    }
    Ok(SharedRegionRealization {
        eligibility: candidate.alternative.eligibility.clone(),
        lowered,
        launches,
    })
}

/// Exercise admission of a test-selected region, including invalid candidates.
/// Production compilation consumes the realization retained by search.
#[cfg(test)]
fn build_resolved_artifact_from_computation(
    computation: &seismic_loop_ir::compute::Computation,
    winning: &WinningRegionExecution,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> Result<
    (
        CompiledArtifact,
        seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
        ProtocolGraph,
    ),
    ScheduleError,
> {
    // Callers supplying their own selection have no prior admission.
    let verified = realize_launches(
        computation, winning, stmt_origin_map, None, device_spec, options, None,
    )?;
    verified.build_artifact(computation, winning, device_spec)
}

pub(super) fn checked_protocol(
    computation: &seismic_loop_ir::compute::Computation,
) -> Result<ProtocolGraph, ScheduleError> {
    seismic_loop_ir::compute::verify::verify_computation(computation).map_err(|e| {
        ScheduleError::PlanBuild {
            detail: format!("Computation verification failed: {e:?}"),
        }
    })?;

    let protocol_graph =
        build_protocol_graph(computation).map_err(|e| {
            ScheduleError::PlanBuild {
                detail: format!("ProtocolGraph construction failed: {e:?}"),
            }
        })?;
    Ok(protocol_graph)
}

impl VerifiedRegionRealization {
    /// Consume the exact scheduled graphs admitted for the winning alternative.
    pub(crate) fn build_artifact(
        self,
        computation: &seismic_loop_ir::compute::Computation,
        winning: &WinningRegionExecution,
        device_spec: &DeviceSpec,
    ) -> Result<
        (
            CompiledArtifact,
            seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
            ProtocolGraph,
        ),
        ScheduleError,
    > {
        let (artifact, lowered, protocol_graph, _) =
            self.build_artifact_with_context(computation, winning, device_spec, &Default::default())?;
        Ok((artifact, lowered, protocol_graph))
    }

    fn build_artifact_with_context(
        self,
        computation: &seismic_loop_ir::compute::Computation,
        winning: &WinningRegionExecution,
        device_spec: &DeviceSpec,
        ctx: &std::cell::OnceCell<LoweringContext>,
    ) -> Result<
        (
            CompiledArtifact,
            seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
            ProtocolGraph,
            Vec<(ValId, u32)>,
        ),
        ScheduleError,
    > {
        let protocol_graph = checked_protocol(computation)?;
        let Self { lowered: lowered_arc, launches: mut built_launches } = self;
        let mut lowered = Arc::try_unwrap(lowered_arc).unwrap_or_else(|arc| (*arc).clone());

        // Parameterize `DecodeSplitKv` `split_count > 1` into a single runtime `u32`
        // scalar parameter per `(Partial, Merge)` pair so all `split_count >= 2` of
        // the same base tile emit bit-for-bit identical native code (`Code Identity`),
        // share driver residency reports (`Resource Identity`), and switch `split_count`
        // across KV growth with zero recompilation while dispatching their own grid and
        // scratch workspace size (`Decision Identity`).
        let mut synthetic_u32_params: Vec<(ValId, u32)> = Vec::new();
        let has_const_split_kv = built_launches.iter().any(|(resolved, _)| {
            resolved
                .online_softmax_split
                .as_ref()
                .is_some_and(|sp| matches!(sp.split_count, SymExpr::Const(sc) if sc > 1))
        });
        if has_const_split_kv {
            let mut next_vid = next_free_val_id(&lowered.program);
            let mut split_val_by_m_tensor: HashMap<TensorId, (ValId, u32)> = HashMap::new();
            for (resolved, _) in &mut built_launches {
                let Some(spec) = resolved.online_softmax_split.as_mut() else {
                    continue;
                };
                let SymExpr::Const(sc) = spec.split_count else {
                    continue;
                };
                if sc <= 1 {
                    continue;
                }
                let sc_u32 = u32::try_from(sc).map_err(|_| ScheduleError::PlanBuild {
                    detail: format!("DecodeSplitKv split_count={sc} exceeds u32"),
                })?;
                let split_val = match split_val_by_m_tensor.get(&spec.m_tensor) {
                    Some(&(vid, prev_sc)) => {
                        if prev_sc != sc_u32 {
                            return Err(ScheduleError::PlanBuild {
                                detail: format!(
                                    "DecodeSplitKv pair for {:?} mismatched split_count ({prev_sc} vs {sc_u32})",
                                    spec.m_tensor
                                ),
                            });
                        }
                        vid
                    }
                    None => {
                        let vid = ValId(next_vid);
                        next_vid = next_vid.checked_add(1).ok_or_else(|| ScheduleError::PlanBuild {
                            detail: "ValId space exhausted while parameterizing DecodeSplitKv split_count".into(),
                        })?;
                        split_val_by_m_tensor.insert(spec.m_tensor, (vid, sc_u32));
                        lowered.program.params.push(RegionParam::Scalar(vid, DType::U32));
                        synthetic_u32_params.push((vid, sc_u32));
                        vid
                    }
                };
                spec.split_count = SymExpr::Param(split_val);
                if let seismic_schedule::OnlineSoftmaxSplitImpl::Register { plan, .. } =
                    &mut spec.implementation
                {
                    plan.split_count = 0;
                }
                if spec.role == seismic_schedule::OnlineSoftmaxSplitRole::Partial {
                    if let DispatchGrid::Direct(ref mut grid) = resolved.grid {
                        grid[2] = SymExpr::Param(split_val);
                    }
                }
            }
        }

        // Bind runtime `u32` scalar parameters for split-K contractions (`SplitReduceSpec`)
        // whose `partitions` is already `SymExpr::Param(split_val)` in `LoopProgram`, and
        // rewrite the Partial launch's `grid[2]` to `base_z * Param(split_val)` so all
        // `partitions >= 2` of the same tile emit bit-for-bit identical native code and
        // share driver residency reports (`Code Identity` / `Resource Identity`).
        let mut contract_split_by_val: HashMap<ValId, u32> = HashMap::new();
        for (launch_idx, (resolved, _)) in built_launches.iter_mut().enumerate() {
            let Some(spec) = resolved.split_reduce.as_ref() else {
                continue;
            };
            let SymExpr::Param(split_val) = spec.partitions else {
                continue;
            };
            let unit = winning.launch_units.get(launch_idx).ok_or_else(|| {
                ScheduleError::PlanBuild {
                    detail: format!("missing winning launch unit #{launch_idx} for split contraction"),
                }
            })?;
            let TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractMultiRowWarp { realization, .. },
            ) = &unit.payload
            else {
                return Err(ScheduleError::PlanBuild {
                    detail: format!(
                        "runtime-parameterized SplitReduceSpec on launch #{launch_idx} requires ContractMultiRowWarp payload"
                    ),
                });
            };
            let split = realization.split.as_ref().ok_or_else(|| {
                ScheduleError::PlanBuild {
                    detail: format!(
                        "runtime-parameterized SplitReduceSpec on launch #{launch_idx} missing ContractSplit"
                    ),
                }
            })?;
            match contract_split_by_val.get(&split_val) {
                Some(&prev_p) if prev_p != split.partitions => {
                    return Err(ScheduleError::PlanBuild {
                        detail: format!(
                            "ContractSplit pair for {:?} mismatched partitions ({prev_p} vs {})",
                            spec.partial_tensor, split.partitions
                        ),
                    });
                }
                Some(_) => {}
                None => {
                    contract_split_by_val.insert(split_val, split.partitions);
                    synthetic_u32_params.push((split_val, split.partitions));
                }
            }
            if spec.role == SplitReduceRole::Partial {
                if let DispatchGrid::Direct(ref mut grid) = resolved.grid {
                    grid[2] = SymExpr::Mul(
                        Box::new(realization.symbolic_grid[2].clone()),
                        Box::new(SymExpr::Param(split_val)),
                    )
                    .simplify();
                }
            }
        }

        let mut builder = PlanBuilder::new(&lowered.program, device_spec.clone());
        let mut launch_step_ids: Vec<seismic_schedule::StepNodeId> =
            Vec::with_capacity(built_launches.len());

        for (resolved, graph) in built_launches {
            let step_id = builder
                .push_resolved_launch(resolved, graph)
                .map_err(|detail| ScheduleError::PlanBuild { detail })?;
            launch_step_ids.push(step_id);
        }

        // Preserve real inter-launch DAG edges AND exact `StepEdgeKind` semantics
        // (`Data`, `PublishToWait`, `RequestToAwait`, `SplitAtPublication`, `PdlOverlap`)!
        for (from, to, kind) in derive_winning_launch_edges(winning) {
            if from >= launch_step_ids.len() || to >= launch_step_ids.len() || from == to {
                return Err(ScheduleError::PlanBuild {
                    detail: format!(
                        "invalid derived winning launch edge ({from} -> {to}, {kind:?}) for {} resolved launch(es)",
                        launch_step_ids.len()
                    ),
                });
            }
            builder.push_edge(launch_step_ids[from], launch_step_ids[to], kind);
        }

        let artifact = builder
            .finish_with_row_reductions(PlanOptimality::AnalyticalHeuristic {
                stages: launch_step_ids.len(),
            }, |axis, stmts, order| {
                ctx.get_or_init(|| LoweringContext::default().with_program(&lowered.program))
                    .row_reduces(axis, stmts, order)
            })
            .map_err(|detail| ScheduleError::PlanBuild { detail })?;
        verify_artifact(&artifact).map_err(|e| ScheduleError::PlanBuild {
            detail: format!("resolved artifact verification failed: {e:?}"),
        })?;

        Ok((artifact, lowered, protocol_graph, synthetic_u32_params))
    }
}

/// Smallest `ValId` strictly larger than every `ValId` defined or referenced
/// anywhere in `program` (params, tensor extents, body, result), so synthetic
/// scalar parameters never collide with lifted IR values.
fn next_free_val_id(program: &seismic_loop_ir::LoopProgram) -> u32 {
    let mut vals = HashSet::new();
    for param in &program.params {
        if let RegionParam::Scalar(v, _) = *param {
            vals.insert(v);
        }
    }
    for decl in &program.tensors {
        for ext in &decl.view.extents {
            collect_sym_expr_val_uses(ext, &mut vals);
        }
    }
    for param in &program.body.params {
        if let RegionParam::Scalar(v, _) = *param {
            vals.insert(v);
        }
    }
    let mut defs = HashSet::new();
    let mut uses = HashSet::new();
    for (_, s) in &program.body.stmts {
        collect_stmt_defs_and_uses(s, &mut defs, &mut uses);
    }
    vals.extend(defs);
    vals.extend(uses);
    for y in &program.body.yields {
        collect_region_value_val_uses(y, &mut vals);
    }
    collect_region_value_val_uses(&program.result, &mut vals);
    vals.into_iter().map(|v| v.0).max().map_or(0, |m| m + 1)
}

pub type InspectedRegion = (
    Arc<CompiledArtifact>,
    seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
    Vec<LoweredKernelSource>,
    LoweringContext,
);

/// Inspect an already lifted program through the production region search and emitter.
pub fn inspect_program(
    program: &seismic_loop_ir::compute::Computation,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> Result<InspectedRegion, CompilationError> {
    super::step_graph::builder::inspect_program(program, device_spec, options)
}

/// Inspect a selected plan without issuing work or overriding its numerical contract.
pub fn inspect_selected_region(
    region_name: &str,
    composed: &seismic_schedule::planning::ComposedRegion,
    winning: &WinningRegionExecution,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> Result<InspectedRegion, CompilationError> {
    // An external selection enters here before realization. Production
    // search already has the verified graphs and calls inspect_region directly.
    let verified = realize_launches(
        &composed.program,
        winning,
        Some(&composed.stmt_origin_map),
        Some(&composed.val_equiv),
        device_spec,
        options,
        None,
    ).map_err(|err| CompilationError::Schedule(err.into()))?;
    inspect_region(region_name, composed, winning, device_spec, options, verified)
}

/// Inspect a selected plan using an explicit candidate [`LoweringPolicy`],
/// validated fail-closed against [`LoweringPolicy::enumerate_search_candidates`],
/// [`LoweringPolicy::validate_for_kernel_and_device`], and the region/kernel
/// precision contract (enforcing forbidden exact-mode and wrong-target controls).
pub fn inspect_selected_region_with_policy(
    region_name: &str,
    composed: &seismic_schedule::planning::ComposedRegion,
    winning: &WinningRegionExecution,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    policy: &LoweringPolicy,
) -> Result<InspectedRegion, CompilationError> {
    let verified = realize_launches(
        &composed.program,
        winning,
        Some(&composed.stmt_origin_map),
        Some(&composed.val_equiv),
        device_spec,
        options,
        None,
    ).map_err(|err| CompilationError::Schedule(err.into()))?;
    let implementation = RegionImplementation::Scheduled(winning, verified);
    let emitted = emit_region_with_policy(
        region_name,
        composed,
        implementation,
        &[],
        &[],
        device_spec,
        options,
        Some(policy),
    )?;
    Ok((emitted.artifact, emitted.lowered_ir, emitted.lowered_kernels, emitted.lowering_ctx))
}

pub(crate) fn inspect_region(
    region_name: &str,
    composed: &seismic_schedule::planning::ComposedRegion,
    winning: &WinningRegionExecution,
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    verified: VerifiedRegionRealization,
) -> Result<InspectedRegion, CompilationError> {
    let implementation = RegionImplementation::Scheduled(winning, verified);
    let emitted = emit_region(region_name, composed, implementation, &[], &[],
                              device_spec, options)?;
    Ok((emitted.artifact, emitted.lowered_ir, emitted.lowered_kernels, emitted.lowering_ctx))
}

pub(crate) enum RegionImplementation<'a, R = VerifiedRegionRealization> {
    Scheduled(&'a WinningRegionExecution, R),
    Authored(super::native::AuthoredEntry<'a>),
}

struct EmittedRegion<'a> {
    // Launch graphs have moved into the artifact. Keep the selected origin
    // metadata for the manifest without retaining a second copy of the graphs.
    implementation: RegionImplementation<'a, ()>,
    artifact: Arc<CompiledArtifact>,
    lowered_ir: seismic_loop_ir::compute::to_loop_ir::LoweredComputation,
    protocol_graph: ProtocolGraph,
    lowering_ctx: LoweringContext,
    effective_options: ScheduleProgramOptions,
    scratch_ws: crate::compile_bridge::ArtifactScratchWorkspace,
    step_ops: Vec<DispatchStepOp>,
    dedicated_scratch_buffers: Vec<DedicatedScratchBuffer>,
    ir_aux_planes: HashMap<TensorId, Vec<TensorId>>,
    kv_aux_ordinals: HashMap<TensorId, Vec<usize>>,
    direct_abi: seismic_codegen::DirectLaunchAbi,
    lowered_kernels: Vec<LoweredKernelSource>,
    synthetic_u32_params: Vec<(ValId, u32)>,
}

/// Only externally bound tensors and their declared planes own a launch
/// pointer. Views of the same storage use that slot with their own IR byte
/// offset. Keep the 16-byte origin proof on the binding, never on a subview.
fn assign_region_buffer_ordinals(
    tensors: &[TensorDecl],
    params: &[RegionParam],
    primary: &HashSet<TensorId>,
    planes: &HashMap<TensorId, Vec<TensorId>>,
    ctx: &mut LoweringContext,
) -> (usize, HashMap<TensorId, Vec<usize>>) {
    let mut next = 0;
    let mut aux_ordinals = HashMap::new();
    let mut bound = primary.clone();
    // Lowering adds tensor parameters for ring headers and their payload planes.
    bound.extend(params.iter().filter_map(|param| match param {
        RegionParam::Tensor(tensor) => Some(*tensor),
        RegionParam::Scalar(..) => None,
    }));
    bound.extend(planes.values().flatten().copied());
    let mut storage_ordinals = HashMap::new();
    for decl in tensors {
        if decl.role != TensorRole::Scratch && bound.contains(&decl.id) {
            ctx.abi.tensor_ordinals.insert(decl.id, next);
            ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
            storage_ordinals.entry(decl.view.storage).or_insert(next);
            next += 1;
            if primary.contains(&decl.id)
                && !planes.contains_key(&decl.id)
                && multi_plane_kv_spec(decl.view.repr).is_some()
            {
                aux_ordinals.insert(decl.id, vec![next]);
                next += 1;
            }
        }
    }
    for decl in tensors {
        if decl.role != TensorRole::Scratch && !bound.contains(&decl.id) {
            if let Some(&ordinal) = storage_ordinals.get(&decl.view.storage) {
                ctx.abi.tensor_ordinals.insert(decl.id, ordinal);
            }
        }
    }
    (next, aux_ordinals)
}

/// Form code in artifact order so launch ordinals continue to identify the
/// same program and scratch layout. Submit those launches in dependency order.
fn dispatch_steps<'a>(
    entry_name: &str,
    artifact: &'a CompiledArtifact,
) -> Result<(Vec<&'a ScheduledKernel>, Vec<DispatchStepOp>, HashSet<TensorId>), CompilationError> {
    let graph = artifact.step_graph();
    let order = seismic_schedule::verify::step_graph_execution_order(graph)
        .map_err(|err| CompilationError::Schedule(ScheduleError::PlanBuild {
            detail: err.to_string(),
        }))?;
    let mut kernels = Vec::new();
    let mut indirect_commands = HashSet::new();
    let mut ordinals = Vec::with_capacity(graph.nodes().len());
    for (idx, node) in graph.nodes().iter().enumerate() {
        ordinals.push(kernels.len());
        if let StepNode::Kernel(kernel) = node {
            if kernel.in_dispatch_wait().is_some()
                && !artifact.target().limits().supports_in_dispatch_host_poll
            {
                return Err(CompilationError::Codegen(CompileBridgeError::UnsupportedProtocolNode {
                    entry_name: entry_name.into(),
                    step_node: seismic_schedule::StepNodeId(idx),
                    kind: "InDispatchWait",
                }));
            }
            if let DispatchGrid::Indirect { command_tensor, .. } = kernel.grid() {
                indirect_commands.insert(*command_tensor);
            }
            kernels.push(kernel);
        }
    }
    let ops = order.map(|step_node| match &graph.nodes()[step_node.0] {
        StepNode::Kernel(_) => DispatchStepOp::Kernel {
            step_node,
            launch_index: ordinals[step_node.0],
        },
        StepNode::HostWait(protocol) => DispatchStepOp::HostWait {
            step_node,
            protocol: protocol.clone(),
        },
        StepNode::HostPublish(protocol) => DispatchStepOp::HostPublish {
            step_node,
            protocol: protocol.clone(),
        },
        StepNode::RequestPages(page) => DispatchStepOp::RequestPages {
            step_node,
            page: page.clone(),
        },
        StepNode::AwaitPages(page) => DispatchStepOp::AwaitPages {
            step_node,
            page: page.clone(),
        },
    }).collect();
    Ok((kernels, ops, indirect_commands))
}

#[allow(clippy::too_many_arguments)]
fn emit_region<'a>(
    region_name: &str,
    composed: &seismic_schedule::planning::ComposedRegion,
    implementation: RegionImplementation<'a>,
    lifted_entries: &[&LiftedRegionEntry],
    entry_port_bindings: &[Vec<seismic_schedule::planning::EntryPortBinding>],
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> Result<EmittedRegion<'a>, CompilationError> {
    emit_region_with_policy(
        region_name,
        composed,
        implementation,
        lifted_entries,
        entry_port_bindings,
        device_spec,
        options,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_region_with_policy<'a>(
    region_name: &str,
    composed: &seismic_schedule::planning::ComposedRegion,
    implementation: RegionImplementation<'a>,
    lifted_entries: &[&LiftedRegionEntry],
    entry_port_bindings: &[Vec<seismic_schedule::planning::EntryPortBinding>],
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    policy_override: Option<&LoweringPolicy>,
) -> Result<EmittedRegion<'a>, CompilationError> {
    validate_device_spec_floor(device_spec)?;
    let effective_options = effective_options(&composed.program, options);
    let row_context = std::cell::OnceCell::new();
    let (implementation, (artifact, lowered_ir, protocol_graph, synthetic_u32_params)) = match implementation {
        RegionImplementation::Authored(entry) => {
            let (artifact, lowered_ir, protocol_graph) =
                entry.realize(composed, lifted_entries[0], device_spec)?;
            (
                RegionImplementation::Authored(entry),
                (artifact, lowered_ir, protocol_graph, Vec::new()),
            )
        }
        RegionImplementation::Scheduled(winning, verified) => (
            RegionImplementation::Scheduled(winning, ()),
            verified.build_artifact_with_context(&composed.program, winning, device_spec, &row_context)
                .map_err(CompilationError::Schedule)?,
        ),
    };
    let artifact = Arc::new(artifact);

    let (kernels, step_ops, indirect_command_tensors) = dispatch_steps(region_name, &artifact)?;

    let region_override = match implementation {
        RegionImplementation::Authored(_) => policy_override,
        RegionImplementation::Scheduled(..) if kernels.is_empty() => policy_override,
        RegionImplementation::Scheduled(..) => None,
    };
    let region_policy = LoweringPolicy::select_for_region(
        &effective_options.precision,
        device_spec,
        effective_options.known_head_dim_w,
        region_override,
    )
    .map_err(|detail| {
        CompilationError::Codegen(CompileBridgeError::Codegen {
            entry_name: region_name.to_string(),
            kernel_index: 0,
            detail,
        })
    })?;
    let mut lowering_ctx = row_context.into_inner()
        .unwrap_or_else(|| LoweringContext::default().with_program(&lowered_ir.program));
    lowering_ctx.policy = region_policy.clone();

    // 4. Identify primary external tensors and any IR-level auxiliary plane tensors
    //    strictly for `ViewElem::MultiPlane` parameters.
    let primary_param_tids: HashSet<TensorId> = composed.external_tensors.values().copied().collect();
    let mut expected_aux_counts: HashMap<TensorId, usize> = primary_param_tids
        .iter()
        .map(|&tid| (tid, 0usize))
        .collect();
    for (local_idx, entry) in lifted_entries.iter().enumerate() {
        let Some(bindings) = entry_port_bindings.get(local_idx) else {
            continue;
        };
        for p in &entry.mono_entry.schema.parameters {
            if !p.present {
                continue;
            }
            let Some(ext_name) = bindings.iter().find_map(|b| {
                if b.port_name == p.name {
                    match &b.target {
                        seismic_schedule::planning::RegionPortTarget::External { name, .. } => {
                            Some(name.as_str())
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            }) else {
                continue;
            };
            let Some(&comp_tid) = composed.external_tensors.get(ext_name) else {
                continue;
            };
            let aux_count = param_expected_aux_planes(&p.kind);
            let entry_slot = expected_aux_counts.entry(comp_tid).or_insert(0);
            *entry_slot = (*entry_slot).max(aux_count);
        }
    }
    let ir_aux_planes = collect_ir_aux_planes(&composed.program.views, &expected_aux_counts);
    // Deduplicate `slab_rows_words` for slab tensors (and their auxiliary planes)
    // that share the same `(local_idx, rows_per_slab)` scalar parameter so all KV
    // planes share one `div.u32` via `slab_div_cache`.
    let mut pre_slab_rows_key: HashMap<TensorId, (usize, ValId)> = HashMap::new();
    for (local_idx, entry) in lifted_entries.iter().enumerate() {
        let Some(bindings) = entry_port_bindings.get(local_idx) else {
            continue;
        };
        for p in &entry.mono_entry.schema.parameters {
            if !p.present {
                continue;
            }
            let Some(ext_name) = bindings.iter().find_map(|b| {
                if b.port_name == p.name {
                    match &b.target {
                        seismic_schedule::planning::RegionPortTarget::External { name, .. } => {
                            Some(name.as_str())
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            }) else {
                continue;
            };
            let Some(&comp_tid) = composed.external_tensors.get(ext_name) else {
                continue;
            };
            if let ParameterKind::View(vt) = &p.kind {
                if let seismic_lang::program::types::ViewBacking::Storage(sb) = &vt.backing {
                    if let Some(rows_pid) = sb.slab.and_then(|spec| spec.rows_per_slab) {
                        if let Some(&orig_rows_vid) = entry.lifted.param_scalars.get(&rows_pid) {
                            pre_slab_rows_key.insert(comp_tid, (local_idx, orig_rows_vid));
                            if let Some(aux_tids) = ir_aux_planes.get(&comp_tid) {
                                for &aux_tid in aux_tids {
                                    pre_slab_rows_key.insert(aux_tid, (local_idx, orig_rows_vid));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Assign deterministic buffer ordinals and parameter word offsets.
    let (next_buf_ord, kv_aux_ordinals) = assign_region_buffer_ordinals(
        &lowered_ir.program.tensors,
        &lowered_ir.program.params,
        &primary_param_tids,
        &ir_aux_planes,
        &mut lowering_ctx,
    );
    let mut next_word = 0usize;
    let mut packed_scratch_decls: Vec<&TensorDecl> = Vec::new();
    let mut shared_slab_rows_word: HashMap<(usize, ValId), usize> = HashMap::new();
    for decl in &lowered_ir.program.tensors {
        if decl.role == TensorRole::Scratch {
            packed_scratch_decls.push(decl);
        }
        for axis in 0..decl.view.extents.len() {
            lowering_ctx.abi.extent_params.insert((decl.id, axis), next_word);
            next_word += 1;
        }
        if decl.view.slab.is_some() {
            let word = if let Some(&key) = pre_slab_rows_key.get(&decl.id) {
                *shared_slab_rows_word.entry(key).or_insert_with(|| {
                    let w = next_word;
                    next_word += 1;
                    w
                })
            } else {
                let w = next_word;
                next_word += 1;
                w
            };
            lowering_ctx.abi.slab_rows_words.insert(decl.id, word);
        }
    }
    for param in &lowered_ir.program.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            lowering_ctx.abi.param_words.insert(vid, next_word);
            next_word += if matches!(dtype, DType::U64) { 2 } else { 1 };
        }
    }

    let scratch_ws = plan_scratch_workspace_from_artifact(
        &lowered_ir.program,
        &artifact,
        &kernels,
        &packed_scratch_decls,
        &indirect_command_tensors,
        next_buf_ord,
        &mut lowering_ctx,
    )
    .map_err(CompilationError::Codegen)?;

    let mut extra_buf_ord =
        next_buf_ord + usize::from(scratch_ws.workspace_buffer_ordinal.is_some());
    let mut dedicated_scratch_buffers: Vec<DedicatedScratchBuffer> = Vec::new();
    for decl in &packed_scratch_decls {
        if !lowering_ctx.abi.tensor_ordinals.contains_key(&decl.id)
            && !scratch_ws.workspace_plan.promoted_tensors.contains(&decl.id)
        {
            let ord = extra_buf_ord;
            lowering_ctx.abi.tensor_ordinals.insert(decl.id, ord);
            extra_buf_ord += 1;
            let elem_bytes = decl.view.decoded_dtype.bytes().max(1) as i64;
            let mut byte_size = SymExpr::Const(elem_bytes);
            for ext in &decl.view.extents {
                byte_size = SymExpr::Mul(Box::new(byte_size), Box::new(ext.clone()));
            }
            dedicated_scratch_buffers.push(DedicatedScratchBuffer {
                tensor_id: decl.id,
                buffer_ordinal: ord,
                byte_size,
                is_indirect_command: indirect_command_tensors.contains(&decl.id),
            });
        }
    }

    if kernels.iter().any(|kernel| kernel.has_checks()) {
        lowering_ctx.abi.check_status_ordinal = Some(extra_buf_ord);
    }
    let mut direct_abi = lowering_ctx.abi.direct_launch_abi();
    direct_abi.buffer_count = direct_abi.buffer_count.max(extra_buf_ord);
    let lowered_kernels = match implementation {
        RegionImplementation::Authored(entry) =>
            entry.emit(region_name, composed, lifted_entries[0], &lowering_ctx, direct_abi)?,
        RegionImplementation::Scheduled(..) => {
            let mut lowered_kernels: Vec<LoweredKernelSource> = Vec::with_capacity(kernels.len());
            let mut last_selected_policy: Option<LoweringPolicy> = None;
            for (idx, kernel) in kernels.iter().enumerate() {
                let symbol = if idx == 0 {
                    region_name.to_string()
                } else {
                    format!("{region_name}_k{idx}")
                };
                let selected_policy = LoweringPolicy::select_for_scheduled_kernel(
                    &effective_options.precision,
                    kernel,
                    device_spec,
                    effective_options.known_head_dim_w,
                    None,
                    policy_override,
                )
                .map_err(|detail| {
                    CompilationError::Codegen(CompileBridgeError::Codegen {
                        entry_name: region_name.to_string(),
                        kernel_index: idx,
                        detail,
                    })
                })?;
                lowering_ctx.policy = selected_policy.clone();
                let lowered = lower_kernel_to_source(
                    device_spec,
                    kernel,
                    &lowering_ctx,
                    scratch_ws.launch_local_layouts.get(idx),
                    direct_abi,
                    &symbol,
                    region_name,
                    idx,
                )
                .map_err(CompilationError::Codegen)?;
                last_selected_policy = Some(selected_policy);
                lowered_kernels.push(lowered);
            }
            if kernels.len() == 1 || policy_override.is_some() {
                if let Some(selected) = last_selected_policy {
                    lowering_ctx.policy = selected;
                }
            } else {
                lowering_ctx.policy = region_policy;
            }
            lowered_kernels
        }
    };

    Ok(EmittedRegion { implementation, artifact, lowered_ir, protocol_graph, lowering_ctx,
        effective_options, scratch_ws, step_ops, dedicated_scratch_buffers,
        ir_aux_planes, kv_aux_ordinals, direct_abi, lowered_kernels, synthetic_u32_params })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_region(
    region_name: &str,
    composed: &seismic_schedule::planning::ComposedRegion,
    implementation: RegionImplementation<'_>,
    lifted_entries: &[&LiftedRegionEntry],
    entry_port_bindings: &[Vec<seismic_schedule::planning::EntryPortBinding>],
    per_entry_known_dims: &[(usize, BTreeMap<String, u32>)],
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> Result<CompiledRegion, CompilationError> {
    let entry_count = composed.instances.len();
    assert_eq!(entry_count, lifted_entries.len());
    assert_eq!(entry_count, entry_port_bindings.len());
    let EmittedRegion { implementation, artifact, lowered_ir, protocol_graph, lowering_ctx,
        effective_options, scratch_ws, step_ops, dedicated_scratch_buffers,
        ir_aux_planes, kv_aux_ordinals, direct_abi, lowered_kernels, synthetic_u32_params } =
        emit_region(region_name, composed, implementation, lifted_entries, entry_port_bindings,
                    device_spec, options)?;
    let kernels: Vec<_> = artifact.step_graph().nodes().iter().filter_map(|node| {
        if let StepNode::Kernel(kernel) = node { Some(kernel) } else { None }
    }).collect();
    // 6. Assemble multi-entry `DispatchLayout` + `DispatchRegionBindings`.
    let tensor_decls_by_id: HashMap<TensorId, &TensorDecl> = lowered_ir
        .program
        .tensors
        .iter()
        .map(|d| (d.id, d))
        .collect();

    let mut names = RegionSlotNames::new(composed.external_tensors.keys().cloned().collect());
    let slots: Vec<_> = lifted_entries.iter().zip(entry_port_bindings).enumerate()
        .map(|(local, (entry, bindings))| names.parameters(entry_count, local, entry, bindings))
        .collect();

    let mut tensor_params = Vec::new();
    let mut scalar_params = Vec::new();
    let mut produced_obligations = Vec::new();
    let mut tensor_slab_rows_val: HashMap<TensorId, ValId> = HashMap::new();
    let mut elided_port_vals: HashSet<ValId> = HashSet::new();
    let mut solvable_bound_vals: HashSet<ValId> =
        composed.program.dim_facts.known_consts.keys().copied().collect();
    let mut present_extent_exprs: Vec<SymExpr> = Vec::new();
    // Issue a shared tensor once with the mutability of the whole slot,
    // including writers encountered after its first reader.
    let mut pending_tensors: HashMap<_, _> = composed.cache_key.external_port_order.iter()
        .map(|(name, is_mut)| (composed.external_tensors[name], *is_mut))
        .collect();
    let mut manifest_external_ports = Vec::new();
    let mut manifest_scalar_params = Vec::new();
    let mut dim_extent_sources = HashMap::new();

    for (local_idx, entry) in lifted_entries.iter().enumerate() {
        let val_map = &composed.instances[local_idx].val_remap;
        let sym_map = &entry.lifted.symbols;
        let params = &slots[local_idx];
        use super::dispatch::{DispatchResult, ScalarRefinement};
        use seismic_lang::program::{RefinedIndexTy, ResultKind};
        let lower_bound = |bound| {
            lower_nat_expr(bound, &entry.mono_entry.arena, sym_map)
                .map(|expr| remap_sym_expr(&expr, val_map))
                .map_err(CompilationError::Lift)
        };

        for p in &entry.mono_entry.schema.parameters {
            if !p.present {
                if let ParameterKind::View(vt) = &p.kind {
                    let mut orig_elided = HashSet::new();
                    collect_view_domain_params(
                        &vt.domain,
                        &entry.mono_entry.arena,
                        sym_map,
                        &mut orig_elided,
                    );
                    for ov in orig_elided {
                        elided_port_vals.insert(val_map[&ov]);
                    }
                }
                continue;
            }

            if let ParameterKind::View(view) = &p.kind {
                let (logical, packed) = contract::view_shape(entry, view)?;
                for (axis, extent) in logical.iter().enumerate() {
                    if let Some((orig_vid, divisor)) = extract_linear_extent_dim(extent) {
                        dim_extent_sources.entry((local_idx, orig_vid))
                            .or_insert_with(|| DispatchDimSource::FromTensorExtent {
                                local_idx, orig_port_name: p.name.clone(), axis, divisor, packed,
                            });
                    }
                }
                let Some(name) = params.get(&p.id) else {
                    // Intra-region elided intermediate — not an external tensor param.
                    continue;
                };
                let ext_name = name.as_str();
                let composed_tid = composed.external_tensors[ext_name];

                if let ParameterKind::View(vt) = &p.kind {
                    if let seismic_lang::program::types::ViewBacking::Storage(sb) = &vt.backing {
                        if let Some(rows_pid) = sb.slab.and_then(|spec| spec.rows_per_slab) {
                            if let Some(&orig_rows_vid) = entry.lifted.param_scalars.get(&rows_pid)
                            {
                                let comp_rows_vid =
                                    val_map[&orig_rows_vid];
                                tensor_slab_rows_val.insert(composed_tid, comp_rows_vid);
                                if let Some(aux_tids) = ir_aux_planes.get(&composed_tid) {
                                    for &aux_tid in aux_tids {
                                        tensor_slab_rows_val.insert(aux_tid, comp_rows_vid);
                                    }
                                }
                            }
                        }
                    }
                }

                if let Some(is_mut) = pending_tensors.remove(&composed_tid) {
                    if let Some(&ord) = lowering_ctx.abi.tensor_ordinals.get(&composed_tid) {
                        let view = &tensor_decls_by_id[&composed_tid].view;
                        let multi_plane = packed.or_else(|| multi_plane_kv_spec(view.repr));
                        let extents = if multi_plane.is_some() {
                            logical.iter().map(|e| remap_sym_expr(e, val_map)).collect()
                        } else {
                            view.extents.clone()
                        };
                        for ext in &extents {
                            if let SymExpr::Param(vid) = ext {
                                solvable_bound_vals.insert(*vid);
                            } else {
                                present_extent_exprs.push(ext.clone());
                            }
                        }
                        let aux_planes = build_dispatch_aux_planes(
                            composed_tid,
                            &ir_aux_planes,
                            &kv_aux_ordinals,
                            &lowering_ctx.abi.tensor_ordinals,
                            &tensor_decls_by_id,
                        )?;
                        use seismic_lang::program::types::{RefinedIndexTy, ViewBacking, ViewElem};
                        use seismic_lang::registry::{dense, multi_plane_projection};
                        let ParameterKind::View(param) = &p.kind else {
                            unreachable!("only views have physical tensor parameters")
                        };
                        let ViewBacking::Storage(storage) = &param.backing;
                        let access = storage.access;
                        let source = match &param.elem {
                            ViewElem::Refined(RefinedIndexTy::OptIndex {
                                storage: DType::I32, absent_sentinel, ..
                            }) if *absent_sentinel == u64::from(u32::MAX)
                                && view.repr == dense(DType::I32) =>
                            {
                                DispatchTensorSource::OptionalIndex32(access)
                            }
                            _ => {
                                let repr = multi_plane_projection(view.repr)
                                    .map_or(view.repr, |projection| dense(projection.word_dtype));
                                DispatchTensorSource::Parameter(access, repr)
                            }
                        };
                        tensor_params.push(DispatchTensorParam {
                            source,
                            name: ext_name.to_owned(),
                            tensor_id: composed_tid,
                            storage_id: view.storage,
                            buffer_ordinal: ord,
                            aux_planes,
                            multi_plane,
                            extents,
                            is_slab: view.slab.is_some(),
                        });
                        manifest_external_ports.push(DispatchExternalPortBinding {
                            external_name: ext_name.to_owned(),
                            local_idx,
                            orig_port_name: p.name.clone(),
                            is_mut,
                        });
                    }
                }

                // Produced GPU-producer obligations on mutable refined output views.
                let decl = tensor_decls_by_id.get(&composed_tid);
                if decl.is_some_and(|d| matches!(d.role, TensorRole::Output | TensorRole::InOut)) {
                    if let ParameterKind::View(vt) = &p.kind {
                        if let seismic_lang::program::types::ViewElem::Refined(ref rty) = vt.elem {
                            match rty {
                                seismic_lang::program::types::RefinedIndexTy::Index {
                                    bound, ..
                                } => {
                                    if let Ok(b) =
                                        lower_nat_expr(*bound, &entry.mono_entry.arena, sym_map)
                                    {
                                        produced_obligations.push(
                                            ObligationTemplate::IndexBounds {
                                                present_indices: None,
                                                param_name: ext_name.to_owned(),
                                                bound: remap_sym_expr(&b, val_map),
                                                absent_sentinel: None,
                                            },
                                        );
                                    }
                                }
                                seismic_lang::program::types::RefinedIndexTy::OptIndex {
                                    bound,
                                    absent_sentinel,
                                    ..
                                } => {
                                    if let Ok(b) =
                                        lower_nat_expr(*bound, &entry.mono_entry.arena, sym_map)
                                    {
                                        produced_obligations.push(
                                            ObligationTemplate::IndexBounds {
                                                present_indices: None,
                                                param_name: ext_name.to_owned(),
                                                bound: remap_sym_expr(&b, val_map),
                                                absent_sentinel: Some(*absent_sentinel),
                                            },
                                        );
                                    }
                                }
                                seismic_lang::program::types::RefinedIndexTy::Range {
                                    bound, ..
                                } => {
                                    if let Ok(b) =
                                        lower_nat_expr(*bound, &entry.mono_entry.arena, sym_map)
                                    {
                                        produced_obligations.push(
                                            ObligationTemplate::RangeBounds {
                                                param_name: ext_name.to_owned(),
                                                bound: remap_sym_expr(&b, val_map),
                                            },
                                        );
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            } else if matches!(p.kind, ParameterKind::Ring(_) | ParameterKind::Lease(_)) {
                use seismic_loop_ir::compute::to_loop_ir::RingPayloadSource;

                let instance = &composed.instances[local_idx];
                let (ring, incoming) = if let Some(original) = entry.lifted.param_rings.get(&p.id) {
                    (instance.ring_remap[original], None)
                } else {
                    let lease = instance.lease_remap[&entry.lifted.param_leases[&p.id]];
                    let (ring, record, epoch) = lowered_ir.lease_param_scalars[&lease];
                    (ring, Some((lease, record, epoch)))
                };
                let ext_name = params[&p.id].as_str();

                // The same typed ring ABI serves a signal followed by a stream
                // in this entry and an incoming lease from another invocation.
                let port = manifest_external_ports.len();
                let mut push_plane = |tensor_id: TensorId, name: String, projection| {
                    let Some(&buffer_ordinal) = lowering_ctx.abi.tensor_ordinals.get(&tensor_id)
                        else { return };
                    let view = &tensor_decls_by_id[&tensor_id].view;
                    for ext in &view.extents {
                        if let SymExpr::Param(vid) = ext {
                            solvable_bound_vals.insert(*vid);
                        } else {
                            present_extent_exprs.push(ext.clone());
                        }
                    }
                    tensor_params.push(DispatchTensorParam {
                        source: DispatchTensorSource::Ring {
                            ring,
                            port,
                            repr: view.repr,
                            projection,
                        },
                        name,
                        tensor_id,
                        storage_id: view.storage,
                        buffer_ordinal,
                        aux_planes: Vec::new(),
                        multi_plane: None,
                        extents: view.extents.clone(),
                        is_slab: false,
                    });
                };
                let header = if incoming.is_some() {
                    RingProjection::LeaseHeader
                } else {
                    RingProjection::Header
                };
                push_plane(lowered_ir.ring_tensors[&ring], ext_name.to_owned(), header);
                for payload in &lowered_ir.ring_payloads {
                    if payload.ring != ring { continue; }
                    let projection = match (&payload.source, incoming) {
                        (RingPayloadSource::Signal { record, epoch }, None) =>
                            RingProjection::SignalPlane {
                                plane: payload.plane.clone(),
                                address: Box::new((record.clone(), epoch.clone())),
                            },
                        (RingPayloadSource::Incoming(source), Some((lease, ..)))
                            if *source == lease => RingProjection::LeasePlane(payload.plane.clone()),
                        _ => continue,
                    };
                    push_plane(payload.tensor, format!("{ext_name}::{}", payload.plane), projection);
                }
                manifest_external_ports.push(DispatchExternalPortBinding {
                    external_name: ext_name.to_owned(),
                    local_idx,
                    orig_port_name: p.name.clone(),
                    is_mut: true,
                });
                if let Some((_, record, epoch)) = incoming {
                    for (name, source, val_id, dtype) in [
                        ("__lease_record", DispatchScalarSource::LeaseRecord(port), record, DType::U32),
                        ("__lease_epoch", DispatchScalarSource::LeaseEpoch(port), epoch, DType::U64),
                    ] {
                        solvable_bound_vals.insert(val_id);
                        scalar_params.push(DispatchScalarParam {
                            source,
                            param_id: Some(p.id),
                            name: format!("{ext_name}::{name}"),
                            val_id,
                            dtype,
                        });
                    }
                }
            } else if let Some(&orig_vid) = entry.lifted.param_scalars.get(&p.id) {
                let comp_vid = val_map[&orig_vid];
                let dtype = match &p.kind {
                    ParameterKind::Scalar { dtype, .. } => *dtype,
                    ParameterKind::Refined(ty) => ty.storage_dtype(),
                    _ => unreachable!("only scalar and refined parameters lift into scalar slots"),
                };
                let region_param_name = params[&p.id].clone();
                solvable_bound_vals.insert(comp_vid);
                scalar_params.push(DispatchScalarParam {
                    source: match &p.kind {
                        ParameterKind::Refined(RefinedIndexTy::OptIndex { bound, .. }) =>
                            DispatchScalarSource::Refined(ScalarRefinement::OptionalIndex, lower_bound(*bound)?),
                        ParameterKind::Refined(RefinedIndexTy::Index { bound, .. }) =>
                            DispatchScalarSource::Refined(ScalarRefinement::Index, lower_bound(*bound)?),
                        ParameterKind::Refined(RefinedIndexTy::Range { bound, .. }) =>
                            DispatchScalarSource::Refined(ScalarRefinement::Range, lower_bound(*bound)?),
                        _ => DispatchScalarSource::Parameter,
                    },
                    param_id: Some(p.id),
                    name: region_param_name.clone(),
                    val_id: comp_vid,
                    dtype,
                });
                manifest_scalar_params.push(DispatchRegionScalarBinding {
                    region_param_name,
                    local_idx,
                    orig_param_name: p.name.clone(),
                });
            }
        }

        // A returned leaf is already a physical output of the lifted program.
        // Only escaped leaves need a destination at the dispatch boundary.
        for (index, &local_tensor) in entry.lifted.result_tensors.iter().enumerate() {
            let binding = entry_port_bindings[local_idx]
                .iter()
                .find(|b| b.local_tensor == local_tensor)
                .expect("lifted result tensor has a region binding");
            let seismic_schedule::planning::RegionPortTarget::External { name, is_mut } =
                &binding.target else { continue };
            let tensor_id = composed.external_tensors[name];
            let view = &tensor_decls_by_id[&tensor_id].view;
            if !*is_mut || pending_tensors.remove(&tensor_id).is_none() {
                return Err(CompilationError::Schedule(ScheduleError::PlanBuild {
                    detail: format!("result destination `{name}` must be a distinct writable port"),
                }));
            }
            if view.slab.is_some() || multi_plane_kv_spec(view.repr).is_some() {
                return Err(CompilationError::Schedule(ScheduleError::PlanBuild {
                    detail: format!("result `{name}` requires a single contiguous storage plane"),
                }));
            }
            let refinement = match entry.mono_entry.schema.results[index].kind {
                ResultKind::Index { bound } => Some((ScalarRefinement::Index, bound)),
                ResultKind::OptIndex { bound } => Some((ScalarRefinement::OptionalIndex, bound)),
                ResultKind::Range { bound } => Some((ScalarRefinement::Range, bound)),
                ResultKind::Scalar(_) | ResultKind::Tensor { .. } | ResultKind::RefinedTensor { .. } => None,
                ResultKind::Lease { .. } => unreachable!("a lease has no result tensor"),
            };
            let refinement = if let Some((kind, bound)) = refinement {
                Some((kind, lower_bound(bound)?))
            } else {
                None
            };
            tensor_params.push(DispatchTensorParam {
                source: DispatchTensorSource::Result(DispatchResult { repr: view.repr, refinement }),
                name: name.clone(),
                tensor_id,
                storage_id: view.storage,
                buffer_ordinal: lowering_ctx.abi.tensor_ordinals[&tensor_id],
                aux_planes: Vec::new(),
                multi_plane: None,
                extents: view.extents.clone(),
                is_slab: false,
            });
            manifest_external_ports.push(DispatchExternalPortBinding {
                external_name: name.clone(),
                local_idx,
                orig_port_name: binding.port_name.clone(),
                is_mut: true,
            });
        }
    }

    for (idx, &(vid, val)) in synthetic_u32_params.iter().enumerate() {
        solvable_bound_vals.insert(vid);
        scalar_params.push(DispatchScalarParam {
            source: DispatchScalarSource::FixedU32(val),
            param_id: None,
            name: format!("__seismic_split_count_{idx}"),
            val_id: vid,
            dtype: DType::U32,
        });
    }

    contract::close_extents(&mut solvable_bound_vals, || present_extent_exprs.iter());

    let mut all_tensor_extents = Vec::new();
    for decl in &lowered_ir.program.tensors {
        for (axis, expr) in decl.view.extents.iter().enumerate() {
            if let Some(&word_offset) = lowering_ctx.abi.extent_params.get(&(decl.id, axis)) {
                all_tensor_extents.push(DispatchTensorExtent {
                    tensor_id: decl.id,
                    axis,
                    expr: expr.clone(),
                    word_offset,
                });
            }
        }
    }

    // Slab bindings must follow the same declaration order as the word
    // allocation above, even for several planes sharing a word.
    let slab_rows_words = ordered_slab_words(
        lowered_ir.program.tensors.iter().map(|decl| decl.id),
        &lowering_ctx.abi.slab_rows_words,
        &tensor_slab_rows_val,
    );

    let mut param_words = Vec::new();
    for param in &lowered_ir.program.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            if let Some(&word_offset) = lowering_ctx.abi.param_words.get(&vid) {
                param_words.push((vid, dtype, word_offset));
            }
        }
    }

    let scratch_workspace = if scratch_ws.workspace_allocated {
        scratch_ws
            .workspace_buffer_ordinal
            .map(|ord| (ord, scratch_ws.workspace_total_bytes.clone()))
    } else {
        None
    };

    let mut launches: Vec<DispatchLaunch> = Vec::with_capacity(kernels.len());
    for (k, l) in kernels.iter().zip(lowered_kernels.iter()) {
        let indirect_command_ordinal = match k.grid() {
            DispatchGrid::Direct(_) => None,
            DispatchGrid::Indirect { command_tensor, .. } => {
                let ord = lowering_ctx
                    .abi
                    .tensor_ordinals
                    .get(command_tensor)
                    .copied()
                    .ok_or_else(|| {
                        CompilationError::Codegen(CompileBridgeError::UnsupportedIndirectGrid {
                            entry_name: region_name.to_owned(),
                            command_tensor: *command_tensor,
                            producer_step: match k.grid() {
                                DispatchGrid::Indirect { producer_step, .. } => *producer_step,
                                DispatchGrid::Direct(_) => unreachable!(),
                            },
                            detail: "indirect command tensor has no assigned ABI buffer ordinal"
                                .to_owned(),
                        })
                    })?;
                Some(ord)
            }
        };
        let ring_actions: Vec<_> = ring_sites(&lowered_ir, k.graph()).into_iter().map(|(_, site)| {
            RingAction {
                buffer_ordinal: lowering_ctx.abi.tensor_ordinals[&site.tensor],
                record: site.record.clone(),
                epoch: site.epoch.clone(),
                kind: site.kind,
            }
        }).collect();
        let has_in_dispatch_wait = k.in_dispatch_wait().is_some() || k.has_inline_await_slot();
        launches.push(DispatchLaunch {
            // The specialized shader addresses complete query tiles and KV
            // heads by WorkgroupId. It never reads NumWorkgroups. Keep wait,
            // fault and publication protocols at their original granularity.
            independent_simt_attention: k.flash_attention_mma().is_some_and(|fa|
                matches!(fa.product, seismic_schedule::FlashAttentionProduct::Simt))
                && k.coordinate_map().grid_stride_domains.is_empty()
                && !has_in_dispatch_wait
                && !k.has_checks() && ring_actions.is_empty(),
            has_in_dispatch_wait,
            ring_actions,
            checked: k.has_checks(),
            grid: k.grid().clone(),
            block: k.block(),
            dynamic_smem_bytes: l.dynamic_smem_bytes,
            indirect_command_ordinal,
        });
    }

    // Merge bind obligations across all entries in this region, skipping obligations
    // whose target tensor was elided into a region-internal intermediate.
    let mut obligations = Vec::new();
    let mut merged_bind_obligations = Vec::new();
    let mut domains = Vec::new();
    let mut live_obligation_vals: HashSet<ValId> = HashSet::new();
    for (local_idx, entry) in lifted_entries.iter().enumerate() {
        let val_map = &composed.instances[local_idx].val_remap;
        let sym_map = &entry.lifted.symbols;
        // The language owns guard specialization and expression semantics.
        // Keep residual free dimensions live even if their only view vanished.
        if let Some(domain) = contract::project_domain(
            entry,
            region_scoped_name(entry_count, local_idx, &composed.instances[local_idx].entry_name),
            |id| val_map[&id],
        )? {
            live_obligation_vals.extend(domain.arguments.iter().map(|&(_, id)| id));
            domains.push(domain);
        }
        let resolve_param_name = |pid: seismic_lang::ids::ParameterId| {
            slots[local_idx].get(&pid).cloned()
        };

        for ob in &entry.lifted.bind_obligations {
            merged_bind_obligations.push(ob.clone());
            let template = match ob {
                // Scalar bounds are part of their ABI slot and checked during
                // shape binding. Only tensor bounds need certificate discharge.
                BindObligation::IndexBounds { param, .. } | BindObligation::RangeBounds { param, .. }
                    if entry.lifted.param_scalars.contains_key(param) => continue,
                BindObligation::IndexBounds {
                    param,
                    bound,
                    absent_sentinel,
                } => {
                    let Some(param_name) = resolve_param_name(*param) else {
                        continue;
                    };
                    let b = remap_sym_expr(
                        &lower_nat_expr(*bound, &entry.mono_entry.arena, sym_map)
                            .map_err(CompilationError::Lift)?,
                        val_map,
                    );
                    collect_sym_expr_params(&b, &mut live_obligation_vals);
                    ObligationTemplate::IndexBounds {
                        present_indices: entry.lifted.param_tensors.get(param)
                            .and_then(|local| composed.instances[local_idx].tensor_remap.get(local))
                            .and_then(|id| composed.program.dim_facts.present_indices.get(id)).copied(),
                        param_name,
                        bound: b,
                        absent_sentinel: *absent_sentinel,
                    }
                }
                BindObligation::RangeBounds { param, bound } => {
                    let Some(param_name) = resolve_param_name(*param) else {
                        continue;
                    };
                    let b = remap_sym_expr(
                        &lower_nat_expr(*bound, &entry.mono_entry.arena, sym_map)
                            .map_err(CompilationError::Lift)?,
                        val_map,
                    );
                    collect_sym_expr_params(&b, &mut live_obligation_vals);
                    ObligationTemplate::RangeBounds {
                        param_name,
                        bound: b,
                    }
                }
                BindObligation::SegmentDisjoint { param, bound } => {
                    let Some(param_name) = resolve_param_name(*param) else {
                        continue;
                    };
                    let b = remap_sym_expr(
                        &lower_nat_expr(*bound, &entry.mono_entry.arena, sym_map)
                            .map_err(CompilationError::Lift)?,
                        val_map,
                    );
                    collect_sym_expr_params(&b, &mut live_obligation_vals);
                    ObligationTemplate::SegmentDisjoint {
                        param_name,
                        bound: b,
                    }
                }
                BindObligation::UniqueIndex {
                    param,
                    bound,
                    ignore_absent_sentinel,
                } => {
                    let Some(param_name) = resolve_param_name(*param) else {
                        continue;
                    };
                    let b = remap_sym_expr(
                        &lower_nat_expr(*bound, &entry.mono_entry.arena, sym_map)
                            .map_err(CompilationError::Lift)?,
                        val_map,
                    );
                    collect_sym_expr_params(&b, &mut live_obligation_vals);
                    ObligationTemplate::UniqueIndex {
                        param_name,
                        bound: b,
                        ignore_absent_sentinel: *ignore_absent_sentinel,
                    }
                }
                BindObligation::IndexValueDisjoint {
                    lhs,
                    rhs,
                    allow_same_index,
                } => {
                    let (Some(lhs_name), Some(rhs_name)) =
                        (resolve_param_name(*lhs), resolve_param_name(*rhs))
                    else {
                        continue;
                    };
                    ObligationTemplate::IndexValueDisjoint {
                        lhs_name,
                        rhs_name,
                        allow_same_index: *allow_same_index,
                    }
                }
                BindObligation::BufferByteDisjoint {
                    params,
                    granule_bytes,
                } => {
                    let (Some(lhs_name), Some(rhs_name)) =
                        (resolve_param_name(params[0]), resolve_param_name(params[1]))
                    else {
                        continue;
                    };
                    ObligationTemplate::BufferByteDisjoint {
                        lhs_name,
                        rhs_name,
                        granule_bytes: *granule_bytes,
                    }
                }
                BindObligation::ScalarPositive { param } => {
                    let Some(param_name) = resolve_param_name(*param) else {
                        continue;
                    };
                    ObligationTemplate::ScalarPositive { param_name }
                }
                BindObligation::SelectionCapacity {
                    span_params,
                    block_rows_param,
                    bitmap_bits,
                } => {
                    let Some(block_rows_name) = resolve_param_name(*block_rows_param) else {
                        continue;
                    };
                    let mut span_names = Vec::with_capacity(span_params.len());
                    let mut all_present = true;
                    for p in span_params {
                        if let Some(n) = resolve_param_name(*p) {
                            span_names.push(n);
                        } else {
                            all_present = false;
                            break;
                        }
                    }
                    if !all_present {
                        continue;
                    }
                    let bits = remap_sym_expr(
                        &lower_nat_expr(*bitmap_bits, &entry.mono_entry.arena, sym_map)
                            .map_err(CompilationError::Lift)?,
                        val_map,
                    );
                    collect_sym_expr_params(&bits, &mut live_obligation_vals);
                    ObligationTemplate::SelectionCapacity {
                        span_names,
                        block_rows_name,
                        bitmap_bits: bits,
                    }
                }
                BindObligation::NicheEnumValid {
                    param,
                    valid_ranges,
                } => {
                    let Some(param_name) = resolve_param_name(*param) else {
                        continue;
                    };
                    let mut lowered_ranges = Vec::with_capacity(valid_ranges.len());
                    for (lo, hi) in valid_ranges {
                        let lo_e = remap_sym_expr(
                            &lower_nat_expr(*lo, &entry.mono_entry.arena, sym_map)
                                .map_err(CompilationError::Lift)?,
                            val_map,
                        );
                        let hi_e = remap_sym_expr(
                            &lower_nat_expr(*hi, &entry.mono_entry.arena, sym_map)
                                .map_err(CompilationError::Lift)?,
                            val_map,
                        );
                        collect_sym_expr_params(&lo_e, &mut live_obligation_vals);
                        collect_sym_expr_params(&hi_e, &mut live_obligation_vals);
                        lowered_ranges.push((lo_e, hi_e));
                    }
                    ObligationTemplate::NicheEnumValid {
                        param_name,
                        valid_ranges: lowered_ranges,
                    }
                }
            };
            obligations.push(template);
        }
    }

    let decoded_weight_fits_f16_buffers = collect_decoded_weight_fits_f16_buffers(
        region_name,
        &artifact,
        &kernels,
        &lowering_ctx.abi.tensor_ordinals,
    )?;
    let specialized_extent_bounds = collect_specialized_extent_bounds(&kernels);
    let scratch_tensor_layouts =
        collect_scratch_tensor_layouts(&lowered_ir.program.tensors, &lowering_ctx);
    let (mut proof_obligations, bind_requirements) = collect_normalized_manifest_obligations(
        region_name,
        &artifact,
        &kernels,
        &lowered_kernels,
        &specialized_extent_bounds,
        &ir_aux_planes,
        &lowered_ir.program.tensors,
        &tensor_params,
        &scratch_tensor_layouts,
    )?;

    collect_wire_obligations(
        &composed.program.dim_facts, &composed.proof_obligations, &mut proof_obligations,
    );

    if !lowered_ir.extent_bounds.is_empty() {
        let origin = format!("{region_name}::symbolic_arithmetic");
        let mut bound_inputs = HashSet::new();
        for (expr, cap) in &lowered_ir.extent_bounds {
            collect_sym_expr_params(expr, &mut bound_inputs);
            require_extent_bound(&mut proof_obligations, &origin, expr, u64::from(*cap));
        }
        // A high-bit U64 cannot be evaluated in the signed host shape domain.
        // Even ceil_div(x, 2) could hide the sign after a wrapping cast.
        for param in &lowered_ir.program.params {
            if let RegionParam::Scalar(v, DType::U64) = param {
                if bound_inputs.contains(v) {
                    require_extent_bound(
                        &mut proof_obligations, &origin, &SymExpr::Param(*v), i64::MAX as u64,
                    );
                }
            }
        }
    }

    let mut live_use_vals = live_obligation_vals;
    for sp in &scalar_params {
        if let DispatchScalarSource::Refined(_, bound) = &sp.source {
            collect_sym_expr_params(bound, &mut live_use_vals);
        }
    }
    for tp in &tensor_params {
        if let DispatchTensorSource::Result(result) = &tp.source {
            if let Some((_, bound)) = &result.refinement {
                collect_sym_expr_params(bound, &mut live_use_vals);
            }
            for extent in &tp.extents {
                collect_sym_expr_params(extent, &mut live_use_vals);
            }
        }
    }
    collect_proof_obligation_params(&proof_obligations, &mut live_use_vals);
    for scratch in &scratch_tensor_layouts {
        collect_sym_expr_params(&scratch.effective_byte_offset, &mut live_use_vals);
        collect_sym_expr_params(&scratch.byte_len, &mut live_use_vals);
        for stride in &scratch.strides {
            collect_sym_expr_params(stride, &mut live_use_vals);
        }
    }
    for (_, stmt) in &lowered_ir.program.body.stmts {
        seismic_loop_ir::analysis::collect_used_vals_in_stmt(stmt, &mut live_use_vals);
    }
    for launch in &launches {
        for action in &launch.ring_actions {
            collect_sym_expr_params(&action.record, &mut live_use_vals);
            collect_sym_expr_params(&action.epoch, &mut live_use_vals);
        }
        match &launch.grid {
            DispatchGrid::Direct(dims) => {
                for d in dims {
                    collect_sym_expr_params(d, &mut live_use_vals);
                }
            }
            DispatchGrid::Indirect { max_grid, .. } => {
                for d in max_grid {
                    collect_sym_expr_params(d, &mut live_use_vals);
                }
            }
        }
    }
    if let Some((_, ref ws_expr)) = scratch_workspace {
        collect_sym_expr_params(ws_expr, &mut live_use_vals);
    }
    for ded in &dedicated_scratch_buffers {
        collect_sym_expr_params(&ded.byte_size, &mut live_use_vals);
    }

    let mut elided_dim_vals = Vec::new();
    let mut inferred_dim_params = Vec::new();
    let mut explicit_dim_params = Vec::new();
    let mut manifest_explicit_dims = Vec::new();
    for (local_idx, entry) in lifted_entries.iter().enumerate() {
        let val_map = &composed.instances[local_idx].val_remap;
        let sym_map = &entry.lifted.symbols;
        for dim in &entry.mono_entry.schema.dimensions {
            if let Some(SymExpr::Param(orig_vid)) = sym_map.get(&dim.symbol) {
                let comp_vid = val_map[orig_vid];
                let param = DispatchDimParam {
                    name: names.scoped(entry_count, local_idx, &dim.name),
                    val_id: comp_vid,
                    specialized: composed.program.dim_facts.known_consts.get(&comp_vid).copied(),
                };
                if solvable_bound_vals.contains(&comp_vid) {
                    inferred_dim_params.push(param);
                    continue;
                }
                if elided_port_vals.contains(&comp_vid) && !live_use_vals.contains(&comp_vid) {
                    elided_dim_vals.push(comp_vid);
                } else {
                    let source = dim_extent_sources.get(&(local_idx, *orig_vid)).cloned()
                        .unwrap_or_else(|| DispatchDimSource::ExplicitArg {
                            local_idx,
                            orig_dim_name: dim.name.clone(),
                        });
                    manifest_explicit_dims.push(DispatchRegionDimBinding {
                        region_dim_name: param.name.clone(),
                        source,
                    });
                    explicit_dim_params.push(param);
                }
            }
        }
    }
    // Only the residual set lacks a declaration order. Preserve all
    // existing parameter occurrences and append these by stable value ID.
    let mut remaining: Vec<_> = elided_port_vals.into_iter().collect();
    remaining.sort_unstable_by_key(|vid| vid.0);
    for vid in remaining {
        if !solvable_bound_vals.contains(&vid)
            && !live_use_vals.contains(&vid)
            && !elided_dim_vals.contains(&vid)
        {
            elided_dim_vals.push(vid);
        }
    }

    let region_wiring_digest: [u8; 32] = {
        let mut h = Sha256::new();
        h.update(b"seismic-composed-region-wiring-v1\0");
        if let RegionImplementation::Authored(entry) = &implementation {
            entry.hash_into(&mut h);
            h.update(Sha256::digest(entry.program.source().as_bytes()));
        }
        h.update(composed.cache_key.structural_hash().to_le_bytes());
        h.update((composed.instances.len() as u64).to_le_bytes());
        for inst in &composed.instances {
            h.update((inst.local_idx as u64).to_le_bytes());
            h.update((inst.entry_name.len() as u64).to_le_bytes());
            h.update(inst.entry_name.as_bytes());
            h.update((inst.bindings_signature.len() as u64).to_le_bytes());
            h.update(inst.bindings_signature.as_bytes());
        }
        h.finalize().into()
    };
    let manifest = build_executable_manifest(
        &implementation,
        region_name,
        region_wiring_digest,
        per_entry_known_dims,
        &effective_options.precision,
        device_spec,
        &effective_options,
        &artifact,
        &kernels,
        &step_ops,
        &tensor_params,
        &scalar_params,
        &explicit_dim_params,
        &elided_dim_vals,
        &all_tensor_extents,
        &slab_rows_words,
        &param_words,
        direct_abi.buffer_count,
        direct_abi.word_count,
        scratch_workspace.as_ref(),
        &dedicated_scratch_buffers,
        lowering_ctx.abi.check_status_ordinal,
        &launches,
        proof_obligations,
        bind_requirements,
    )?;

    let region_bindings = DispatchRegionBindings {
        external_ports: manifest_external_ports,
        scalar_params: manifest_scalar_params,
        explicit_dims: manifest_explicit_dims,
    };
    let dispatch_layout = Arc::new(DispatchLayout {
        tensor_params,
        scalar_params,
        inferred_dim_params,
        domains,
        explicit_dim_params,
        elided_dim_vals,
        all_tensor_extents,
        slab_rows_words,
        param_words,
        buffer_count: direct_abi.buffer_count,
        word_count: direct_abi.word_count,
        checks: lowering_ctx.index.checks().clone(),
        check_status_ordinal: lowering_ctx.abi.check_status_ordinal,
        check_sites: lowering_ctx.index.source_stmts().iter().filter_map(|(&sid, stmt)| {
            let Stmt::Check { code, .. } = stmt else { return None };
            let origin = lowered_ir.origins.stmt_origin(sid)
                .expect("lowered check must have source provenance").origin;
            let source = composed.stmt_origin_map.get(&origin.stmt_id).copied().unwrap_or(origin);
            let span = lifted_entries[source.entry_instance.0 as usize].lifted.check_sites
                .get(&source.stmt_id).copied();
            Some((*code, (source, span)))
        }).collect(),
        scratch_workspace,
        dedicated_scratch_buffers,
        scratch_tensor_layouts,
        launches,
        step_ops,
        obligations,
        produced_obligations,
        decoded_weight_fits_f16_buffers,
        specialized_extent_bounds,
        region_bindings,
        manifest: Some(manifest),
    });

    let channel_abis: Vec<_> = composed
        .program
        .rings
        .iter()
        .map(|(id, decl)| (*id, decl.abi.clone()))
        .collect();

    Ok(CompiledRegion {
        precision: effective_options.precision,
        artifact, lowered_kernels, bind_obligations: merged_bind_obligations,
        protocol_graph, channel_abis, dispatch_layout,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use seismic_operand::device_spec::{
        DeviceCapabilities, HardExecutionLimits, OnChipHierarchySpec,
    };
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, StorageCapabilities,
        SubgroupContract, SubgroupOps,
    };
    use seismic_topology::{HostNode, PhysicalIdentity};

    #[test]
    fn region_slots_keep_repeated_channels_and_scalars_distinct() {
        let source = r#"
            struct Payload<dim M> { data: &[M] f32, }
            exact fn send<dim M, dim FLIGHT, dim LANES>(
                ring: &Ring<FLIGHT, LANES, Payload<M>>,
                slot: Index<FLIGHT>, lane: Index<LANES>, epoch: u64, enabled: bool,
            ) -> Option<Lease<Payload<M>, InFlight>> {
                if enabled { Some(ring.signal(slot, lane, epoch)) } else { None }
            }
            exact fn receive<dim M>(
                ticket: Option<Lease<Payload<M>, InFlight>>, out: &mut [M] f32,
            ) {
                if let Some(t) = ticket {
                    match t.await() {
                        Ready(r) => {
                            par for i in 0..M { out[i] = r.view().data[i]; }
                            r.retire();
                        }
                        TimedOut(d) => { d.drain_and_retire(); }
                        Cancelled(d) => { d.drain_and_retire(); }
                    }
                }
            }
        "#;
        let mut bindings = StagedBindings::default();
        let send = lift_computation_entry_for_region(
            source, "send", &bindings, &PrecisionContract::Exact,
        ).unwrap();
        bindings.optional_ports.insert("ticket".into(), true);
        let receive = lift_computation_entry_for_region(
            source, "receive", &bindings, &PrecisionContract::Exact,
        ).unwrap();
        let reserved = ["e0_ring", "e0_epoch", "e2_ticket", "__region_io_0"];
        let mut names = RegionSlotNames::new(reserved.map(str::to_owned).into_iter().collect());
        let mut seen = HashSet::new();
        for (local, entry) in [&send, &send, &receive, &receive].into_iter().enumerate() {
            let ports: Vec<_> = entry.lifted.param_tensors.values().map(|&local_tensor| {
                seismic_schedule::planning::EntryPortBinding {
                    local_tensor,
                    port_name: "out".into(),
                    target: seismic_schedule::planning::RegionPortTarget::External {
                        name: "e0_ring".into(),
                        is_mut: true,
                    },
                }
            }).collect();
            let slots = names.parameters(4, local, entry, &ports);
            for p in &entry.mono_entry.schema.parameters {
                if !p.present {
                    continue;
                }
                let name = &slots[&p.id];
                if matches!(p.kind, ParameterKind::View(_)) {
                    assert_eq!(name, "e0_ring");
                    continue;
                }
                assert!(!reserved.contains(&name.as_str()));
                assert!(seen.insert(name.clone()));
                if local % 2 == 1 {
                    assert_eq!(name, &format!("e{local}_{}", p.name));
                }
            }
        }
        assert_eq!(seen.len(), 12);
    }

    fn test_matrix_atom(
        m: u32,
        n: u32,
        k: u32,
        a: MatrixElem,
        b: MatrixElem,
        acc: MatrixElem,
    ) -> MatrixAtomSpec {
        MatrixAtomSpec::new_dense(
            m,
            n,
            k,
            a,
            b,
            acc,
            MatrixAtomScope::Subgroup,
            None,
            MatrixLayoutTransparency::ExplicitLaneMap,
        )
    }

    fn test_gpu_limits(max_smem: u32, max_grid_z: u32) -> HardExecutionLimits {
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: max_smem,
            max_static_smem_bytes_per_cta: max_smem,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65535, max_grid_z],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        }
    }

    fn test_hierarchy() -> OnChipHierarchySpec {
        OnChipHierarchySpec {
            memory_levels: Vec::new(),
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: Vec::new(),
        }
    }

    fn test_cuda_device_spec(sm_arch: u16) -> DeviceSpec {
        let mut matrix_atoms = vec![test_matrix_atom(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
        )];
        if sm_arch >= 80 {
            matrix_atoms.push(test_matrix_atom(
                16,
                8,
                16,
                MatrixElem::BF16,
                MatrixElem::BF16,
                MatrixElem::F32,
            ));
            matrix_atoms.push(test_matrix_atom(
                16,
                8,
                32,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
            ));
        }
        let caps = DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                push_constant_16bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                workgroup_8bit: true,
                buffer_device_address: true,
                descriptor_only_fallback: false,
                max_storage_buffer_range: u64::MAX,
                min_storage_buffer_offset_alignment: 16,
                native_shared_load_width_bytes: 16,
                device_coherent_memory: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                workgroup_int64_atomics: true,
                shader_fma_float16: true,
                shader_fma_float32: true,
                shader_fma_float64: true,
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        };
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([sm_arch as u8; 16]),
            caps,
            test_gpu_limits(96 * 1024, 65535),
            DialectVersionFloor::CudaPtx {
                sm_arch,
                ptx_major: if sm_arch >= 120 { 8 } else if sm_arch >= 80 { 7 } else { 6 },
                ptx_minor: if sm_arch >= 120 { 7 } else { 0 },
            },
            test_hierarchy(),
        )
        .expect("valid test CUDA DeviceSpec")
    }

    fn test_metal_device_spec(
        gpu_family: u32,
        has_bf16: bool,
        matrix_atoms: Vec<MatrixAtomSpec>,
    ) -> DeviceSpec {
        let filtered_atoms = if has_bf16 {
            matrix_atoms
        } else {
            matrix_atoms
                .into_iter()
                .filter(|s| {
                    s.a != MatrixElem::BF16 && s.b != MatrixElem::BF16 && s.acc != MatrixElem::BF16
                })
                .collect()
        };
        let caps = DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: filtered_atoms,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                push_constant_16bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                workgroup_8bit: true,
                buffer_device_address: true,
                descriptor_only_fallback: false,
                max_storage_buffer_range: u64::MAX,
                min_storage_buffer_offset_alignment: 16,
                native_shared_load_width_bytes: 16,
                device_coherent_memory: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                workgroup_int64_atomics: true,
                shader_fma_float16: true,
                shader_fma_float32: true,
                shader_fma_float64: false,
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        };
        let mut limits = test_gpu_limits(32 * 1024, u32::MAX);
        limits.max_grid_dim = [u32::MAX, u32::MAX, u32::MAX];
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([gpu_family as u8; 16]),
            caps,
            limits,
            DialectVersionFloor::MetalMsl {
                gpu_family,
                msl_major: 3,
                msl_minor: 2,
            },
            test_hierarchy(),
        )
        .expect("valid test Metal DeviceSpec")
    }

    fn test_vulkan_rdna3_device_spec(
        matrix_atoms: Vec<MatrixAtomSpec>,
        subgroup: SubgroupContract,
    ) -> DeviceSpec {
        let caps = DeviceCapabilities {
            subgroup,
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: matrix_atoms
                .into_iter()
                .map(|atom| MatrixAtomSpec {
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    ..atom
                })
                .collect(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                push_constant_16bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                workgroup_8bit: true,
                buffer_device_address: true,
                descriptor_only_fallback: false,
                max_storage_buffer_range: u64::MAX,
                min_storage_buffer_offset_alignment: 16,
                native_shared_load_width_bytes: 16,
                device_coherent_memory: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                workgroup_int64_atomics: true,
                shader_fma_float16: true,
                shader_fma_float32: true,
                shader_fma_float64: true,
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        };
        let mut limits = test_gpu_limits(65536, 65535);
        limits.max_grid_dim = [65535, 65535, 65535];
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xD3; 16]),
            caps,
            limits,
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            test_hierarchy(),
        )
        .expect("valid test Vulkan DeviceSpec")
    }

    fn test_baseline_cpu_device_spec(arch: CpuArchKind, simd_lanes: u32, label: &str) -> DeviceSpec {
        test_cpu_device_spec(arch, simd_lanes, label, DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            ..Default::default()
        })
    }

    fn test_cpu_device_spec(
        arch: CpuArchKind,
        simd_lanes: u32,
        label: &str,
        caps: DeviceCapabilities,
    ) -> DeviceSpec {
        // Preserve the requested ISA permissions, using the runtime's CPU
        // worker limits and residency model for every CPU fixture.
        let (_, _, limits, _, hierarchy) =
            crate::compile_bridge::x86_64_baseline_device_spec(None).into_parts();
        DeviceSpec::try_new(
            PhysicalIdentity::Host { machine: label.into() },
            caps,
            limits,
            DialectVersionFloor::CpuIsa { arch, simd_lanes },
            hierarchy,
        )
        .expect("valid CPU DeviceSpec")
    }

    #[test]
    fn cpu_standard_dense_projection() {
        use crate::execution::step_graph::builder::{plan_region_entries, RegionEntrySourceSpec};
        use seismic_lang::{program::ConstValue, registry::dense};
        let target = test_baseline_cpu_device_spec(CpuArchKind::X86_64, 16, "dense-zen4")
            .calibrate_fixture(|_| Ok(1.0)).unwrap();
        let precision = PrecisionContract::default_fidelity_margin();
        for (entry, hidden, features) in [
            ("dense_expand", 256, 1), ("dense_output", 1, 256),
            ("dense_expand", 128, 128), ("dense_output", 128, 128),
        ] {
            let mut b = StagedBindings::default();
            b.reprs.insert("A".into(), dense(DType::F16));
            b.known_dims.extend([("M", 2), ("O", 1), ("H", hidden), ("F", features)]
                .map(|(k, v)| (k.into(), v)));
            if entry == "dense_expand" {
                b.consts.insert("ACT".into(), ConstValue::EnumVariant {
                    enum_name: "GluActivation".into(), ordinal: 0,
                });
                b.reprs.extend(["NW", "GW", "UW"].map(|k| (k.into(), dense(DType::F16))));
                b.optional_ports.insert("norm".into(), true);
                b.optional_ports.extend(["gate_scale", "up_scale", "gate_bound", "up_bound"]
                    .map(|k| (k.into(), false)));
            } else {
                b.reprs.insert("DW".into(), dense(DType::F16));
                b.known_dims.extend(["SN", "IN"].map(|k| (k.into(), 1)));
                b.optional_ports.extend(["inject", "down_scale", "down_bound"].map(|k| (k.into(), false)));
            }
            let planned = plan_region_entries(&[RegionEntrySourceSpec {
                source: include_str!("../../../../engine/kernels/computations/feed_forward.seismic"),
                entry_name: entry.into(), bindings: b, precision: precision.clone(),
                port_wires: Vec::new(), barrier_flags: Default::default(), shared_input_key: None,
                parallel_domain: Default::default(), resource_estimate: Default::default(),
            }], RowRegime::Verify, 2, &target, &precision, &BTreeMap::new(), None).unwrap();
            planned.decision.authorize(&planned.winning_dag.id)
                .unwrap_or_else(|error| panic!("{entry} {hidden}x{features}: {error}"));
        }
    }

    #[test]
    fn cpu_standard_attention_projection() {
        use crate::execution::step_graph::builder::{plan_region_entries, RegionEntrySourceSpec};
        use seismic_lang::{program::ConstValue, registry::dense};
        let target = test_baseline_cpu_device_spec(CpuArchKind::X86_64, 16, "projection-zen4")
            .calibrate_fixture(|_| Ok(1.0)).unwrap();
        let mut bindings = StagedBindings::default();
        bindings.consts.insert("MODE".into(), ConstValue::EnumVariant {
            enum_name: "ProjectMode".into(), ordinal: 0,
        });
        for name in ["A", "NW", "Y", "IY", "QW", "GW", "KW", "VW", "IQW", "IKW"] {
            bindings.reprs.insert(name.into(), dense(DType::F16));
        }
        for port in ["query", "gate", "key", "value", "indexer_query", "indexer_key"] {
            let present = matches!(port, "query" | "key" | "value");
            bindings.optional_ports.insert(format!("{port}_weight"), present);
            bindings.optional_ports.insert(format!("{port}_out"), present);
            if !port.starts_with("indexer") {
                bindings.optional_ports.insert(format!("{port}_scale"), false);
                bindings.optional_ports.insert(format!("{port}_bound"), false);
            }
        }
        bindings.optional_ports.insert("input_norm".into(), true);
        let precision = PrecisionContract::default_fidelity_margin();
        for (width, query, key) in [(256, 1, 1), (128, 256, 64)] {
            bindings.known_dims.extend([("M", 1), ("D", width), ("Q", query), ("K", key),
                ("V", key), ("GR", 0), ("IQ", 0), ("IK", 0)].map(|(k, v)| (k.into(), v)));
            let planned = plan_region_entries(&[RegionEntrySourceSpec {
                source: include_str!("../../../../engine/kernels/computations/attention.seismic"),
                entry_name: "attention_project".into(), bindings: bindings.clone(), precision: precision.clone(),
                port_wires: Vec::new(), barrier_flags: Default::default(), shared_input_key: None,
                parallel_domain: Default::default(), resource_estimate: Default::default(),
            }], RowRegime::Decode, 1, &target, &precision, &BTreeMap::new(), None).unwrap();
            planned.decision.authorize(&planned.winning_dag.id)
                .unwrap_or_else(|error| panic!("width {width}: {error}"));
        }
    }

    #[test]
    fn cpu_readout_head_packet_coordinates() {
        use crate::execution::step_graph::builder::{plan_region_entries, RegionEntrySourceSpec};
        use seismic_lang::registry::dense;
        let target = test_baseline_cpu_device_spec(CpuArchKind::X86_64, 16, "readout-zen4")
            .calibrate_fixture(|_| Ok(1.0)).unwrap();
        let mut bindings = StagedBindings::default();
        for key in ["A", "NW", "OW"] {
            bindings.reprs.insert(key.into(), dense(DType::F16));
        }
        bindings.optional_ports.extend([("SOFTCAP", false), ("weight_scale", false), ("norm", true)]
            .map(|(name, value)| (name.to_owned(), value)));
        let source = include_str!("../../../../engine/kernels/computations/readout.seismic");
        for (regime, rows, vocab, width) in [
            (RowRegime::Decode, 1, 32, 64),
            (RowRegime::Verify, 2, 1, 256),
        ] {
            bindings.known_dims.extend([("M", rows), ("O", rows), ("V", vocab), ("D", width), ("PT", 1)]
                .map(|(name, n)| (name.to_owned(), n)));
            for precision in [PrecisionContract::Exact, PrecisionContract::default_fidelity_margin()] {
                let planned = plan_region_entries(&[RegionEntrySourceSpec {
                    source, entry_name: "readout_head_rows".into(), bindings: bindings.clone(), precision: precision.clone(),
                    port_wires: Vec::new(), barrier_flags: Default::default(), shared_input_key: None,
                    parallel_domain: Default::default(), resource_estimate: Default::default(),
                }], regime, rows, &target, &precision, &BTreeMap::new(), None).unwrap();
                planned.decision.authorize(&planned.winning_dag.id)
                    .unwrap_or_else(|error| panic!("{regime:?} {precision:?} {error}: {:?}", planned.winning_execution(0)
                        .launch_units.iter().map(|u| &u.launch_payload.physical_spec).collect::<Vec<_>>()));
            }
            // Decoder templates are selected before the token upload. A
            // publication barrier separates the row launch from the head.
            let singleton = |source: &'static str, name: &str, bindings| RegionEntrySourceSpec {
                source, entry_name: name.into(), bindings, precision: PrecisionContract::Exact,
                port_wires: Vec::new(), barrier_flags: seismic_schedule::planning::OpBarrierFlags {
                    has_cross_step_publish: true, ..Default::default()
                },
                shared_input_key: None, parallel_domain: Default::default(), resource_estimate: Default::default(),
            };
            let mut embed = StagedBindings::default();
            embed.consts.insert("NORMALIZE".into(), seismic_lang::program::ConstValue::Bool(false));
            embed.optional_ports.insert("directory".into(), false);
            embed.reprs.extend(["A", "EW"].map(|name| (name.to_owned(), dense(DType::F16))));
            embed.known_dims.extend([("M", rows), ("V", vocab), ("D", width), ("X", vocab)]
                .map(|(name, n)| (name.to_owned(), n)));
            let pair = plan_region_entries(&[
                singleton(include_str!("../../../../engine/kernels/computations/target.seismic"), "embedding_rows", embed),
                singleton(source, "readout_head_rows", bindings.clone()),
            ], regime, rows, &target, &PrecisionContract::Exact, &BTreeMap::new(), None).unwrap();
            pair.decision.authorize(&pair.winning_dag.id)
                .unwrap_or_else(|error| panic!("{regime:?} template: {error}"));
            assert!(pair.winning_cost.predicted_us().is_err());
            let compiled = compile_for_device_with_regime(
                source, "readout_head_rows", &bindings, PrecisionContract::Exact, target.spec(), regime,
            ).unwrap();
            assert!(!compiled.lowered_kernels().is_empty());
        }
    }

    #[test]
    fn cpu_guarded_embedding_preserves_the_row_launch() {
        use crate::execution::step_graph::builder::{plan_region_entries, RegionEntrySourceSpec};
        use seismic_lang::{program::ConstValue, registry::dense};

        let target = test_baseline_cpu_device_spec(CpuArchKind::Aarch64, 4, "embedding-qualification")
            .calibrate_fixture(|_| Ok(1.0)).unwrap();
        let mut bindings = StagedBindings::default();
        bindings.consts.insert("NORMALIZE".into(), ConstValue::Bool(false));
        bindings.optional_ports.insert("directory".into(), false);
        bindings.known_dims.extend([("M", 2), ("V", 1), ("D", 256), ("X", 1)]
            .map(|(name, n)| (name.to_owned(), n)));
        let source = include_str!("../../../../engine/kernels/computations/target.seismic");
        let plan = |bindings, precision: &PrecisionContract| plan_region_entries(&[RegionEntrySourceSpec {
            source, entry_name: "embedding_rows".into(), bindings, precision: precision.clone(),
            port_wires: Vec::new(), barrier_flags: Default::default(), shared_input_key: None,
            parallel_domain: Default::default(), resource_estimate: Default::default(),
        }], RowRegime::Verify, 2, &target, precision, &BTreeMap::new(), None).unwrap();
        use seismic_schedule::planner::{DecisionOutcome, MissingServiceRates};
        // The widened zero store requires a native-width row launch for
        // both types. A narrower conversion cannot issue independently.
        for (ty, bytes) in [(DType::F16, 2u64), (DType::F32, 4)] {
            bindings.reprs.insert("A".into(), dense(ty));
            bindings.reprs.insert("EW".into(), dense(ty));
            let unknown = plan(bindings.clone(), &PrecisionContract::Exact);
            let execution = unknown.winning_execution(0);
            assert!(execution.launch_units.iter().all(|unit|
                unit.launch_payload.physical_spec.instruction_demand.unresolved == MissingServiceRates::GUARDED_WORK));
            assert!(unknown.winning_cost.predicted_us().is_err());
            let DecisionOutcome::Bounded { lower_us, upper_us, rival_lower_us, .. } = unknown.decision.outcome() else {
                panic!("unobserved population {ty:?}: {:?}", unknown.decision);
            };
            assert!(lower_us < upper_us && upper_us < rival_lower_us);
            unknown.decision.authorize(&unknown.winning_dag.id).unwrap();
            let bounds = *lower_us..=*upper_us;
            for precision in [PrecisionContract::Exact, PrecisionContract::default_fidelity_margin()] {
                for present in 0..=2 {
                    let mut observed = bindings.clone();
                    observed.present_indices.insert("tokens".into(), present);
                    let planned = plan(observed, &precision);
                    planned.decision.authorize(&planned.winning_dag.id)
                        .unwrap_or_else(|error| panic!("{ty:?} {precision:?} present={present} {error}"));
                    let time = planned.winning_cost.predicted_us().unwrap();
                    if precision.is_exact() {
                        assert!(bounds.contains(&time), "{present}: {time}");
                    }
                    // Each row consumes a selector and writes both outputs.
                    // Each hit reads a table row and writes/reads F32 scratch.
                    let traffic: u64 = planned.winning_execution(0).launch_units.iter()
                        .map(|launch| launch.launch_payload.physical_spec.global_bytes).sum();
                    assert_eq!(traffic, 8 + (2 * (bytes + 4) + (bytes + 8) * present) * 256);
                }
            }
        }
    }

    #[test]
    fn entry_contract_selection_matches_the_same_staged_cpu_request() {
        use crate::execution::step_graph::builder::{plan_region_entries, RegionEntrySourceSpec};
        use seismic_lang::registry::dense;

        // A synthetic service census isolates missing work from an absent
        // machine calibration. No device is opened or kernel issued here.
        let target = test_baseline_cpu_device_spec(CpuArchKind::X86_64, 16, "shape-projection")
            .calibrate_fixture(|_| Ok(1.0)).unwrap();
        let check = |source: &'static str, name: &str, reprs: &[(&str, DType)],
                     shapes: &[(&str, &[u64])], dims: &[(&str, u32)]| {
            let mut bindings = StagedBindings::default();
            bindings.reprs.extend(reprs.iter().map(|&(k, ty)| (k.to_owned(), dense(ty))));
            let contract = EntryContract::new(source, name, &bindings, &PrecisionContract::Exact).unwrap();
            let projected = contract.resolve_shapes(shapes, &[]).unwrap();
            bindings.known_dims.extend(dims.iter().map(|&(d, n)| (d.to_owned(), n)));
            assert_eq!(projected.stable_digest(), bindings.stable_digest());
            let rows = bindings.known_dims.get("M").copied().unwrap_or(1);
            let plan = |bindings| plan_region_entries(&[RegionEntrySourceSpec {
                source, entry_name: name.into(), bindings, precision: PrecisionContract::Exact,
                port_wires: Vec::new(), barrier_flags: Default::default(), shared_input_key: None,
                parallel_domain: Default::default(), resource_estimate: Default::default(),
            }], RowRegime::General, rows, &target, &PrecisionContract::Exact, &BTreeMap::new(), None).unwrap();
            let dynamic = plan(projected);
            let staged = plan(bindings);
            assert_eq!(dynamic.winning_cost, staged.winning_cost);
            assert_eq!(dynamic.decision, staged.decision);
            assert_eq!(dynamic.plan.unresolved, staged.plan.unresolved);
            dynamic.decision.authorize(&dynamic.winning_dag.id)
                .unwrap_or_else(|error| panic!("{name} {dims:?} failed authorization: {error:?}"));
        };
        check(
            include_str!("../../../../engine/kernels/computations/import.seismic"),
            "import_dense", &[("E", DType::F16), ("U", DType::BF16)],
            &[("source", &[1, 1, 1]), ("destination", &[1, 1, 1])],
            &[("B", 1), ("N", 1), ("K", 1)],
        );
        check(
            include_str!("../../../../engine/kernels/computations/residual.seismic"),
            "post_norm_residual", &[("NW", DType::F32)],
            &[("residual", &[3, 8]), ("projected", &[2, 8]), ("norm", &[8]),
              ("out_rows", &[2]), ("out", &[2, 8])],
            &[("M", 3), ("O", 2), ("D", 8)],
        );
    }

    fn mixed_math_policy() -> PrecisionContract {
        use seismic_lang::precision::{ObservableTarget, PrecisionBound};
        PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            vec![(ObservableTarget::MutableParam(1), vec![PrecisionBound::Exact])],
        ).unwrap()
    }

    #[test]
    fn mixed_arithmetic_follows_sliced_producers_instead_of_the_region_default() {
        let source = r#"
fn separate(x: &[4] f32, a: &mut [4] f32, b: &mut [4] f32) {
    par for i in 0..4 { a[i] = exp(x[i]); }
    par for j in 0..4 { b[j] = exp(x[j]); }
}
"#;
        let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
        let mono = monomorphize_entry(
            &checked, "separate", StagedBindings::default(), mixed_math_policy(),
        ).unwrap();
        let computation = lift_monomorphized_entry(&mono).unwrap().program;
        let lowered = seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir_with_meta(
            &computation,
        ).unwrap();
        let stmts = &lowered.program.body.stmts;
        assert_eq!(stmts.len(), 2);
        let plan = LoweringPlan::default();
        let projection = |slice| launch_arithmetic(&computation, &lowered.origins, &plan, slice)
            .unwrap().exact_math;
        assert!(projection(&stmts[..1]));
        assert!(!projection(&stmts[1..]));
        assert!(projection(stmts.as_slice()));
        let mut lost = lowered.origins;
        lost.stmt_origins.clear();
        assert!(matches!(
            launch_arithmetic(&computation, &lost, &plan, stmts),
            Err(LaunchRealizationError::Invariant(_)),
        ));
    }

    #[test]
    fn mixed_precision_controls_expression_lowering_and_device_compiler_flags() {
        let source = r#"
fn sensitive(x: &[4] f32, y: &mut [4] f32) {
    par for i in 0..4 { y[i] = exp(x[i]) + rsqrt(x[i]); }
}
"#;
        let compile = |target: &DeviceSpec, policy| {
            let options = ScheduleProgramOptions::for_device(target).with_precision(policy);
            compile_cached_entry(
                source, "sensitive", &StagedBindings::default(),
                PrecisionContract::default_fidelity_margin(), target, &options,
                Arc::new(ValidatedIndexCache::new()),
            ).unwrap()
        };
        let cuda = test_cuda_device_spec(86);
        let exact = compile(&cuda, mixed_math_policy());
        let relaxed = compile(&cuda, PrecisionContract::default_fidelity_margin());
        let [strict] = exact.lowered_kernels() else { panic!("one CUDA map expected") };
        let [fast] = relaxed.lowered_kernels() else { panic!("one CUDA map expected") };
        assert!(strict.disable_fmad);
        assert!(!fast.disable_fmad);
        for instruction in ["ex2.approx", "rsqrt.approx"] {
            assert!(!strict.source.text.contains(instruction), "{instruction}");
            assert!(fast.source.text.contains(instruction), "{instruction}");
        }
        assert_ne!(strict.source_digest, fast.source_digest);
        let metal = test_metal_device_spec(9, true, vec![]);
        let exact = compile(&metal, mixed_math_policy());
        let [strict] = exact.lowered_kernels() else { panic!("one Metal map expected") };
        assert!(strict.require_safe_math);
    }

    #[test]
    fn baseline_cpu_avx2_and_neon_without_dots_compile_preserving_arch_identity() {
        let source = r#"
fn add_one<dim M>(
    x: &[M] f32,
    y: &mut [M] f32,
) {
    par for i in 0..M {
        y[i] = x[i] + 1.0;
    }
}
"#;
        // 1. x86-64 AVX2 without VNNI/packed_dots/matrix_atoms: MUST succeed via production entry
        //    point, preserve x86_64 arch identity (never emit ARM NEON), and reject dot ops on emitter.
        let avx2_spec = test_baseline_cpu_device_spec(CpuArchKind::X86_64, 8, "x86_64-avx2-nodot");
        validate_device_spec_floor(&avx2_spec)
            .expect("baseline x86_64 AVX2 without packed_dots must be accepted");
        let avx2_target = seismic_codegen::cpu::CpuTarget::from_device_spec(&avx2_spec)
            .expect("CpuTarget::from_device_spec must accept x86_64 AVX2");
        assert_eq!(avx2_target.arch, CpuArchKind::X86_64);
        assert_eq!(avx2_target.simd_lanes, 8);
        assert!(avx2_target.packed_dots.is_empty());
        assert!(avx2_target.matrix_atoms.is_empty());
        assert!(
            !avx2_target.isa.is_aarch64(),
            "x86_64 AVX2 without VNNI must never fall back to ArmNeonSdot"
        );
        // Dot instruction fails closed per-candidate/emitter when packed_dots is empty.
        let avx2_dot = avx2_target.select_packed_dot_lowering(
            seismic_operand::recipe::PackedDotSignMode::SignedSigned,
            seismic_codegen::cpu::Int8ValueBounds::S8,
            seismic_codegen::cpu::Int8ValueBounds::S8,
            seismic_codegen::cpu::PackedDotOverflowPolicy::FailClosed,
        );
        assert!(
            avx2_dot.is_err(),
            "x86_64 AVX2 without packed_dots must reject hardware dp4a per candidate"
        );

        let avx2_opts = ScheduleProgramOptions::for_device(&avx2_spec)
            .with_precision(PrecisionContract::Exact);
        let avx2_prepared = compile_cached_entry(
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            &avx2_spec,
            &avx2_opts,
            Arc::new(ValidatedIndexCache::new()),
        )
        .expect("x86_64 AVX2 without packed_dots must compile add_one via production entry point");
        assert!(
            !avx2_prepared.lowered_kernels().is_empty(),
            "x86_64 AVX2 must emit lowered CPU kernel source"
        );
        for src in avx2_prepared.lowered_kernels() {
            assert!(
                !src.source.text.contains("aarch64") && !src.source.text.contains("sdot "),
                "x86_64 AVX2 lowered source must preserve x86_64 arch identity, got:\n{}",
                src.source.text
            );
            assert!(
                src.cpu_c_source.is_some(),
                "x86_64 AVX2 must emit native C source"
            );
        }

        // 2. x86-64-v2 (128-bit SSE, 4 lanes, no packed_dots): MUST also succeed.
        let x86_v2_spec = test_baseline_cpu_device_spec(CpuArchKind::X86_64, 4, "x86_64-v2");
        validate_device_spec_floor(&x86_v2_spec)
            .expect("baseline x86-64-without packed_dots must be accepted");

        // 3. AArch64 NEON without SDOT/SME2: MUST succeed via production entry point and preserve
        //    AArch64 arch identity (never emit x86), while rejecting dot ops per candidate.
        let neon_spec =
            test_baseline_cpu_device_spec(CpuArchKind::Aarch64, 4, "aarch64-neon-nodot");
        validate_device_spec_floor(&neon_spec)
            .expect("baseline AArch64 NEON without SDOT must be accepted");
        let neon_target = seismic_codegen::cpu::CpuTarget::from_device_spec(&neon_spec)
            .expect("CpuTarget::from_device_spec must accept AArch64 NEON without SDOT");
        assert_eq!(neon_target.arch, CpuArchKind::Aarch64);
        assert_eq!(neon_target.simd_lanes, 4);
        assert!(neon_target.packed_dots.is_empty());
        assert!(neon_target.matrix_atoms.is_empty());
        assert!(neon_target.isa.is_aarch64());
        assert!(
            neon_target
                .select_packed_dot_lowering(
                    seismic_operand::recipe::PackedDotSignMode::SignedSigned,
                    seismic_codegen::cpu::Int8ValueBounds::S8,
                    seismic_codegen::cpu::Int8ValueBounds::S8,
                    seismic_codegen::cpu::PackedDotOverflowPolicy::FailClosed,
                )
                .is_err(),
            "AArch64 NEON without SDOT must reject hardware sdot per candidate"
        );
        let neon_opts = ScheduleProgramOptions::for_device(&neon_spec)
            .with_precision(PrecisionContract::Exact);
        let neon_prepared = compile_cached_entry(
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            &neon_spec,
            &neon_opts,
            Arc::new(ValidatedIndexCache::new()),
        )
        .expect("AArch64 NEON without SDOT must compile add_one via production entry point");
        assert!(!neon_prepared.lowered_kernels().is_empty());
        for src in neon_prepared.lowered_kernels() {
            assert!(
                !src.source.text.contains("zmm") && !src.source.text.contains("vpdpbusd"),
                "AArch64 NEON lowered source must preserve AArch64 arch identity, got:\n{}",
                src.source.text
            );
            assert!(
                src.cpu_c_source.is_some(),
                "AArch64 NEON must emit native C source"
            );
        }

        // 4. Unsupported CPU arch (Riscv64) still fails closed.
        let riscv_spec = test_baseline_cpu_device_spec(CpuArchKind::Riscv64, 4, "riscv64");
        assert!(matches!(
            validate_device_spec_floor(&riscv_spec),
            Err(CompilationError::UnsupportedTarget {
                backend: BackendName::Cpu,
                ..
            })
        ));
    }

    #[test]
    fn rejects_mismatched_backend_and_unsupported_gpu_targets() {
        // sm_70 (Volta) is the locked CUDA semantic floor and MUST be accepted.
        let sm70_spec = test_cuda_device_spec(70);
        assert!(
            validate_device_spec_floor(&sm70_spec).is_ok(),
            "CUDA sm_70 (Volta semantic floor) must be accepted"
        );

        // sm_61 (Pascal) is below the locked sm_70 floor and MUST be rejected.
        let sm61_spec = test_cuda_device_spec(61);
        assert!(matches!(
            validate_device_spec_floor(&sm61_spec),
            Err(CompilationError::UnsupportedTarget {
                backend: BackendName::Cuda,
                ..
            })
        ));

        let vk_bad_sg = test_vulkan_rdna3_device_spec(Vec::new(), SubgroupContract::GuaranteedFixed(0));
        assert!(matches!(
            validate_device_spec_floor(&vk_bad_sg),
            Err(CompilationError::UnsupportedTarget {
                backend: BackendName::Vulkan,
                ..
            })
        ));
    }

    #[test]
    fn two_compiled_artifacts_share_one_device_scoped_validated_index_cache() {
        let device_spec = test_cuda_device_spec(120);
        let shared_cache = Arc::new(ValidatedIndexCache::new());
        let options = ScheduleProgramOptions::for_device(&device_spec)
            .with_precision(PrecisionContract::Exact);

        let source = r#"
fn add_one<dim M>(
    x: &[M] f32,
    out: &mut [M] f32,
) {
    par for i in 0..M {
        out[i] = x[i] + 1.0f32;
    }
}
"#;
        let k1 = compile_cached_entry(
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            &device_spec,
            &options,
            Arc::clone(&shared_cache),
        )
        .expect("compile k1");
        let k2 = compile_cached_entry(
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            &device_spec,
            &options,
            Arc::clone(&shared_cache),
        )
        .expect("compile k2");

        assert!(Arc::ptr_eq(k1.index_cache(), &shared_cache));
        assert!(Arc::ptr_eq(k1.index_cache(), k2.index_cache()));
        assert!(!k1.lowered_kernels().is_empty());
        assert!(k1.lowered_kernels()[0].source.text.contains(".entry"));
    }

    #[test]
    fn concrete_dense_expand_bf16_and_q4k_with_norm_completes_without_coupled_explosion() {
        use seismic_lang::program::ConstValue;
        use seismic_lang::registry::representation;
        use std::time::Instant;

        const FEED_FORWARD_SRC: &str =
            include_str!("../../../../engine/kernels/computations/feed_forward.seismic");

        let precision = PrecisionContract::default_fidelity_margin();
        let sm120 = test_cuda_device_spec(120);
        let apple10 = test_metal_device_spec(
            10,
            true,
            vec![
                test_matrix_atom(
                    8,
                    8,
                    8,
                    MatrixElem::F16,
                    MatrixElem::F16,
                    MatrixElem::F32,
                ),
                test_matrix_atom(
                    8,
                    8,
                    8,
                    MatrixElem::BF16,
                    MatrixElem::BF16,
                    MatrixElem::F32,
                ),
            ],
        );

        for (target_name, device_spec) in [("cuda_sm120", &sm120), ("metal_apple10", &apple10)] {
            for weight_repr in ["bf16", "q4k"] {
                for (rows, regime) in [(1u32, RowRegime::Decode), (512u32, RowRegime::Prefill)] {
                    let mut spec = StagedBindings::default();
                    spec.consts.insert(
                        "ACT".to_owned(),
                        ConstValue::EnumVariant {
                            enum_name: "GluActivation".to_owned(),
                            ordinal: 0, // Silu
                        },
                    );
                    spec.optional_ports.insert("GLU_LIMIT".to_owned(), false);
                    spec.reprs.insert("A".to_owned(), representation("bf16").expect("bf16 repr"));
                    spec.reprs.insert("NW".to_owned(), representation("f32").expect("f32 repr"));
                    let w_id = representation(weight_repr).expect("weight repr");
                    spec.reprs.insert("GW".to_owned(), w_id);
                    spec.reprs.insert("UW".to_owned(), w_id);
                    spec.optional_ports.insert("norm".to_owned(), true);
                    spec.optional_ports.insert("gate_scale".to_owned(), false);
                    spec.optional_ports.insert("up_scale".to_owned(), false);
                    spec.optional_ports.insert("gate_bound".to_owned(), false);
                    spec.optional_ports.insert("up_bound".to_owned(), false);
                    spec.known_dims.insert("M".to_owned(), rows);
                    spec.known_dims.insert("O".to_owned(), rows);
                    spec.known_dims.insert("H".to_owned(), 4096);
                    spec.known_dims.insert("F".to_owned(), 16384);

                    let t0 = Instant::now();
                    let compiled = compile_for_device_with_regime(
                        FEED_FORWARD_SRC,
                        "dense_expand",
                        &spec,
                        precision.clone(),
                        device_spec,
                        regime,
                    )
                    .unwrap_or_else(|e| {
                        panic!("{target_name} {weight_repr} rows={rows} failed: {e}")
                    });
                    let dt = t0.elapsed();
                    eprintln!(
                        "[dense_expand concrete] {target_name} {weight_repr} rows={rows}: {:.2}ms ({} launches)",
                        dt.as_secs_f64() * 1e3,
                        compiled.lowered_kernels().len()
                    );
                    assert!(
                        !compiled.lowered_kernels().is_empty(),
                        "{target_name} {weight_repr} rows={rows} must emit kernels"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_expand_prefill_selects_matrix_unit_mma_and_decode_selects_streaming_vector() {
        use seismic_lang::registry::representation;
        use seismic_lang::program::ConstValue;

        const FEED_FORWARD_SRC: &str =
            include_str!("../../../../engine/kernels/computations/feed_forward.seismic");

        let make_spec = |weight_repr: &str| {
            let mut spec = StagedBindings::default();
            spec.consts.insert(
                "ACT".to_owned(),
                ConstValue::EnumVariant {
                    enum_name: "GluActivation".to_owned(),
                    ordinal: 0, // Silu
                },
            );
            spec.optional_ports.insert("GLU_LIMIT".to_owned(), false);
            spec.reprs.insert(
                "A".to_owned(),
                representation("f16").expect("f16 repr"),
            );
            spec.reprs.insert(
                "NW".to_owned(),
                representation("f32").expect("f32 repr"),
            );
            let w_id = representation(weight_repr).expect("weight repr");
            spec.reprs.insert("GW".to_owned(), w_id);
            spec.reprs.insert("UW".to_owned(), w_id);
            spec.optional_ports.insert("norm".to_owned(), true);
            spec.optional_ports.insert("gate_scale".to_owned(), false);
            spec.optional_ports.insert("up_scale".to_owned(), false);
            spec.optional_ports.insert("gate_bound".to_owned(), false);
            spec.optional_ports.insert("up_bound".to_owned(), false);
            spec
        };

        let precision = PrecisionContract::default_fidelity_margin();

        // 1. CUDA sm_120 (RTX 5090 / Blackwell) and sm_86 (Ampere)
        for (sm_arch, label) in [(120u16, "sm_120"), (86u16, "sm_86")] {
            let device_spec = test_cuda_device_spec(sm_arch);
            for weight_repr in ["q4k", "q8g32s"] {
                let spec = make_spec(weight_repr);
                let prefill = compile_for_device_with_regime(
                    FEED_FORWARD_SRC,
                    "dense_expand",
                    &spec,
                    precision.clone(),
                    &device_spec,
                    RowRegime::Prefill,
                )
                .unwrap_or_else(|e| panic!("CUDA {label} {weight_repr} prefill compile failed: {e}"));
                let prefill_has_mma = prefill
                    .lowered_kernels()
                    .iter()
                    .any(|k| k.source.text.contains("mma.sync"));
                assert!(
                    prefill_has_mma,
                    "CUDA {label} {weight_repr} RowRegime::Prefill must select Tensor Core MMA (`mma.sync`)"
                );

                let decode = compile_for_device_with_regime(
                    FEED_FORWARD_SRC,
                    "dense_expand",
                    &spec,
                    precision.clone(),
                    &device_spec,
                    RowRegime::Decode,
                )
                .unwrap_or_else(|e| panic!("CUDA {label} {weight_repr} decode compile failed: {e}"));
                let decode_has_mma = decode
                    .lowered_kernels()
                    .iter()
                    .any(|k| k.source.text.contains("mma.sync"));
                assert!(
                    !decode_has_mma,
                    "CUDA {label} {weight_repr} RowRegime::Decode must select StreamingVector (not `mma.sync`)"
                );
            }
        }

        // Verify ZERO non-unit-grid launches lack `%ctaid.` on CUDA sm_86 prefill
        // (regression guard against ControlOrScalar `ctaid=0, tid=1` serialization hang).
        {
            let sm86 = test_cuda_device_spec(86);
            let spec = make_spec("q8g32s");
            let prefill = compile_for_device_with_regime(
                FEED_FORWARD_SRC,
                "dense_expand",
                &spec,
                precision.clone(),
                &sm86,
                RowRegime::Prefill,
            )
            .expect("CUDA sm_86 q8g32s dense_expand prefill");
            let mut mma_launches = 0usize;
            for (idx, (node, lowered_k)) in prefill
                .artifact()
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    seismic_schedule::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .zip(prefill.lowered_kernels().iter())
                .enumerate()
            {
                let is_unit = matches!(
                    node.grid(),
                    DispatchGrid::Direct([gx, gy, gz])
                        if gx.simplify() == SymExpr::Const(1)
                            && gy.simplify() == SymExpr::Const(1)
                            && gz.simplify() == SymExpr::Const(1)
                );
                let has_ctaid = lowered_k.source.text.contains("%ctaid.");
                if lowered_k.source.text.contains("mma.sync") {
                    mma_launches += 1;
                }
                assert!(
                    is_unit || has_ctaid,
                    "dense_expand prefill launch[{idx}] has non-unit grid {:?} but emitted ZERO `%ctaid.` in PTX!",
                    node.grid()
                );
            }
            assert!(
                mma_launches >= 1,
                "dense_expand prefill must emit hardware `mma.sync` on gate+up contractions"
            );
        }

        // 2. Metal 3.2 (Apple8 / M2 Pro): probe-proven BF16 MMA is preserved on Apple8
        //    (hardware-proven 1.7x faster than F32 MMA on M2 Pro), while devices whose probe
        //    rejected BF16 (`has_bf16: false`) still strip BF16 MMA tuples.
        let apple8_atoms = vec![
            test_matrix_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
            test_matrix_atom(8, 8, 8, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
            test_matrix_atom(8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32),
        ];
        let metal_spec = test_metal_device_spec(8, true, apple8_atoms.clone());
        assert!(
            metal_spec
                .capabilities()
                .matrix_atoms
                .iter()
                .any(|s| s.a == MatrixElem::BF16
                    && s.b == MatrixElem::BF16
                    && s.acc == MatrixElem::F32),
            "Apple8 must keep probe-proven BF16 MMA tuples: {:?}",
            metal_spec.capabilities().matrix_atoms
        );
        let no_bf16_spec = test_metal_device_spec(8, false, apple8_atoms.clone());
        assert!(
            !no_bf16_spec
                .capabilities()
                .matrix_atoms
                .iter()
                .any(|s| s.a == MatrixElem::BF16
                    || s.b == MatrixElem::BF16
                    || s.acc == MatrixElem::BF16),
            "Metal device with has_bf16=false must strip BF16 MMA tuples: {:?}",
            no_bf16_spec.capabilities().matrix_atoms
        );
        for weight_repr in ["q4k", "q8g32s"] {
            let spec = make_spec(weight_repr);
            let prefill = compile_for_device_with_regime(
                FEED_FORWARD_SRC,
                "dense_expand",
                &spec,
                precision.clone(),
                &metal_spec,
                RowRegime::Prefill,
            )
            .unwrap_or_else(|e| panic!("Metal Apple8 {weight_repr} prefill compile failed: {e}"));
            let prefill_has_mma = prefill
                .lowered_kernels()
                .iter()
                .any(|k| k.source.text.contains("simdgroup_multiply_accumulate"));
            assert!(
                prefill_has_mma,
                "Metal Apple8 {weight_repr} RowRegime::Prefill must select native MatrixUnit (`simdgroup_multiply_accumulate`)"
            );
            if weight_repr == "q8g32s" {
                let prefill_has_half_mma = prefill
                    .lowered_kernels()
                    .iter()
                    .any(|k| k.source.text.contains("simdgroup_matrix<half, 8, 8>"));
                assert!(
                    prefill_has_half_mma,
                    "Metal Apple8 q8g32s (A=f16) RowRegime::Prefill must align to native 8x8x8 F16 MMA (`simdgroup_matrix<half, 8, 8>`)"
                );
            }

            let decode = compile_for_device_with_regime(
                FEED_FORWARD_SRC,
                "dense_expand",
                &spec,
                precision.clone(),
                &metal_spec,
                RowRegime::Decode,
            )
            .unwrap_or_else(|e| panic!("Metal Apple8 {weight_repr} decode compile failed: {e}"));
            let decode_has_mma = decode
                .lowered_kernels()
                .iter()
                .any(|k| k.source.text.contains("simdgroup_multiply_accumulate"));
            assert!(
                !decode_has_mma,
                "Metal Apple8 {weight_repr} RowRegime::Decode must select StreamingVector (not `simdgroup_multiply_accumulate`)"
            );
        }

        // 3. Metal Apple9 (M3+): native hardware BF16 MMA remains enabled for `q8g32s`.
        let apple9_spec = test_metal_device_spec(9, true, apple8_atoms);
        let apple9_prefill = compile_for_device_with_regime(
            FEED_FORWARD_SRC,
            "dense_expand",
            &make_spec("q8g32s"),
            precision.clone(),
            &apple9_spec,
            RowRegime::Prefill,
        )
        .expect("Metal Apple9 q8g32s dense_expand prefill compile");
        assert!(
            apple9_prefill
                .lowered_kernels()
                .iter()
                .any(|k| k.source.text.contains("simdgroup_multiply_accumulate")
                    && k.source.text.contains("simdgroup_matrix<half, 8, 8>")),
            "Metal Apple9 q8g32s (A=f16) dense_expand prefill must align to native 8x8x8 F16 MMA"
        );
    }

    #[test]
    fn project_rows_prefill_selects_matrix_unit_across_metal_cuda_vulkan_and_cpu_parity() {
        use seismic_lang::registry::representation;
        use seismic_schedule::{DispatchGrid, StepNode};

        const DENSE_SRC: &str =
            include_str!("../../../../engine/kernels/computations/dense.seismic");

        let make_spec = |weight_repr: &str, has_scale: bool| {
            let mut spec = StagedBindings::default();
            spec.reprs
                .insert("A".to_owned(), representation("f16").expect("f16 repr"));
            spec.reprs.insert(
                "W".to_owned(),
                representation(weight_repr).expect("weight repr"),
            );
            spec.reprs
                .insert("Y".to_owned(), representation("f32").expect("f32 repr"));
            spec.optional_ports
                .insert("weight_scale".to_owned(), has_scale);
            spec.optional_ports
                .insert("weight_bound".to_owned(), false);
            spec
        };

        let precision = PrecisionContract::default_fidelity_margin();

        // 1. Metal 3.2 (Apple8 / M2 Pro): `q8g32s` prefill MUST select probe-proven
        //    `8x8x8` MatrixUnit (`simdgroup_multiply_accumulate`) with 2D MMA tiling
        //    + parallel G on grid.z, both with and without `weight_scale`, while Decode stays non-MMA.
        let expected_f16_atom =
            test_matrix_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
        let apple8_atoms = vec![
            expected_f16_atom.clone(),
            test_matrix_atom(8, 8, 8, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
            test_matrix_atom(8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32),
        ];
        let metal_spec = test_metal_device_spec(8, true, apple8_atoms.clone());
        for has_scale in [false, true] {
            let spec = make_spec("q8g32s", has_scale);
            let prefill = compile_for_device_with_regime(
                DENSE_SRC,
                "project_rows",
                &spec,
                precision.clone(),
                &metal_spec,
                RowRegime::Prefill,
            )
            .unwrap_or_else(|e| {
                panic!("Metal Apple8 project_rows (scale={has_scale}) prefill failed: {e}")
            });
            let k0 = prefill
                .artifact()
                .step_graph()
                .nodes()
                .iter()
                .find_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .expect("project_rows kernel node");
            assert!(
                k0.tile_pipeline().is_some(),
                "Metal Apple8 project_rows (scale={has_scale}) must attach TilePipelineSpec, got grid={:?} nodes={:?}",
                k0.grid(),
                k0.graph().nodes.iter().map(|n| &n.kind).collect::<Vec<_>>()
            );
            assert!(
                matches!(k0.grid(), DispatchGrid::Direct([_, _, _])),
                "Metal Apple8 project_rows must use Direct 3D [ceil(N/tn), ceil(M/tm), G] grid, got {:?}",
                k0.grid()
            );
            let expected_b3 = Some(seismic_schedule::BatchedRank3ContractLayout {
                batch_axis: seismic_loop_ir::AxisId(1),
                a_group_axis: 1,
                b_group_axis: 0,
                c_group_axis: 1,
                b_group_expr: None,
                cta_guards: Vec::new(),
            });
            assert_eq!(
                k0.graph().nodes.iter().find_map(ScheduledNode::contraction_map)
                    .and_then(|cm| cm.batched_rank3.clone()),
                expected_b3,
                "Metal Apple8 project_rows (scale={has_scale}) must carry verified BatchedRank3ContractLayout"
            );
            assert!(
                k0.coordinate_map().grid_stride_domains.is_empty(),
                "Metal Apple8 project_rows uses Direct 3D Z without grid-stride loops"
            );
            let apple8_mma = &k0.tile_pipeline().expect("tile_pipeline").mma;
            assert_eq!(
                (apple8_mma.m, apple8_mma.n, apple8_mma.k, apple8_mma.a, apple8_mma.b, apple8_mma.acc),
                (8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
                "Metal Apple8 project_rows (A=f16, scale={has_scale}) must align to native 8x8x8 F16 MMA, got {apple8_mma:?}"
            );
            let msl = &prefill.lowered_kernels()[0].source.text;
            assert!(
                msl.contains("simdgroup_multiply_accumulate"),
                "Metal Apple8 project_rows (scale={has_scale}) must emit simdgroup_multiply_accumulate:\n{msl}"
            );
            assert!(
                msl.contains("simdgroup_matrix<half, 8, 8>"),
                "Metal Apple8 project_rows (A=f16, scale={has_scale}) must emit `simdgroup_matrix<half, 8, 8>` MMA on Apple8:\n{msl}"
            );
            assert!(
                !msl.contains("reinterpret_cast<device const uint8_t*>")
                    && !msl.contains("reinterpret_cast<device uint8_t*>")
                    && !msl.contains("uchar*"),
                "Metal Apple8 project_rows q8g32s prefill must emit ZERO byte (`uint8_t*`/`uchar*`) loads:\n{msl}"
            );
            assert!(
                msl.contains("ushort*"),
                "Metal Apple8 project_rows q8g32s prefill must use 16-bit `ushort*` loads for align==2 blocks:\n{msl}"
            );
            assert!(
                msl.contains("uint2"),
                "Metal Apple8 project_rows prefill must vectorize A staging via 64-bit `uint2` loads:\n{msl}"
            );
            assert!(
                msl.contains("simdgroup_index_in_threadgroup"),
                "Metal Apple8 project_rows prefill must use physical `simdgroup_index_in_threadgroup` builtin:\n{msl}"
            );
            assert!(
                msl.contains("threadgroup_position_in_grid"),
                "Metal Apple8 project_rows must index threadgroup_position_in_grid for parallel tiles + group"
            );
            assert!(
                msl.contains(".z"),
                "Metal Apple8 project_rows must index group Z coordinate for source/weight/out"
            );
            if !has_scale {
                eprintln!(
                    "Metal Apple8 project_rows prefill: grid={:?} block={:?} mma={:?} msl_len={}",
                    k0.grid(),
                    k0.block(),
                    apple8_mma,
                    msl.len(),
                );
            }
        }
        // Apple9 (M3+) keeps native BF16 MMA for `project_rows` (`q8g32s`), with distinct spec/cache key.
        let apple9_spec = test_metal_device_spec(9, true, apple8_atoms);
        let q8_spec = make_spec("q8g32s", false);
        let opts = ScheduleProgramOptions::for_device(&metal_spec);
        assert_ne!(
            compile_cache_key(
                DENSE_SRC,
                "project_rows",
                &q8_spec,
                &precision,
                &metal_spec,
                &opts,
            ),
            compile_cache_key(
                DENSE_SRC,
                "project_rows",
                &q8_spec,
                &precision,
                &apple9_spec,
                &opts,
            ),
            "Apple8 and Apple9 Metal DeviceSpecs must have distinct compile_cache_key digests"
        );
        let apple9_prefill = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &make_spec("q8g32s", false),
            precision.clone(),
            &apple9_spec,
            RowRegime::Prefill,
        )
        .expect("Metal Apple9 project_rows prefill compile");
        let apple9_k0 = apple9_prefill
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("Apple9 project_rows kernel node");
        let apple9_mma = &apple9_k0.tile_pipeline().expect("Apple9 tile_pipeline").mma;
        assert_eq!(
            (apple9_mma.m, apple9_mma.n, apple9_mma.k, apple9_mma.a, apple9_mma.b, apple9_mma.acc),
            (8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
            "Metal Apple9 project_rows (A=f16) must align to native 8x8x8 F16 MMA"
        );
        let metal_decode = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &make_spec("q8g32s", false),
            precision.clone(),
            &metal_spec,
            RowRegime::Decode,
        )
        .expect("Metal Apple8 project_rows decode compile");
        assert!(
            !metal_decode
                .lowered_kernels()
                .iter()
                .any(|k| k.source.text.contains("simdgroup_multiply_accumulate")),
            "Metal Apple8 project_rows Decode must not emit simdgroup_multiply_accumulate"
        );
        let decode_rows_per_warp = metal_decode
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => k
                    .multi_row_warp_mapping()
                    .map(|m| m.rows_per_warp as usize),
                _ => None,
            })
            .unwrap_or(1);
        let decode_msl = &metal_decode.lowered_kernels()[0].source.text;
        let decode_byte_loads = decode_msl
            .matches("reinterpret_cast<device const uint8_t*>")
            .count()
            + decode_msl.matches("reinterpret_cast<device uint8_t*>").count()
            + decode_msl.matches("uchar*").count();
        assert!(
            decode_byte_loads <= decode_rows_per_warp,
            "Metal Apple8 project_rows q8g32s Decode hot loop must emit ZERO byte loads (at most {decode_rows_per_warp} dynamic-K scalar tail load(s) for rows_per_warp={decode_rows_per_warp}, got {decode_byte_loads}):\n{decode_msl}"
        );
        assert!(
            decode_msl.contains("reinterpret_cast<device const uint*>"),
            "Metal Apple8 project_rows q8g32s Decode must use 32-bit `uint*` aligned-down loads:\n{decode_msl}"
        );
        assert!(
            decode_msl.contains("reinterpret_cast<device const ushort*>"),
            "Metal Apple8 project_rows q8g32s Decode must use 16-bit `ushort*` tail loads:\n{decode_msl}"
        );
        assert!(
            decode_msl.contains("#pragma clang loop unroll_count(2)"),
            "Metal Apple8 project_rows q8g32s Decode must enable 2x K-block unroll:\n{decode_msl}"
        );

        // 2. CUDA sm_86 (RTX 3090): `q8g32s` prefill MUST select MatrixUnit (`mma.sync`)
        //    with CtaGridStrided Z legalization for dynamic `dim G`.
        let cuda_spec = test_cuda_device_spec(86);
        let cuda_prefill = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &make_spec("q8g32s", false),
            precision.clone(),
            &cuda_spec,
            RowRegime::Prefill,
        )
        .expect("CUDA sm_86 project_rows prefill compile");
        let cuda_k0 = cuda_prefill
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("CUDA project_rows kernel node");
        let expected_b3 = Some(seismic_schedule::BatchedRank3ContractLayout {
            batch_axis: seismic_loop_ir::AxisId(1),
            a_group_axis: 1,
            b_group_axis: 0,
            c_group_axis: 1,
            b_group_expr: None,
            cta_guards: Vec::new(),
        });
        assert_eq!(
            cuda_k0.graph().nodes.iter().find_map(ScheduledNode::contraction_map)
                .and_then(|cm| cm.batched_rank3.clone()),
            expected_b3,
            "CUDA sm_86 project_rows prefill must carry verified BatchedRank3ContractLayout"
        );
        assert!(
            cuda_k0
                .coordinate_map()
                .grid_stride_domains
                .iter()
                .any(|d| d.dim == seismic_schedule::GpuAxisDim::Z && d.physical_cap == 65535),
            "CUDA sm_86 project_rows prefill must legalize dynamic G via CtaGridStrided(Z, cap=65535)"
        );
        assert!(
            cuda_prefill
                .lowered_kernels()
                .iter()
                .any(|k| k.source.text.contains("mma.sync") && k.source.text.contains("%ctaid.z")),
            "CUDA sm_86 project_rows prefill must emit mma.sync and %ctaid.z group addressing"
        );
        eprintln!(
            "CUDA sm_86 project_rows prefill: grid={:?} block={:?} tile_pipeline={:?} ptx_len={}",
            cuda_k0.grid(),
            cuda_k0.block(),
            cuda_k0.tile_pipeline(),
            cuda_prefill.lowered_kernels()[0].source.text.len(),
        );

        // 3. Vulkan RDNA3: `q8g32s` prefill MUST select MatrixUnit (`TilePipelineSpec` + CoopMat)
        //    with CtaGridStrided Z legalization for dynamic `dim G`.
        let vk_spec = test_vulkan_rdna3_device_spec(
            vec![test_matrix_atom(
                16,
                16,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
            )],
            SubgroupContract::Explicit {
                fixed_width: None,
                min_width: 32,
                max_width: 64,
                requestable_sizes: vec![32, 64],
                can_pin_size_at_pipeline_creation: true,
                allows_varying_subgroup_size: true,
                supports_require_full_subgroups: true,
                uniform_control_flow: true,
                maximal_reconvergence: false,
            },
        );
        let vk_prefill = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &make_spec("q8g32s", false),
            precision.clone(),
            &vk_spec,
            RowRegime::Prefill,
        )
        .expect("Vulkan RDNA3 project_rows prefill compile");
        let vk_k0 = vk_prefill
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("Vulkan project_rows kernel node");
        assert_eq!(
            vk_k0.graph().nodes.iter().find_map(ScheduledNode::contraction_map)
                .and_then(|cm| cm.batched_rank3.clone()),
            expected_b3,
            "Vulkan RDNA3 project_rows prefill must carry verified BatchedRank3ContractLayout"
        );
        assert!(
            vk_k0
                .coordinate_map()
                .grid_stride_domains
                .iter()
                .any(|d| d.dim == seismic_schedule::GpuAxisDim::X && d.physical_cap == 65535)
                && vk_k0
                    .coordinate_map()
                    .grid_stride_domains
                    .iter()
                    .any(|d| d.dim == seismic_schedule::GpuAxisDim::Z && d.physical_cap == 65535),
            "Vulkan RDNA3 project_rows prefill must legalize LinearizedX + CtaGridStrided(X & Z, cap=65535)"
        );
        assert!(
            vk_prefill
                .lowered_kernels()
                .iter()
                .any(|k| k.spirv_words.as_ref().is_some_and(|w| !w.is_empty())),
            "Vulkan RDNA3 project_rows prefill must emit non-empty SPIR-V"
        );
        let vk_words = vk_prefill.lowered_kernels()[0]
            .spirv_words
            .as_ref()
            .map_or(0, |w| w.len());
        eprintln!(
            "Vulkan RDNA3 project_rows prefill: grid={:?} block={:?} tile_pipeline={:?} spirv_words={}",
            vk_k0.grid(),
            vk_k0.block(),
            vk_k0.tile_pipeline(),
            vk_words,
        );
    }

    fn run_spirv_val(words: &[u32]) -> Result<(), String> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut child = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn spirv-val: {e}"))?;
        use std::io::Write;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&bytes)
            .map_err(|e| format!("failed to write spirv bytes: {e}"))?;
        let out = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting on spirv-val: {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&out.stderr).into_owned())
        }
    }

    #[test]
    fn vulkan_rdna3_standing_all_formats_spirv_val_audit() {
        use seismic_lang::registry::representation;
        use seismic_lang::program::ConstValue;

        const FEED_FORWARD_SRC: &str =
            include_str!("../../../../engine/kernels/computations/feed_forward.seismic");

        let count_coop_mat_mul_add = |words: &[u32]| -> usize {
            // OpCooperativeMatrixMulAddKHR = 4459
            let mut count = 0usize;
            let mut i = 5usize;
            while i < words.len() {
                let w = words[i];
                let len = (w >> 16) as usize;
                let op = (w & 0xFFFF) as u16;
                if len == 0 || i + len > words.len() {
                    break;
                }
                if op == 4459 {
                    count += 1;
                }
                i += len;
            }
            count
        };

        // Realistic AMD RDNA3 (v710-sc) caps: dual-wave [32, 64], BF16, F16 + BF16 + S8 CoopMat.
        let vk_spec = test_vulkan_rdna3_device_spec(
            vec![
                test_matrix_atom(16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
                test_matrix_atom(16, 16, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
                test_matrix_atom(16, 16, 16, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32),
            ],
            SubgroupContract::Explicit {
                fixed_width: None,
                min_width: 32,
                max_width: 64,
                requestable_sizes: vec![32, 64],
                can_pin_size_at_pipeline_creation: true,
                allows_varying_subgroup_size: true,
                supports_require_full_subgroups: true,
                uniform_control_flow: true,
                maximal_reconvergence: false,
            },
        );
        let precision = PrecisionContract::default_fidelity_margin();

        let mut failures: Vec<String> = Vec::new();

        // 1. Step::DecodeLine: dense_output (q4k@rows16, A=bf16, H=4096, F=16384, SN=1, Decode + Verify)
        for (regime_name, regime) in [
            ("Decode", RowRegime::Decode),
            ("Verify", RowRegime::Verify),
        ] {
            let mut spec = StagedBindings::default();
            spec.reprs
                .insert("A".to_owned(), representation("bf16").expect("bf16"));
            spec.reprs
                .insert("DW".to_owned(), representation("q4k@rows16").expect("q4k@rows16"));
            spec.optional_ports.insert("inject".to_owned(), false);
            spec.optional_ports.insert("down_scale".to_owned(), false);
            spec.optional_ports.insert("down_bound".to_owned(), true);
            match compile_for_device_with_regime(
                FEED_FORWARD_SRC,
                "dense_output",
                &spec,
                precision.clone(),
                &vk_spec,
                regime,
            ) {
                Ok(prepared) => {
                    let kernels: Vec<_> = prepared
                        .artifact()
                        .step_graph()
                        .nodes()
                        .iter()
                        .filter_map(|n| match n {
                            StepNode::Kernel(k) => Some(k),
                            _ => None,
                        })
                        .collect();
                    for (ki, (k, lk)) in kernels.iter().zip(prepared.lowered_kernels().iter()).enumerate() {
                        let words = lk.spirv_words.as_deref().unwrap_or(&[]);
                        let mmas = count_coop_mat_mul_add(words);
                        let val_res = run_spirv_val(words);
                        eprintln!(
                            "[dense_output q4k@rows16 {regime_name} k{ki}] block={:?} req_sg={:?} mmas={} words={} spirv-val={}",
                            k.block(),
                            k.budget().required_subgroup_size,
                            mmas,
                            words.len(),
                            if val_res.is_ok() { "OK" } else { "FAIL" }
                        );
                        if let Err(err) = val_res {
                            failures.push(format!("dense_output q4k@rows16 {regime_name} k{ki}: spirv-val:\n{err}"));
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[dense_output q4k@rows16 {regime_name}] COMPILE ERR: {e}");
                    failures.push(format!("dense_output q4k@rows16 {regime_name}: compile err: {e}"));
                }
            }
        }

        // 2. Step::Matrix: dense_expand (H=4096, F=16384, A=bf16, Prefill) across all measured Vulkan formats
        let formats = [
            "q4g32s@rows16",
            "q4g32@rows16",
            "q5g32s@rows16",
            "q5g32@rows16",
            "q8g32s@rows16",
            "q2k@rows16",
            "q3k@rows16",
            "q4k@rows16",
            "q5k@rows16",
            "q6k@rows16",
            "f16",
            "bf16",
            "f32",
        ];
        for fmt in formats {
            let mut spec = StagedBindings::default();
            spec.consts.insert(
                "ACT".to_owned(),
                ConstValue::EnumVariant {
                    enum_name: "GluActivation".to_owned(),
                    ordinal: 0,
                },
            );
            spec.optional_ports.insert("GLU_LIMIT".to_owned(), false);
            spec.reprs
                .insert("A".to_owned(), representation("bf16").expect("bf16"));
            spec.reprs
                .insert("NW".to_owned(), representation("f32").expect("f32"));
            let w_id = representation(fmt).unwrap_or_else(|| panic!("repr {fmt}"));
            spec.reprs.insert("GW".to_owned(), w_id);
            spec.reprs.insert("UW".to_owned(), w_id);
            spec.optional_ports.insert("norm".to_owned(), true);
            spec.optional_ports.insert("gate_scale".to_owned(), false);
            spec.optional_ports.insert("up_scale".to_owned(), false);
            let has_bound = !matches!(fmt, "f16" | "bf16" | "f32");
            spec.optional_ports.insert("gate_bound".to_owned(), has_bound);
            spec.optional_ports.insert("up_bound".to_owned(), has_bound);

            match compile_for_device_with_regime(
                FEED_FORWARD_SRC,
                "dense_expand",
                &spec,
                precision.clone(),
                &vk_spec,
                RowRegime::Prefill,
            ) {
                Ok(prepared) => {
                    let kernels: Vec<_> = prepared
                        .artifact()
                        .step_graph()
                        .nodes()
                        .iter()
                        .filter_map(|n| match n {
                            StepNode::Kernel(k) => Some(k),
                            _ => None,
                        })
                        .collect();
                    for (ki, (k, lk)) in kernels.iter().zip(prepared.lowered_kernels().iter()).enumerate() {
                        let words = lk.spirv_words.as_deref().unwrap_or(&[]);
                        let mmas = count_coop_mat_mul_add(words);
                        let val_res = run_spirv_val(words);
                        let has_tp = k.tile_pipeline().is_some();
                        eprintln!(
                            "[dense_expand {fmt:14} Prefill k{ki}] block={:?} req_sg={:?} tp={} mmas={} words={} spirv-val={}",
                            k.block(),
                            k.budget().required_subgroup_size,
                            has_tp,
                            mmas,
                            words.len(),
                            if val_res.is_ok() { "OK" } else { "FAIL" }
                        );
                        if let Err(err) = val_res {
                            failures.push(format!("dense_expand {fmt} Prefill k{ki}: spirv-val:\n{err}"));
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[dense_expand {fmt:14} Prefill] COMPILE ERR: {e}");
                    failures.push(format!("dense_expand {fmt} Prefill: compile err: {e}"));
                }
            }
        }

        assert!(
            failures.is_empty(),
            "Vulkan RDNA3 Standing audit found {} failures:\n{}",
            failures.len(),
            failures.join("\n---\n")
        );
    }

    #[test]
    fn apple8_q8g32s_project_rows_and_dense_expand_select_f16_mma_with_decoded_weight_req() {
        use seismic_lang::registry::representation;
        use seismic_lang::program::ConstValue;
        use seismic_operand::BindRequirement;

        const DENSE_SRC: &str =
            include_str!("../../../../engine/kernels/computations/dense.seismic");
        const FEED_FORWARD_SRC: &str =
            include_str!("../../../../engine/kernels/computations/feed_forward.seismic");

        let expected_f16_mma =
            test_matrix_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
        let expected_f32_mma =
            test_matrix_atom(8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32);

        // Authentic Apple8 (M2 Pro) caps: 8x8x8 F16 + F32 simdgroup MMA, NO BF16 MMA.
        let apple8_spec = test_metal_device_spec(
            8,
            false,
            vec![expected_f16_mma.clone(), expected_f32_mma.clone()],
        );
        let precision = PrecisionContract::default_fidelity_margin();

        // 1. `project_rows` (A=f16, W=q8g32s) -> 8x8x8 F16 MMA + simdgroup_matrix<half, 8, 8> + DecodedWeightFitsF16.
        let mut proj_spec = StagedBindings::default();
        proj_spec
            .reprs
            .insert("A".to_owned(), representation("f16").expect("f16"));
        proj_spec
            .reprs
            .insert("W".to_owned(), representation("q8g32s").expect("q8g32s"));
        proj_spec
            .reprs
            .insert("Y".to_owned(), representation("f32").expect("f32"));
        proj_spec
            .optional_ports
            .insert("weight_scale".to_owned(), false);
        proj_spec
            .optional_ports
            .insert("weight_bound".to_owned(), false);

        let proj_f16 = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &proj_spec,
            precision.clone(),
            &apple8_spec,
            RowRegime::Prefill,
        )
        .expect("Apple8 project_rows (A=f16, W=q8g32s) prefill compile");
        let proj_k = proj_f16
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("project_rows kernel node");
        let proj_mma = proj_k
            .tile_pipeline()
            .map(|tp| &tp.mma)
            .expect("Apple8 project_rows must select TilePipelineSpec MMA");
        assert_eq!(
            (proj_mma.m, proj_mma.n, proj_mma.k, proj_mma.a, proj_mma.b, proj_mma.acc),
            (8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
            "Apple8 project_rows (A=f16, W=q8g32s) must select 8x8x8 F16 MMA"
        );
        let proj_msl = &proj_f16.lowered_kernels()[0].source.text;
        assert!(
            proj_msl.contains("simdgroup_matrix<half, 8, 8>"),
            "Apple8 project_rows must emit simdgroup_matrix<half, 8, 8>:\n{proj_msl}"
        );
        assert!(
            proj_msl.contains("simdgroup_multiply_accumulate"),
            "Apple8 project_rows must emit simdgroup_multiply_accumulate:\n{proj_msl}"
        );
        assert!(
            proj_f16
                .artifact()
                .bind_requirements()
                .iter()
                .any(|r| r.requirement == BindRequirement::DecodedWeightFitsF16),
            "Apple8 project_rows F16 MMA must attach BindRequirement::DecodedWeightFitsF16"
        );
        assert!(
            !proj_f16
                .dispatch_layout()
                .decoded_weight_fits_f16_buffers
                .is_empty(),
            "DispatchLayout must capture decoded_weight_fits_f16_buffers for Apple8 project_rows"
        );

        // 2. `project_rows` (A=f32, W=q8g32s) -> preserves 8x8x8 F32 fallback (no F16 narrowing of A!).
        let mut proj_f32_spec = proj_spec.clone();
        proj_f32_spec
            .reprs
            .insert("A".to_owned(), representation("f32").expect("f32"));
        let proj_f32 = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &proj_f32_spec,
            precision.clone(),
            &apple8_spec,
            RowRegime::Prefill,
        )
        .expect("Apple8 project_rows (A=f32, W=q8g32s) prefill compile");
        let proj_f32_k = proj_f32
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("project_rows f32 kernel node");
        let proj_f32_mma = &proj_f32_k.tile_pipeline().expect("f32 tile_pipeline").mma;
        assert_eq!(
            (proj_f32_mma.m, proj_f32_mma.n, proj_f32_mma.k, proj_f32_mma.a, proj_f32_mma.b, proj_f32_mma.acc),
            (8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32),
            "Apple8 project_rows (A=f32, W=q8g32s) must preserve 8x8x8 F32 MMA fallback"
        );
        assert!(
            proj_f32
                .dispatch_layout()
                .decoded_weight_fits_f16_buffers
                .is_empty(),
            "F32 fallback must not require DecodedWeightFitsF16"
        );

        // 3. `dense_expand` (A=f16, GW=UW=q8g32s) -> 8x8x8 F16 MMA + simdgroup_matrix<half, 8, 8> + DecodedWeightFitsF16.
        let mut ff_spec = StagedBindings::default();
        ff_spec.consts.insert(
            "ACT".to_owned(),
            ConstValue::EnumVariant {
                enum_name: "GluActivation".to_owned(),
                ordinal: 0,
            },
        );
        ff_spec.optional_ports.insert("GLU_LIMIT".to_owned(), false);
        ff_spec
            .reprs
            .insert("A".to_owned(), representation("f16").expect("f16"));
        ff_spec
            .reprs
            .insert("NW".to_owned(), representation("f32").expect("f32"));
        let q8_id = representation("q8g32s").expect("q8g32s");
        ff_spec.reprs.insert("GW".to_owned(), q8_id);
        ff_spec.reprs.insert("UW".to_owned(), q8_id);
        ff_spec.optional_ports.insert("norm".to_owned(), false);
        ff_spec
            .optional_ports
            .insert("gate_scale".to_owned(), false);
        ff_spec.optional_ports.insert("up_scale".to_owned(), false);
        ff_spec
            .optional_ports
            .insert("gate_bound".to_owned(), false);
        ff_spec.optional_ports.insert("up_bound".to_owned(), false);

        let ff_f16 = compile_for_device_with_regime(
            FEED_FORWARD_SRC,
            "dense_expand",
            &ff_spec,
            precision,
            &apple8_spec,
            RowRegime::Prefill,
        )
        .expect("Apple8 dense_expand (A=f16, GW=UW=q8g32s) prefill compile");
        let ff_kernels: Vec<_> = ff_f16
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let ff_mma_kernel = ff_kernels
            .iter()
            .zip(ff_f16.lowered_kernels().iter())
            .find(|(k, _)| k.tile_pipeline().is_some())
            .expect("Apple8 dense_expand must have an MMA contraction kernel");
        let ff_mma = &ff_mma_kernel.0.tile_pipeline().expect("ff tile_pipeline").mma;
        assert_eq!(
            (ff_mma.m, ff_mma.n, ff_mma.k, ff_mma.a, ff_mma.b, ff_mma.acc),
            (8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
            "Apple8 dense_expand (A=f16, W=q8g32s) must select 8x8x8 F16 MMA"
        );
        let ff_msl = &ff_mma_kernel.1.source.text;
        assert!(
            ff_msl.contains("simdgroup_matrix<half, 8, 8>"),
            "Apple8 dense_expand must emit simdgroup_matrix<half, 8, 8>:\n{ff_msl}"
        );
        assert!(
            ff_f16
                .artifact()
                .bind_requirements()
                .iter()
                .any(|r| r.requirement == BindRequirement::DecodedWeightFitsF16),
            "Apple8 dense_expand F16 MMA must attach BindRequirement::DecodedWeightFitsF16"
        );
        assert!(
            ff_f16
                .dispatch_layout()
                .decoded_weight_fits_f16_buffers
                .len()
                >= 2,
            "Apple8 dense_expand must require DecodedWeightFitsF16 on BOTH gate & up weights, got {:?}",
            ff_f16.dispatch_layout().decoded_weight_fits_f16_buffers
        );
    }

    #[test]
    fn apple8_m2_pro_with_bf16_selects_8x8x8_f16_mma_for_f16_a_and_bf16_for_bf16_a() {
        use seismic_lang::registry::representation;
        use seismic_operand::BindRequirement;

        const DENSE_SRC: &str =
            include_str!("../../../../engine/kernels/computations/dense.seismic");

        let expected_f16_mma =
            test_matrix_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
        let expected_bf16_mma =
            test_matrix_atom(8, 8, 8, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32);
        let expected_f32_mma =
            test_matrix_atom(8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32);

        // macOS 15 Apple8 (M2 Pro) caps: advertises BOTH 8x8x8 F16 AND 8x8x8 BF16 simdgroup MMA.
        let apple8_bf16_spec = test_metal_device_spec(
            8,
            true,
            vec![expected_f16_mma, expected_bf16_mma, expected_f32_mma],
        );
        let precision = PrecisionContract::default_fidelity_margin();

        // 1. A=f16, W=q8g32s -> aligns BF16 -> 8x8x8 F16 MMA + simdgroup_matrix<half, 8, 8> + DecodedWeightFitsF16.
        let mut proj_f16_spec = StagedBindings::default();
        proj_f16_spec
            .reprs
            .insert("A".to_owned(), representation("f16").expect("f16"));
        proj_f16_spec
            .reprs
            .insert("W".to_owned(), representation("q8g32s").expect("q8g32s"));
        proj_f16_spec
            .reprs
            .insert("Y".to_owned(), representation("f32").expect("f32"));
        proj_f16_spec
            .optional_ports
            .insert("weight_scale".to_owned(), false);
        proj_f16_spec
            .optional_ports
            .insert("weight_bound".to_owned(), false);

        let proj_f16 = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &proj_f16_spec,
            precision.clone(),
            &apple8_bf16_spec,
            RowRegime::Prefill,
        )
        .expect("Apple8 (has_bf16=true) project_rows (A=f16, W=q8g32s) prefill compile");
        let proj_f16_k = proj_f16
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("project_rows f16 kernel node");
        let proj_f16_mma = &proj_f16_k.tile_pipeline().expect("f16 tile_pipeline").mma;
        assert_eq!(
            (proj_f16_mma.m, proj_f16_mma.n, proj_f16_mma.k, proj_f16_mma.a, proj_f16_mma.b, proj_f16_mma.acc),
            (8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
            "Apple8 (has_bf16=true) project_rows (A=f16, W=q8g32s) must select 8x8x8 F16 MMA"
        );
        let proj_f16_msl = &proj_f16.lowered_kernels()[0].source.text;
        assert!(
            proj_f16_msl.contains("simdgroup_matrix<half, 8, 8>"),
            "Apple8 (has_bf16=true) project_rows (A=f16) must emit simdgroup_matrix<half, 8, 8>:\n{proj_f16_msl}"
        );
        assert!(
            proj_f16
                .artifact()
                .bind_requirements()
                .iter()
                .any(|r| r.requirement == BindRequirement::DecodedWeightFitsF16),
            "Apple8 (has_bf16=true) project_rows F16 MMA must attach BindRequirement::DecodedWeightFitsF16"
        );
        assert!(
            !proj_f16
                .dispatch_layout()
                .decoded_weight_fits_f16_buffers
                .is_empty(),
            "DispatchLayout must capture decoded_weight_fits_f16_buffers for Apple8 (has_bf16=true) project_rows"
        );

        // 2. A=bf16, W=q8g32s -> preserves 8x8x8 BF16 MMA (no DecodedWeightFitsF16 required).
        let mut proj_bf16_spec = proj_f16_spec.clone();
        proj_bf16_spec
            .reprs
            .insert("A".to_owned(), representation("bf16").expect("bf16"));
        let proj_bf16 = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &proj_bf16_spec,
            precision,
            &apple8_bf16_spec,
            RowRegime::Prefill,
        )
        .expect("Apple8 (has_bf16=true) project_rows (A=bf16, W=q8g32s) prefill compile");
        let proj_bf16_k = proj_bf16
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("project_rows bf16 kernel node");
        let proj_bf16_mma = &proj_bf16_k.tile_pipeline().expect("bf16 tile_pipeline").mma;
        assert_eq!(
            (proj_bf16_mma.m, proj_bf16_mma.n, proj_bf16_mma.k, proj_bf16_mma.a, proj_bf16_mma.b, proj_bf16_mma.acc),
            (8, 8, 8, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
            "Apple8 (has_bf16=true) project_rows (A=bf16, W=q8g32s) must preserve 8x8x8 BF16 MMA"
        );
        assert!(
            proj_bf16
                .dispatch_layout()
                .decoded_weight_fits_f16_buffers
                .is_empty(),
            "BF16 MMA must not require DecodedWeightFitsF16"
        );
    }

    #[test]
    fn bf16_x_q8g32s_compiles_to_mma_on_apple8_no_bf16_and_vulkan_rdna3_f16_only() {
        use seismic_lang::registry::representation;
        use seismic_operand::BindRequirement;

        const DENSE_SRC: &str =
            include_str!("../../../../engine/kernels/computations/dense.seismic");

        let precision = PrecisionContract::default_fidelity_margin();
        let mut proj_spec = StagedBindings::default();
        proj_spec
            .reprs
            .insert("A".to_owned(), representation("bf16").expect("bf16"));
        proj_spec
            .reprs
            .insert("W".to_owned(), representation("q8g32s").expect("q8g32s"));
        proj_spec
            .reprs
            .insert("Y".to_owned(), representation("f32").expect("f32"));
        proj_spec
            .optional_ports
            .insert("weight_scale".to_owned(), false);
        proj_spec
            .optional_ports
            .insert("weight_bound".to_owned(), false);

        // 1. Apple8 (8x8x8 F16 + 8x8x8 F32, NO BF16 MMA) -> lossless 8x8x8 F32 MMA + MSL.
        let apple8_spec = test_metal_device_spec(
            8,
            false,
            vec![
                test_matrix_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
                test_matrix_atom(8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32),
            ],
        );
        let apple8_compiled = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &proj_spec,
            precision.clone(),
            &apple8_spec,
            RowRegime::Prefill,
        )
        .expect("Apple8 (no BF16) project_rows (A=bf16, W=q8g32s) prefill compile");
        let apple8_k = apple8_compiled
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("Apple8 kernel node");
        let apple8_mma = &apple8_k
            .tile_pipeline()
            .expect("Apple8 Dense(BF16) x q8g32s must select MMA TilePipelineSpec")
            .mma;
        assert_eq!(
            (
                apple8_mma.m,
                apple8_mma.n,
                apple8_mma.k,
                apple8_mma.a,
                apple8_mma.b,
                apple8_mma.acc,
            ),
            (8, 8, 8, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32),
            "Apple8 (no BF16) Dense(BF16) x q8g32s must select lossless 8x8x8 F32 MMA"
        );
        let apple8_msl = &apple8_compiled.lowered_kernels()[0].source.text;
        assert!(
            apple8_msl.contains("simdgroup_matrix<float, 8, 8>")
                && apple8_msl.contains("simdgroup_multiply_accumulate"),
            "Apple8 MSL must emit simdgroup_matrix<float, 8, 8> MMA:\n{apple8_msl}"
        );

        // 2. Vulkan RDNA3 F16-only (NO BF16/F32 MMA) with unproven BF16 activation range:
        //    MUST NOT fabricate activation range proof (finite BF16 65536.0 overflows F16 to Inf!);
        //    selects range-preserving tiled-M F32 MultiRowWarpMapping (tile_m >= 4) + valid SPIR-V.
        let vk_rdna3_f16_only = test_vulkan_rdna3_device_spec(
            vec![test_matrix_atom(
                16,
                16,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
            )],
            SubgroupContract::GuaranteedFixed(32),
        );

        let vk_f16_only_compiled = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &proj_spec,
            precision.clone(),
            &vk_rdna3_f16_only,
            RowRegime::Prefill,
        )
        .expect("Vulkan RDNA3 (F16-only) project_rows (A=bf16, W=q8g32s) prefill compile");
        let vk_f16_only_k = vk_f16_only_compiled
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("Vulkan RDNA3 F16-only kernel node");
        assert!(
            vk_f16_only_k.tile_pipeline().is_none(),
            "Vulkan RDNA3 F16-only without activation range proof MUST NOT select F16 MMA"
        );
        let mrw = vk_f16_only_k
            .multi_row_warp_mapping()
            .expect("Vulkan RDNA3 F16-only fallback must use tiled MultiRowWarpMapping");
        assert!(
            mrw.tile_m >= 4,
            "Vulkan RDNA3 F16-only prefill fallback must tile M (tile_m >= 4), got {}",
            mrw.tile_m
        );
        let vk_f16_only_words = vk_f16_only_compiled.lowered_kernels()[0]
            .spirv_words
            .as_deref()
            .expect("Vulkan RDNA3 F16-only must emit SPIR-V words");
        assert!(
            !vk_f16_only_words.is_empty(),
            "Vulkan RDNA3 F16-only SPIR-V words must be non-empty"
        );

        // 3. Vulkan RDNA3 with BF16 coopmat (VK_KHR_shader_bfloat16) -> range-preserving
        //    16x16x16 BF16 MMA + valid SPIR-V (no DecodedWeightFitsF16 needed).
        let vk_rdna3_bf16 = test_vulkan_rdna3_device_spec(
            vec![
                test_matrix_atom(16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
                test_matrix_atom(16, 16, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
            ],
            SubgroupContract::GuaranteedFixed(32),
        );
        let vk_bf16_compiled = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &proj_spec,
            precision,
            &vk_rdna3_bf16,
            RowRegime::Prefill,
        )
        .expect("Vulkan RDNA3 (BF16 coopmat) project_rows (A=bf16, W=q8g32s) prefill compile");
        let vk_bf16_k = vk_bf16_compiled
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("Vulkan RDNA3 BF16 kernel node");
        let vk_bf16_mma = &vk_bf16_k
            .tile_pipeline()
            .expect("Vulkan RDNA3 BF16 coopmat must select MMA TilePipelineSpec")
            .mma;
        assert_eq!(
            (
                vk_bf16_mma.m,
                vk_bf16_mma.n,
                vk_bf16_mma.k,
                vk_bf16_mma.a,
                vk_bf16_mma.b,
                vk_bf16_mma.acc,
            ),
            (16, 16, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
            "Vulkan RDNA3 with BF16 coopmat must select range-preserving 16x16x16 BF16 MMA"
        );
        assert!(
            vk_bf16_compiled
                .dispatch_layout()
                .decoded_weight_fits_f16_buffers
                .is_empty(),
            "BF16 MMA must not require DecodedWeightFitsF16"
        );
        let vk_bf16_words = vk_bf16_compiled.lowered_kernels()[0]
            .spirv_words
            .as_deref()
            .expect("Vulkan RDNA3 BF16 must emit SPIR-V words");
        assert!(
            !vk_bf16_words.is_empty(),
            "Vulkan RDNA3 BF16 SPIR-V words must be non-empty"
        );
    }

    #[test]
    fn scratch_physical_byte_span_accounts_for_strides_and_zero_extents() {
        // f32 [2, 2] with element strides [4, 1] touches element indices 0..=5 -> 24 bytes (not 16!).
        let span = compute_scratch_physical_byte_span(
            &[SymExpr::Const(2), SymExpr::Const(2)],
            &[SymExpr::Const(4), SymExpr::Const(1)],
            4,
        );
        assert_eq!(span, SymExpr::Const(24));

        // Any zero extent touches 0 bytes even with nonzero strides.
        let zero = compute_scratch_physical_byte_span(
            &[SymExpr::Const(0), SymExpr::Const(2)],
            &[SymExpr::Const(4), SymExpr::Const(1)],
            4,
        );
        assert_eq!(zero, SymExpr::Const(0));

        // Symbolic extent [N, 2] with strides [4, 1]: evaluates to 0 at N=0 and 24 at N=2.
        let n_val = ValId(7);
        let sym_span = compute_scratch_physical_byte_span(
            &[SymExpr::Param(n_val), SymExpr::Const(2)],
            &[SymExpr::Const(4), SymExpr::Const(1)],
            4,
        );
        let empty_extents = HashMap::new();
        assert_eq!(
            crate::execution::dispatch::eval_sym_expr(
                &sym_span,
                &HashMap::from([(n_val, 0)]),
                &empty_extents,
            )
            .expect("eval N=0"),
            0
        );
        assert_eq!(
            crate::execution::dispatch::eval_sym_expr(
                &sym_span,
                &HashMap::from([(n_val, 2)]),
                &empty_extents,
            )
            .expect("eval N=2"),
            24
        );
    }

    #[test]
    fn build_dispatch_aux_planes_fails_closed_on_missing_middle_ordinal() {
        let primary = TensorId(0);
        let aux0 = TensorId(1);
        let aux1_missing = TensorId(2);
        let aux2 = TensorId(3);
        let ir_aux_planes = HashMap::from([(primary, vec![aux0, aux1_missing, aux2])]);
        let kv_aux_ordinals = HashMap::new();
        let tensor_ordinals = HashMap::from([(primary, 0), (aux0, 1), (aux2, 2)]);
        let decl = make_1d_tensor_decl(
            aux0,
            seismic_loop_ir::StorageId(1),
            16,
            seismic_loop_ir::StorageAccess::DeviceRead,
        );
        let tensor_decls_by_id = HashMap::from([(aux0, &decl)]);

        let err = build_dispatch_aux_planes(
            primary,
            &ir_aux_planes,
            &kv_aux_ordinals,
            &tensor_ordinals,
            &tensor_decls_by_id,
        )
        .expect_err("missing middle auxiliary plane ordinal must fail closed instead of compacting");
        let msg = err.to_string();
        assert!(
            msg.contains("auxiliary plane #1"),
            "error must name missing plane index, got: {msg}"
        );
    }

    #[test]
    fn phase_role_filter_is_invariant_to_diagnostic_labels() {
        let make_unit = |label: &'static str, launch_index: u32| ComposedLaunchUnit {
            loaded: None,
            launch_index,
            owned_origins: vec![SourceOrigin {
                entry_instance: EntryInstanceId(0),
                stmt_id: StmtId(1),
            }],
            payload: TypedOpExecutionPayload::ReduceAttention(
                ReduceAttentionPayload::DecodeSplitKv(
                    seismic_schedule::planning::providers::reduce_attention::DecodeAttentionConfig {
                        w_cap: Some(128),
                        g_tile: 4,
                        sg_width: 32,
                        num_sg: 4,
                        split_count: 4,
                        execution: seismic_schedule::planning::providers::reduce_attention::DecodeExecution::RegisterSplit(
                            seismic_schedule::OnlineSoftmaxDecodePlan::derive(Some(128), Some(4), 128, 32, 4, true).unwrap(),
                        ),
                    },
                ),
            ),
            diagnostic_label: label,
            launch_payload: seismic_schedule::planning::providers::LaunchPayloadSpec {
                launch_index,
                physical_spec: seismic_schedule::planner::PhysicalCandidateSpec {
                    id: "u".to_string(),
                    block_threads: 128,
                    subgroup_width: 32,
                    estimated_grid: [4, 1, 1],
                    smem_bytes: 0,
                    regs_per_thread: 32,
                    union_tax_extra_regs: 0,
                    compute: seismic_schedule::planner::ComputeDemand::vector_fp32(1.0),
                    link_us: 0.0,
                    global_bytes: 128,
                    l2_bytes: 0,
                    repeated_read_bytes: 0,
                    instruction_demand: Default::default(),
                    workgroup_traffic: None,
                    dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
                    launch_count: 1,
                },
                phases: vec![seismic_schedule::planning::providers::ExecutionPhaseSpec::single_launch(
                    0,
                    label,
                )],
            },
            local_layout: Default::default(),
            derived_fences: Vec::new(),
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            collective_hop_plans: Vec::new(),
        };

        // Even with `"reduce_attention_decode_split_kv"` (which contains `"reduce"`!),
        // launch 0 MUST be ProducerOrPartial and launch 1 MUST be ConsumerOrMerge.
        let u0 = make_unit("reduce_attention_decode_split_kv", 0);
        let u1 = make_unit("reduce_attention_decode_split_kv", 1);
        assert!(phase_role_filter_for_unit(&u0, 0, 2) == PhaseRoleFilter::ProducerOrPartial);
        assert!(phase_role_filter_for_unit(&u1, 1, 2) == PhaseRoleFilter::ConsumerOrMerge);

        // Renaming labels arbitrarily must produce identical classification.
        let r0 = make_unit("totally_renamed_merge_label", 0);
        let r1 = make_unit("totally_renamed_partial_label", 1);
        assert!(phase_role_filter_for_unit(&r0, 0, 2) == PhaseRoleFilter::ProducerOrPartial);
        assert!(phase_role_filter_for_unit(&r1, 1, 2) == PhaseRoleFilter::ConsumerOrMerge);
    }

    #[test]
    fn contraction_binding_requires_one_complete_scoped_handle_and_matching_operands() {
        use seismic_loop_ir::compute::to_loop_ir::LoweredContraction;
        let origin = |entry, stmt| SourceOrigin {
            entry_instance: EntryInstanceId(entry),
            stmt_id: StmtId(stmt),
        };
        let operands = [TensorId(10), TensorId(11)];
        let make = |stmt, reduction, carry, output| LoweredContraction {
            source_origin: origin(100, stmt),
            reduction_stmts: vec![StmtId(reduction), StmtId(reduction + 1)],
            operands,
            carry: ValId(carry),
            split_partial: None,
            split_partial_carry: None,
            split_partition_axis: None,
            split_partitions_param: None,
            split_merge_stmts: Vec::new(),
            output_body: None,
            guards: Vec::new(),
            output_tensor: Some(TensorId(output)),
        };
        // Both entries use local statement 5. Its numeric ID also collides
        // with the composed ID of the *other* contraction.
        let handles = [make(5, 10, 20, 30), make(6, 12, 21, 31)];
        let remap = HashMap::from([(StmtId(5), origin(1, 5)), (StmtId(6), origin(2, 5))]);
        let owners = [origin(2, 5)];
        let stmt_ids = HashSet::from([StmtId(10), StmtId(11), StmtId(12), StmtId(13)]);
        let bind = |handles: &[LoweredContraction], ids: &HashSet<StmtId>, operands| {
            bind_lowered_contraction(handles, &owners, Some(&remap), ids, operands, None)
                .map(|bound| (bound.carry, bound.output))
        };
        assert_eq!(
            bind(&handles, &stmt_ids, operands).unwrap(),
            (ValId(21), TensorId(31))
        );
        assert!(bind(&handles[..1], &stmt_ids, operands).is_err());
        assert!(bind(&handles, &HashSet::from([StmtId(12)]), operands).is_err());
        assert!(bind(&handles, &stmt_ids, [operands[1], operands[0]]).is_err());
        assert!(bind(
            &[handles[1].clone(), handles[1].clone()],
            &stmt_ids,
            operands
        )
        .is_err());
        let mut inline = handles[1].clone();
        inline.output_tensor = None;
        assert!(bind(&[inline], &stmt_ids, operands).is_err());

        let split = [LoweredContraction {
            split_partial: Some(TensorId(32)),
            split_partial_carry: Some(ValId(22)),
            split_partition_axis: Some(seismic_loop_ir::AxisId(8)),
            split_merge_stmts: vec![StmtId(14), StmtId(15)],
            ..handles[1].clone()
        }];
        let phase = |role, ids: &HashSet<StmtId>| {
            bind_lowered_contraction(&split, &owners, Some(&remap), ids, operands, Some(role))
                .map(|b| (b.carry, b.output))
        };
        let merge_ids = HashSet::from([StmtId(14), StmtId(15)]);
        assert_eq!(
            phase(SplitReduceRole::Partial, &stmt_ids).unwrap(),
            (ValId(22), TensorId(32)),
        );
        assert_eq!(
            phase(SplitReduceRole::Merge, &merge_ids).unwrap(),
            (ValId(21), TensorId(31)),
        );
        assert!(phase(SplitReduceRole::Partial, &merge_ids).is_err());
        assert!(phase(SplitReduceRole::Merge, &stmt_ids).is_err());
        assert!(phase(SplitReduceRole::Merge, &(&stmt_ids | &merge_ids)).is_err());
        assert!(bind(&split, &stmt_ids, operands).is_err());
    }

    #[test]
    fn routed_output_keeps_absorbed_scratch_store_with_its_contraction() {
        let mut bindings = StagedBindings::default();
        for (name, repr) in [("A", "bf16"), ("EDW", "q5k"), ("SDW", "q8g32s")] {
            bindings.reprs.insert(name.into(), seismic_lang::registry::representation(repr).unwrap());
        }
        for name in ["inject", "tier_down"] {
            bindings.optional_ports.insert(name.into(), false);
        }
        compile_for_device_with_regime(
            include_str!("../../../../engine/kernels/computations/routed.seismic"),
            "routed_output",
            &bindings,
            PrecisionContract::Exact,
            &test_metal_device_spec(9, true, Vec::new()),
            RowRegime::Decode,
        ).expect("shared scratch must be published before its pointwise consumer");
    }

    #[test]
    fn fissioned_load_follows_the_map_consumer_for_direct_and_split_producers() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::compute::OriginEffect;
        use seismic_loop_ir::{ControlScopeId, StorageAccess, StorageId};

        let origin = |id| SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(id),
        };
        let producer = origin(5);
        let consumer = origin(6);
        let scope = ControlScopeId(0);
        let scratch = TensorId(0);
        let output = TensorId(1);
        let index = vec![PureExpr::Const(ReferenceScalar::U32(0))];
        let value = ValId(42);
        let stmts = vec![
            (
                StmtId(10),
                Stmt::Store {
                    scope,
                    tensor: scratch,
                    indices: index.clone(),
                    value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                },
            ),
            (
                StmtId(11),
                Stmt::Load {
                    scope,
                    tensor: scratch,
                    indices: index.clone(),
                    dst: value,
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(12),
                Stmt::Store {
                    scope,
                    tensor: output,
                    indices: index,
                    value: PureExpr::Val(value),
                },
            ),
        ];
        let mut tensors = [scratch, output]
            .map(|tid| make_1d_tensor_decl(tid, StorageId(tid.0), 1, StorageAccess::DeviceReadWrite));
        tensors[0].role = TensorRole::Scratch;
        for split in [false, true] {
            let mut origins = LoweredOriginTable::default();
            origins.record_stmt(
                StmtId(10),
                LoweredStmtOrigin {
                    origin: producer,
                    role: if split {
                        OriginRole::SplitMerge
                    } else {
                        OriginRole::PrimaryCompute
                    },
                    effect: OriginEffect::ScratchWrite,
                },
            );
            origins.record_stmt(
                StmtId(11),
                LoweredStmtOrigin {
                    origin: producer,
                    role: OriginRole::ConsumerLoad,
                    effect: OriginEffect::ScratchRead,
                },
            );
            origins.record_stmt(
                StmtId(12),
                LoweredStmtOrigin {
                    origin: consumer,
                    role: OriginRole::PrimaryCompute,
                    effect: OriginEffect::ExternallyVisibleWrite,
                },
            );
            let phases = if split {
                vec![
                    (0, PhaseRoleFilter::ProducerOrPartial),
                    (1, PhaseRoleFilter::ConsumerOrMerge),
                ]
            } else {
                vec![(0, PhaseRoleFilter::All)]
            };
            let map = phases.len();
            let owners = HashMap::from([
                (producer, phases),
                (consumer, vec![(map, PhaseRoleFilter::All)]),
            ]);
            let remat = LoadRematContext::build(&tensors, &stmts, &origins, &owners, None);
            let slice = |launch| {
                slice_stmts_for_launch(&stmts, launch, &origins, &owners, None, &remat)
                    .unwrap()
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect::<Vec<_>>()
            };
            assert_eq!(slice(map - 1), [StmtId(10)]);
            assert_eq!(slice(map), [StmtId(11), StmtId(12)]);
        }
    }

    #[test]
    fn slice_stmts_for_launch_retains_setup_loads_and_pure_carry_for() {
        use seismic_loop_ir::compute::{OriginEffect, OriginRole};
        use seismic_loop_ir::{AxisId, Block, ControlScopeId, PureExpr, Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId};

        let origin_a = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(100),
        };
        let origin_b = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(200),
        };
        let mut origin_to_launches: HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>> =
            HashMap::new();
        origin_to_launches.insert(origin_a, vec![(0, PhaseRoleFilter::All)]);
        origin_to_launches.insert(origin_b, vec![(1, PhaseRoleFilter::All)]);

        let load_val = ValId(118);
        let cond_val = ValId(119);
        let carry_val = ValId(20);
        let stmts = vec![(
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(0),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(8),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: Vec::new(),
                    stmts: vec![
                        // Side-effect-free setup load (no direct owner) used by both launches.
                        (
                            StmtId(2),
                            Stmt::Load {
                                scope: ControlScopeId(0),
                                dst: load_val,
                                tensor: TensorId(0),
                                indices: vec![PureExpr::Axis(AxisId(0))],
                                dtype: DType::U32,
                                component: None,
                            },
                        ),
                        // Pure setup Let depending on load_val.
                        (
                            StmtId(3),
                            Stmt::Let {
                                dst: cond_val,
                                dtype: DType::Bool,
                                expr: PureExpr::Val(load_val),
                            },
                        ),
                        // Pure carry reduction For (no stores, no owner) defining carry_val.
                        (
                            StmtId(4),
                            Stmt::For {
                                domain: WorkDomainId(1),
                                axis: AxisId(1),
                                start: SymExpr::Const(0),
                                end: SymExpr::Const(4),
                                step: SymExpr::Const(1),
                                parallel: false,
                                carries: vec![(
                                    carry_val,
                                    DType::U32,
                                    PureExpr::Val(load_val),
                                    PureExpr::Val(carry_val),
                                )],
                                body: Block {
                                    scope: ControlScopeId(0),
                                    domain: WorkDomainId(1),
                                    params: Vec::new(),
                                    stmts: Vec::new(),
                                    yields: Vec::new(),
                                    local_scratches: Vec::new(),
                                },
                            },
                        ),
                        // Launch 0 store.
                        (
                            StmtId(5),
                            Stmt::Store {
                                scope: ControlScopeId(0),
                                tensor: TensorId(1),
                                indices: vec![PureExpr::Val(load_val)],
                                value: PureExpr::Val(load_val),
                            },
                        ),
                        // Launch 1 store referencing both cond_val (via load_val) and carry_val.
                        (
                            StmtId(6),
                            Stmt::If {
                                cond: PureExpr::Val(cond_val),
                                then_block: Block {
                                    scope: ControlScopeId(1),
                                    domain: WorkDomainId(0),
                                    params: Vec::new(),
                                    stmts: vec![(
                                        StmtId(7),
                                        Stmt::Store {
                                            scope: ControlScopeId(1),
                                            tensor: TensorId(2),
                                            indices: vec![PureExpr::Val(carry_val)],
                                            value: PureExpr::Val(load_val),
                                        },
                                    )],
                                    yields: Vec::new(),
                                    local_scratches: Vec::new(),
                                },
                                else_block: Block {
                                    scope: ControlScopeId(2),
                                    domain: WorkDomainId(0),
                                    params: Vec::new(),
                                    stmts: Vec::new(),
                                    yields: Vec::new(),
                                    local_scratches: Vec::new(),
                                },
                                joins: Vec::new(),
                            },
                        ),
                    ],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
            },
        )];

        let mut origins = LoweredOriginTable::default();
        origins.record_stmt(
            StmtId(5),
            LoweredStmtOrigin {
                origin: origin_a,
                role: OriginRole::PrimaryCompute,
                effect: OriginEffect::ExternallyVisibleWrite,
            },
        );
        origins.record_stmt(
            StmtId(7),
            LoweredStmtOrigin {
                origin: origin_b,
                role: OriginRole::PrimaryCompute,
                effect: OriginEffect::ExternallyVisibleWrite,
            },
        );

        let mk_decl = |id: u32, sid: u32, role: TensorRole, access: seismic_loop_ir::StorageAccess| {
            TensorDecl {
                id: TensorId(id),
                role,
                view: seismic_loop_ir::PhysicalView {
                    storage: seismic_loop_ir::StorageId(sid),
                    repr: seismic_lang::registry::dense(DType::U32),
                    decoded_dtype: DType::U32,
                    extents: vec![SymExpr::Const(8)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access,
                    slab: None,
                },
            }
        };
        let tensors = vec![
            mk_decl(0, 0, TensorRole::Input, seismic_loop_ir::StorageAccess::DeviceRead),
            mk_decl(1, 1, TensorRole::Output, seismic_loop_ir::StorageAccess::DeviceReadWrite),
            mk_decl(2, 2, TensorRole::Output, seismic_loop_ir::StorageAccess::DeviceReadWrite),
        ];
        let remat_ctx =
            LoadRematContext::build(&tensors, &stmts, &origins, &origin_to_launches, None);

        let sliced =
            slice_stmts_for_launch(&stmts, 1, &origins, &origin_to_launches, None, &remat_ctx)
                .expect("read-only setup load with zero writes to StorageId(0) must succeed");
        let mut defs = HashSet::new();
        let mut uses = HashSet::new();
        for (_, s) in &sliced {
            collect_stmt_defs_and_uses(s, &mut defs, &mut uses);
        }
        assert!(
            defs.contains(&load_val),
            "launch 1 must retain setup Stmt::Load for {load_val:?}"
        );
        assert!(
            defs.contains(&cond_val),
            "launch 1 must retain setup Stmt::Let for {cond_val:?}"
        );
        assert!(
            defs.contains(&carry_val),
            "launch 1 must retain pure carry Stmt::For for {carry_val:?}"
        );
        for u in &uses {
            assert!(
                defs.contains(u),
                "every used ValId in sliced launch 1 must be defined locally; missing {u:?}"
            );
        }
    }

    #[test]
    fn slice_stmts_for_launch_rejects_load_rematerialization_after_intervening_write() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::compute::{OriginEffect, OriginRole};
        use seismic_loop_ir::{
            AxisId, Block, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, Stmt,
            StmtId, StorageAccess, StorageId, SymExpr, TensorId, ValId, WorkDomainId,
        };

        let origin_a = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(100),
        };
        let origin_b = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(200),
        };
        let mut origin_to_launches: HashMap<SourceOrigin, Vec<(usize, PhaseRoleFilter)>> =
            HashMap::new();
        origin_to_launches.insert(origin_a, vec![(0, PhaseRoleFilter::All)]);
        origin_to_launches.insert(origin_b, vec![(1, PhaseRoleFilter::All)]);

        let mk_decl = |id: u32, sid: u32, role: TensorRole, access: StorageAccess| TensorDecl {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(sid),
                repr: seismic_lang::registry::dense(DType::U32),
                decoded_dtype: DType::U32,
                extents: vec![SymExpr::Const(8)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access,
                slab: None,
            },
        };

        let mut origins = LoweredOriginTable::default();
        origins.record_stmt(
            StmtId(5),
            LoweredStmtOrigin {
                origin: origin_a,
                role: OriginRole::PrimaryCompute,
                effect: OriginEffect::ExternallyVisibleWrite,
            },
        );
        origins.record_stmt(
            StmtId(6),
            LoweredStmtOrigin {
                origin: origin_b,
                role: OriginRole::PrimaryCompute,
                effect: OriginEffect::ExternallyVisibleWrite,
            },
        );

        let t_val = ValId(10);
        let new_val = PureExpr::Const(ReferenceScalar::U32(99));

        // 1. Direct intervening write: `t = load X; [L0] store X = new; [L1] store Y = t` -> FAIL CLOSED.
        let direct_stmts = vec![
            (
                StmtId(2),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: t_val,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    dtype: DType::U32,
                    component: None,
                },
            ),
            (
                StmtId(5),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: new_val.clone(),
                },
            ),
            (
                StmtId(6),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(t_val),
                },
            ),
        ];
        let direct_tensors = vec![
            mk_decl(0, 0, TensorRole::InOut, StorageAccess::DeviceReadWrite),
            mk_decl(1, 1, TensorRole::Output, StorageAccess::DeviceReadWrite),
        ];
        let direct_ctx = LoadRematContext::build(
            &direct_tensors,
            &direct_stmts,
            &origins,
            &origin_to_launches,
            None,
        );
        let direct_err = slice_stmts_for_launch(
            &direct_stmts,
            1,
            &origins,
            &origin_to_launches,
            None,
            &direct_ctx,
        )
        .expect_err("rematerializing Load X after intervening Store X must fail closed");
        assert!(
            format!("{direct_err:?}").contains("same storage"),
            "unexpected error for direct write falsifier: {direct_err:?}"
        );

        // 2. Aliased view write: `t = load X (StorageId 0); [L0] store X_alias (StorageId 0) = new; [L1] store Y = t` -> FAIL CLOSED.
        let alias_stmts = vec![
            direct_stmts[0].clone(),
            (
                StmtId(5),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: new_val.clone(),
                },
            ),
            direct_stmts[2].clone(),
        ];
        let alias_tensors = vec![
            mk_decl(0, 0, TensorRole::Input, StorageAccess::DeviceReadWrite),
            mk_decl(1, 1, TensorRole::Output, StorageAccess::DeviceReadWrite),
            mk_decl(2, 0, TensorRole::InOut, StorageAccess::DeviceReadWrite),
        ];
        let alias_ctx = LoadRematContext::build(
            &alias_tensors,
            &alias_stmts,
            &origins,
            &origin_to_launches,
            None,
        );
        slice_stmts_for_launch(
            &alias_stmts,
            1,
            &origins,
            &origin_to_launches,
            None,
            &alias_ctx,
        )
        .expect_err("rematerializing Load X after intervening Store to aliased StorageId(0) must fail closed");

        // 3. Pure carry `For` reading X: `c = for k { v = load X[k]; ... }; [L0] store X = new; [L1] store Y = c` -> FAIL CLOSED.
        let elem_val = ValId(20);
        let carry_val = ValId(21);
        let for_stmts = vec![
            (
                StmtId(3),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: AxisId(1),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(4),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![(
                        carry_val,
                        DType::U32,
                        PureExpr::Const(ReferenceScalar::U32(0)),
                        PureExpr::Val(elem_val),
                    )],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: Vec::new(),
                        stmts: vec![(
                            StmtId(4),
                            Stmt::Load {
                                scope: ControlScopeId(1),
                                dst: elem_val,
                                tensor: TensorId(0),
                                indices: vec![PureExpr::Axis(AxisId(1))],
                                dtype: DType::U32,
                                component: None,
                            },
                        )],
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                },
            ),
            direct_stmts[1].clone(),
            (
                StmtId(6),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(carry_val),
                },
            ),
        ];
        let for_ctx = LoadRematContext::build(
            &direct_tensors,
            &for_stmts,
            &origins,
            &origin_to_launches,
            None,
        );
        slice_stmts_for_launch(&for_stmts, 1, &origins, &origin_to_launches, None, &for_ctx)
            .expect_err("rematerializing carry For reading X after intervening Store X must fail closed");

        // 4. Pure `If` reading X: `v = if true { load X } else { 0 }; [L0] store X = new; [L1] store Y = v` -> FAIL CLOSED.
        let join_val = ValId(30);
        let if_load_val = ValId(31);
        let if_stmts = vec![
            (
                StmtId(3),
                Stmt::If {
                    cond: PureExpr::Const(ReferenceScalar::Bool(true)),
                    then_block: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(0),
                        params: Vec::new(),
                        stmts: vec![(
                            StmtId(4),
                            Stmt::Load {
                                scope: ControlScopeId(1),
                                dst: if_load_val,
                                tensor: TensorId(0),
                                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                dtype: DType::U32,
                                component: None,
                            },
                        )],
                        yields: vec![RegionValue::Scalar(PureExpr::Val(if_load_val), DType::U32)],
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(0),
                        params: Vec::new(),
                        stmts: Vec::new(),
                        yields: vec![RegionValue::Scalar(
                            PureExpr::Const(ReferenceScalar::U32(0)),
                            DType::U32,
                        )],
                        local_scratches: Vec::new(),
                    },
                    joins: vec![(
                        RegionParam::Scalar(join_val, DType::U32),
                        RegionValue::Scalar(PureExpr::Val(if_load_val), DType::U32),
                        RegionValue::Scalar(PureExpr::Const(ReferenceScalar::U32(0)), DType::U32),
                    )],
                },
            ),
            direct_stmts[1].clone(),
            (
                StmtId(6),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(join_val),
                },
            ),
        ];
        let if_ctx = LoadRematContext::build(
            &direct_tensors,
            &if_stmts,
            &origins,
            &origin_to_launches,
            None,
        );
        slice_stmts_for_launch(&if_stmts, 1, &origins, &origin_to_launches, None, &if_ctx)
            .expect_err("rematerializing pure If reading X after intervening Store X must fail closed");

        // 5. Read-only X (StorageId 0) with intervening write to disjoint Z (StorageId 2) -> SUCCEEDS.
        let readonly_stmts = vec![
            direct_stmts[0].clone(),
            (
                StmtId(5),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: new_val,
                },
            ),
            direct_stmts[2].clone(),
        ];
        let readonly_tensors = vec![
            mk_decl(0, 0, TensorRole::Input, StorageAccess::DeviceRead),
            mk_decl(1, 1, TensorRole::Output, StorageAccess::DeviceReadWrite),
            mk_decl(2, 2, TensorRole::Output, StorageAccess::DeviceReadWrite),
        ];
        let readonly_ctx = LoadRematContext::build(
            &readonly_tensors,
            &readonly_stmts,
            &origins,
            &origin_to_launches,
            None,
        );
        let sliced = slice_stmts_for_launch(
            &readonly_stmts,
            1,
            &origins,
            &origin_to_launches,
            None,
            &readonly_ctx,
        )
        .expect("read-only X with no writes to StorageId(0) must still succeed");
        assert_eq!(sliced.len(), 2, "launch 1 should keep Load X and Store Y");

        // 6. Strictly-before producer write: `[L0] store X = produced; t = load X; [L1] store Y = t` -> SUCCEEDS.
        let producer_before_stmts = vec![
            direct_stmts[1].clone(),
            direct_stmts[0].clone(),
            direct_stmts[2].clone(),
        ];
        let producer_before_ctx = LoadRematContext::build(
            &direct_tensors,
            &producer_before_stmts,
            &origins,
            &origin_to_launches,
            None,
        );
        let sliced_before = slice_stmts_for_launch(
            &producer_before_stmts,
            1,
            &origins,
            &origin_to_launches,
            None,
            &producer_before_ctx,
        )
        .expect("load after strictly-preceding launch 0 write to X must succeed in launch 1");
        assert_eq!(sliced_before.len(), 2);

        // 7. Strictly-after overwrite by later launch: `t = load X; [L0] store Y = t; [L1] store X = new` -> SUCCEEDS.
        let overwrite_after_stmts = vec![
            direct_stmts[0].clone(),
            (
                StmtId(5),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(t_val),
                },
            ),
            (
                StmtId(6),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Const(ReferenceScalar::U32(99)),
                },
            ),
        ];
        let overwrite_after_ctx = LoadRematContext::build(
            &direct_tensors,
            &overwrite_after_stmts,
            &origins,
            &origin_to_launches,
            None,
        );
        let sliced_after = slice_stmts_for_launch(
            &overwrite_after_stmts,
            0,
            &origins,
            &origin_to_launches,
            None,
            &overwrite_after_ctx,
        )
        .expect("load in launch 0 before strictly-later launch 1 write to X must succeed");
        assert_eq!(sliced_after.len(), 2);
    }

    fn make_test_lowered_for_grouping(
        tensors: Vec<TensorDecl>,
        stmts: Vec<(StmtId, Stmt)>,
        work_domains: Vec<seismic_loop_ir::WorkDomainRecord>,
    ) -> seismic_loop_ir::compute::to_loop_ir::LoweredComputation {
        use seismic_loop_ir::{Block, ControlScopeId, LoopProgram, PrecisionContract};
        let program = LoopProgram {
            source_hash: 0,
            precision: PrecisionContract::Exact,
            params: Vec::new(),
            tensors,
            work_domains,
            use_edges: Vec::new(),
            body: Block {
                domain: WorkDomainId(0),
                scope: ControlScopeId(0),
                params: Vec::new(),
                local_scratches: Vec::new(),
                stmts,
                yields: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
        };
        seismic_loop_ir::compute::to_loop_ir::LoweredComputation {
            disjoint_segments: Default::default(),
            extent_bounds: Vec::new(),
            program,
            ring_tensors: HashMap::new(),
            ring_boundaries: HashMap::new(),
            ring_payloads: Vec::new(),
            lease_param_scalars: HashMap::new(),
            publications: Vec::new(),
            collectives: Vec::new(),
            origins: LoweredOriginTable::default(),
            planned_online_softmax: Vec::new(),
            fissioned_matrix_scans: HashMap::new(),
            planned_flash_attention: Vec::new(),
            contractions: Vec::new(),
        }
    }

    #[test]
    fn dispatch_preserves_protocol_boundaries_and_source_ordinals_across_backward_edges() {
        use seismic_schedule::{
            PageProtocolNode, PlanBuilder, PlanOptimality, ProtocolNode, ResourceBudget,
            SlotRingLayout, StepEdgeKind,
        };

        let ir = make_test_lowered_for_grouping(vec![], vec![], vec![]);
        let protocol = |slot, generation| ProtocolNode {
            slot_tensor: TensorId(slot),
            stamp_expr: PureExpr::Val(ValId(0)),
            generation,
            slot_layout: SlotRingLayout::default(),
            failure_tensor: None,
            cancel_supported: true,
            slot_reusable_while_issued: false,
            on_success: ir.program.body.clone(),
            on_failure: ir.program.body.clone(),
        };
        let budget = ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        let grid = || DispatchGrid::Direct(std::array::from_fn(|_| SymExpr::Const(1)));
        let push = |builder: &mut PlanBuilder<'_>| builder
            .push_kernel(ScheduledGraph { nodes: vec![] }, grid(), [32, 1, 1], budget)
            .unwrap();
        let mut builder = PlanBuilder::new(&ir.program, test_cuda_device_spec(86));
        // Source ordinal zero is the consumer. Issuing it before the page and
        // host actions would observe uninitialized data.
        let consumer = push(&mut builder);
        let producer = push(&mut builder);
        let publish = builder.push_host_publish(protocol(10, 1));
        let request = builder.push_request_pages(PageProtocolNode::new(protocol(11, 2), 2));
        let ready = builder.push_await_pages(PageProtocolNode::new(protocol(11, 2), 2));
        let wait = builder.push_host_wait(protocol(10, 1));
        builder.push_edge(producer, publish, StepEdgeKind::Data);
        builder.push_edge(producer, request, StepEdgeKind::Data);
        builder.push_edge(wait, consumer, StepEdgeKind::Data);
        builder.push_edge(ready, consumer, StepEdgeKind::Data);
        let artifact = builder.finish(PlanOptimality::ExactWithinDomain { treewidth: 1, states: 1 }).unwrap();
        let (kernels, steps, indirect) = dispatch_steps("host_and_page", &artifact).unwrap();
        assert_eq!(kernels.len(), 2);
        assert!(indirect.is_empty());
        assert!(matches!(steps.as_slice(), [
            DispatchStepOp::Kernel { step_node: first, launch_index: 1 },
            DispatchStepOp::HostPublish { step_node: p, .. },
            DispatchStepOp::RequestPages { step_node: r, .. },
            DispatchStepOp::AwaitPages { step_node: a, .. },
            DispatchStepOp::HostWait { step_node: w, .. },
            DispatchStepOp::Kernel { step_node: last, launch_index: 0 },
        ] if [*first, *p, *r, *a, *w, *last] == [producer, publish, request, ready, wait, consumer]));

        let mut cuda_in_dispatch = PlanBuilder::new(&ir.program, test_cuda_device_spec(86));
        let wait_node = cuda_in_dispatch
            .push_kernel_with_in_dispatch_wait(
                ScheduledGraph { nodes: vec![] },
                grid(),
                [32, 1, 1],
                budget,
                protocol(12, 1),
            )
            .unwrap();
        let cuda_artifact = cuda_in_dispatch
            .finish(PlanOptimality::ExactWithinDomain { treewidth: 1, states: 1 })
            .unwrap();
        let (cuda_kernels, cuda_steps, _) =
            dispatch_steps("cuda_in_dispatch_wait", &cuda_artifact).unwrap();
        assert_eq!(cuda_kernels.len(), 1);
        assert!(cuda_kernels[0].in_dispatch_wait().is_some());
        assert!(matches!(
            cuda_steps.as_slice(),
            [DispatchStepOp::Kernel { step_node, launch_index: 0 }] if *step_node == wait_node
        ));

        let mut unsupported = PlanBuilder::new(
            &ir.program, crate::compile_bridge::vulkan_device_spec_from_props(None),
        );
        unsupported.push_kernel_with_in_dispatch_wait(
            ScheduledGraph { nodes: vec![] }, grid(), [32, 1, 1], budget, protocol(12, 1),
        ).unwrap();
        let artifact = unsupported.finish(PlanOptimality::ExactWithinDomain { treewidth: 1, states: 1 }).unwrap();
        assert!(matches!(dispatch_steps("unsupported", &artifact),
            Err(CompilationError::Codegen(CompileBridgeError::UnsupportedProtocolNode { kind: "InDispatchWait", .. }))));
    }

    fn make_1d_tensor_decl(
        id: TensorId,
        storage: seismic_loop_ir::StorageId,
        extent: i64,
        access: seismic_loop_ir::StorageAccess,
    ) -> TensorDecl {
        TensorDecl {
            id,
            role: TensorRole::Output,
            view: seismic_loop_ir::PhysicalView {
                storage,
                repr: seismic_lang::registry::dense(DType::F32),
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(extent)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access,
                slab: None,
            },
        }
    }

    fn make_wd(id: u32, kind: seismic_loop_ir::WorkDomainKind) -> seismic_loop_ir::WorkDomainRecord {
        seismic_loop_ir::WorkDomainRecord {
            id: WorkDomainId(id),
            kind,
            has_observable_side_effect: true,
            status: seismic_loop_ir::WorkDomainStatus::Unassigned,
        }
    }

    #[test]
    fn checked_launch_owns_dead_helper_in_ordered_and_split_scopes() {
        let target = test_baseline_cpu_device_spec(CpuArchKind::Aarch64, 4, "aarch64-neon-nodot");
        let compile = |source: &str| {
            compile_cached_entry(
                source, "probe", &StagedBindings::default(), PrecisionContract::Exact,
                &target, &ScheduleProgramOptions::for_device(&target),
                Arc::new(ValidatedIndexCache::new()),
            ).unwrap_or_else(|e| panic!("{source}: {e}"))
        };
        for source in [
            crate::execution::dispatch::CHECKED_PREFIX_SOURCE,
            "exact fn probe<dim T>(bits: &[T] u32, dst: &mut [1] u32) where T <= 32 {
                let packed: u32 = reduce(BitOr) for row in 1..T {
                    bits[row] << (2u32 * u32(row))
                };
                dst[0] = packed;
            }",
            "fn probe(dst: &mut [2] i32, d: i32) {
                for i in 0..2 {
                    dst[i] = 7;
                    if d != 1 { let unused = 42 / d; }
                }
                dst[1] = 9;
            }",
        ] {
            let compiled = compile(source);
            let [StepNode::Kernel(kernel)] = compiled.artifact().step_graph().nodes() else {
                panic!("expected one checked control launch for {source}");
            };
            assert!(kernel.has_checks());
            assert_eq!(kernel.block(), [1; 3]);
        }

        let compiled = compile(
            "fn probe(x: &[65] i32, d: i32) -> [65] i32 {
                let unused = 42 / d;
                par for i in 0..65 { x[i] }
            }",
        );
        let [StepNode::Kernel(check), StepNode::Kernel(map)] =
            compiled.artifact().step_graph().nodes() else {
                panic!("standalone check must precede the output map");
            };
        assert!(check.has_checks());
        assert!(!map.has_checks());
    }

    #[test]
    fn checked_parallel_mutation_has_a_separate_success_launch() {
        use crate::execution::step_graph::builder::{plan_region_entries, RegionEntrySourceSpec};
        use seismic_schedule::planner::{DecisionOutcome, MissingServiceRates, PlanObligation};
        // Worker publication needs no device barrier. Prove that directly:
        // even a barrier-free check still needs predicate and exit pricing.
        let workers = test_baseline_cpu_device_spec(CpuArchKind::Aarch64, 4, "checked-worker-pool")
            .calibrate_fixture(|_| Ok(1.0)).unwrap();
        for (source, _) in crate::execution::dispatch::CHECKED_PARALLEL_MUTATIONS {
            let staged = plan_region_entries(&[RegionEntrySourceSpec {
                source, entry_name: "probe".into(), bindings: StagedBindings::default(),
                precision: PrecisionContract::Exact, port_wires: Vec::new(),
                barrier_flags: Default::default(), shared_input_key: None,
                parallel_domain: Default::default(), resource_estimate: Default::default(),
            }], RowRegime::General, 1, &workers, &PrecisionContract::Exact, &BTreeMap::new(), None)
                .unwrap_or_else(|e| panic!("{source}: {e:?}"));
            assert!(!staged.winning_dag.nodes.is_empty());
            for node in &staged.winning_dag.nodes {
                assert_eq!(node.launch.dynamic_barriers_per_cta.count(), Some(0), "{source}: {}", node.id);
                assert_eq!(node.launch.instruction_demand.subgroup_barriers.count(), Some(0), "{source}: {}", node.id);
            }
            let DecisionOutcome::NeedsEvidence(gaps) = staged.decision.outcome() else {
                panic!("dynamic predicate has no measured exit service: {source}");
            };
            assert!(gaps.iter().any(|gap| matches!(gap,
                PlanObligation::Unpriced { missing, .. } if missing.contains(MissingServiceRates::UNSUPPORTED)
            )), "{source}: {gaps:?}");
            assert!(staged.decision.authorize(&staged.winning_dag.id).is_err());
        }
        for target in [
            test_baseline_cpu_device_spec(CpuArchKind::X86_64, 16, "checked-versions"),
            test_cuda_device_spec(120),
        ] {
            for (src, count) in crate::execution::dispatch::CHECKED_PARALLEL_MUTATIONS {
                let compiled = compile_cached_entry(
                    src, "probe", &StagedBindings::default(), PrecisionContract::Exact,
                    &target, &ScheduleProgramOptions::for_device(&target),
                    Arc::new(ValidatedIndexCache::new()),
                ).unwrap_or_else(|e| panic!("{src}: {e}"));
                let checked = compiled.artifact().step_graph().nodes().iter().filter_map(|n| {
                    if let StepNode::Kernel(k) = n { Some(k.has_checks()) } else { None }
                }).collect::<Vec<_>>();
                if count == 65 {
                    assert_eq!(checked, [true, false, false]);
                } else {
                    assert_eq!(checked, [false, true, false, false]);
                }
            }
        }
    }

    #[test]
    fn checked_launch_preserves_scalar_and_private_map_verdicts() {
        let target = test_cuda_device_spec(120);
        assert!(target.has_pdl());
        for (source, dynamic, parallel) in [
            ("fn sample(x: Index<8>) -> Index<2> { x }", true, false),
            ("fn sample(x: Index<2>) -> Index<8> { x }", false, false),
            ("fn sample(x: &[65] u64) -> [65] Index<4> { par for i in 0..65 { x[i] } }", true, true),
        ] {
            let compiled = compile_cached_entry(
                source, "sample", &StagedBindings::default(), PrecisionContract::Exact,
                &target, &ScheduleProgramOptions::for_device(&target),
                Arc::new(ValidatedIndexCache::new()),
            ).unwrap_or_else(|e| panic!("{source}: {e}"));
            let [StepNode::Kernel(kernel)] = compiled.artifact().step_graph().nodes() else {
                panic!("expected a single {source} launch");
            };
            assert_eq!(kernel.has_checks(), dynamic);
            assert_eq!(compiled.dispatch_layout().check_status_ordinal.is_some(), dynamic);
            if dynamic {
                assert!(kernel.sync_protocol().pdl.is_none());
                if parallel {
                    assert!(kernel.coordinate_map().bindings.iter().any(|(_, binding)|
                        matches!(binding, seismic_schedule::AxisBinding::CtaTiled { .. })));
                } else {
                    assert_eq!(kernel.block(), [1; 3]);
                    assert_eq!(kernel.grid(), &DispatchGrid::Direct([1; 3].map(SymExpr::Const)));
                }
            }
        }
    }

    #[test]
    fn checked_launch_requires_a_proven_barrier_free_body() {
        use seismic_loop_ir::WorkDomainKind;
        let stmts = vec![(StmtId(1), Stmt::Check { cond: PureExpr::Val(ValId(1)), code: 1 })];
        let ir = make_test_lowered_for_grouping(
            vec![], stmts.clone(), vec![make_wd(0, WorkDomainKind::StraightLine)],
        );
        let effects = checked::Effects::of(&stmts);
        let group = plan_parallel_or_control_launch_groups(
            &ir, stmts, vec![WorkDomainId(0)], 32, 32, [u32::MAX; 3], None, None,
        ).unwrap().groups.remove(0);
        use seismic_schedule::planner::EventDemand;
        for barriers in [EventDemand::Unresolved, EventDemand::Conditional(0), EventDemand::Exact(1), EventDemand::Exact(0)] {
            let mut alt = make_map_alt("checked", 1, 0);
            alt.physical_spec.dynamic_barriers_per_cta = barriers;
            let payload = alt.launch_payloads().remove(0);
            let mut launch = ResolvedLaunchPayload::from_owned(
                alt, payload, Default::default(), Vec::new(), group.grid.clone(),
            );
            assert_eq!(effects.admit(&mut launch, &group.graph, false).is_ok(), barriers == EventDemand::Exact(0));
        }
    }

    #[test]
    fn unchecked_launch_fission_owns_nested_stores_once() {
        let source = "fn probe(x: &mut [2, 3] f32, y: &mut [2, 3] f32) {
            par for (i, j) in (0..2, 0..3) {
                y[i, j] = x[i, j];
                x[i, j] = 0.0;
            }
        }";
        let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
        let mono = monomorphize_entry(
            &checked, "probe", StagedBindings::default(), PrecisionContract::Exact,
        ).unwrap();
        let computation = lift_monomorphized_entry(&mono).unwrap().program;
        let original = Arc::new(
            seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir_with_meta(
                &computation,
            ).unwrap()
        );
        assert!(!original.origins.has_checks());
        let [root] = original.program.body.stmts.as_slice() else { panic!("one parallel map") };
        let piece = |launch_unit_idx: usize| {
            let mut part = root.clone();
            let Stmt::For { body, .. } = &mut part.1 else { panic!("outer axis") };
            let inner = &mut body.stmts.iter_mut()
                .find(|(_, s)| matches!(s, Stmt::For { .. })).unwrap().1;
            let Stmt::For { body, .. } = inner else { panic!("inner axis") };
            let mut stores = 0;
            body.stmts.retain(|(_, stmt)| {
                if !matches!(stmt, Stmt::Store { .. }) { return true; }
                stores += 1;
                stores == launch_unit_idx + 1
            });
            assert_eq!(stores, 2);
            SlicedLaunchPlan {
                arithmetic: Default::default(), launch_unit_idx, split_role: None,
                stmts: vec![part], domains: Vec::new(),
            }
        };
        let mut slices = [piece(0), piece(1)];
        let bound = checked::bind_slices(&original, &mut slices).unwrap();
        let mut seen = HashSet::new();
        for (piece, slice) in bound.program.body.stmts.iter().zip(&slices) {
            assert_eq!(piece, &slice.stmts[0]);
            let mut ids = Vec::new();
            collect_all_stmt_ids_in_stmt(piece.0, &piece.1, &mut ids);
            assert!(ids.into_iter().all(|id| seen.insert(id)));
        }
        assert_eq!(bound.program.body.stmts.len(), 2);
        assert!(checked::bind_slices(&original, &mut [piece(0), piece(0)]).is_err());
        assert!(checked::bind_slices(&original, &mut [piece(1), piece(1)]).is_err());
    }

    #[test]
    fn checked_launch_fission_owns_exact_parallel_bodies() {
        let source = "fn probe(x: &[65] u64) -> [65] Index<4> {
            par for i in 0..65 { x[i] }
        }";
        let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
        let mono = monomorphize_entry(
            &checked, "probe", StagedBindings::default(), PrecisionContract::Exact,
        ).unwrap();
        let computation = lift_monomorphized_entry(&mono).unwrap().program;
        let original = Arc::new(
            seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir_with_meta(
                &computation,
            ).unwrap()
        );
        assert!(original.origins.has_checks());
        let [root] = original.program.body.stmts.as_slice() else { panic!("one parallel map") };
        let piece = |launch_unit_idx: usize| {
            let mut part = root.clone();
            let Stmt::For { body, .. } = &mut part.1 else { panic!("missing parallel map") };
            body.stmts.retain(|(_, stmt)| match stmt {
                Stmt::Check { .. } => launch_unit_idx == 0,
                Stmt::Store { .. } => launch_unit_idx == 1,
                _ => true,
            });
            SlicedLaunchPlan {
                arithmetic: Default::default(), launch_unit_idx, split_role: None,
                stmts: vec![part], domains: Vec::new(),
            }
        };
        let mut slices = [piece(0), piece(1)];
        let bound = checked::bind_slices(&original, &mut slices).unwrap();
        let [first, second] = bound.program.body.stmts.as_slice() else { panic!("two projections") };
        assert_ne!(first.0, second.0);
        assert_eq!(first, &slices[0].stmts[0]);
        assert_eq!(second, &slices[1].stmts[0]);
        assert_eq!(bound.origins.stmt_origin(second.0), original.origins.stmt_origin(root.0));
        assert!(checked::bind_slices(&original, &mut [piece(1), piece(0)]).is_err());
        assert!(checked::bind_slices(&original, &mut [piece(0), piece(0)]).is_err());
        let mut changed = piece(1);
        let Stmt::For { end, .. } = &mut changed.stmts[0].1 else { unreachable!() };
        *end = SymExpr::Const(1);
        assert!(checked::bind_slices(&original, &mut [piece(0), changed]).is_err());
    }

    #[test]
    fn checked_launch_rejects_shared_writes_and_cross_lane_reads() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{AxisId, ControlScopeId, StorageAccess, StorageId, WorkDomainKind};
        let axis = AxisId(0);
        let scope = ControlScopeId(0);
        let domain = WorkDomainId(1);
        let tid = TensorId(0);
        let mut output = make_1d_tensor_decl(tid, StorageId(0), 64, StorageAccess::DeviceReadWrite);
        let group = |tensor: TensorDecl, index: PureExpr| {
            let mut body = make_test_lowered_for_grouping(vec![], vec![], vec![]).program.body;
            body.domain = domain;
            body.stmts = vec![
                (StmtId(1), Stmt::Check { cond: PureExpr::Val(ValId(1)), code: 1 }),
                (StmtId(2), Stmt::Store {
                    scope, tensor: tid, indices: vec![PureExpr::Axis(axis)],
                    value: PureExpr::Const(ReferenceScalar::F32(0)),
                }),
                (StmtId(3), Stmt::Load {
                    scope, dst: ValId(2), tensor: tid, indices: vec![index],
                    dtype: DType::F32, component: None,
                }),
            ];
            let stmts = vec![(StmtId(0), Stmt::For {
                domain, axis, start: SymExpr::Const(0), end: SymExpr::Const(64),
                step: SymExpr::Const(1), parallel: true, carries: Vec::new(), body,
            })];
            let lowered = make_test_lowered_for_grouping(
                vec![tensor], stmts.clone(),
                vec![make_wd(0, WorkDomainKind::StraightLine), make_wd(1, WorkDomainKind::Parallel)],
            );
            plan_parallel_or_control_launch_groups(
                &lowered, stmts, vec![WorkDomainId(0), domain], 32, 32, [u32::MAX; 3], None, None,
            )
        };
        group(output.clone(), PureExpr::Axis(axis)).unwrap();
        let shared = PureExpr::Const(ReferenceScalar::U32(0));
        assert!(group(output.clone(), shared).unwrap_err().to_string().contains("participant-local"));
        output.role = TensorRole::InOut;
        assert!(group(output, PureExpr::Axis(axis)).unwrap_err().to_string().contains("private storage"));
    }

    #[test]
    fn shifted_index_dependency_cannot_fuse_into_same_cta() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            AxisId, Block, ControlScopeId, PureBinaryOp, StorageAccess, StorageId, WorkDomainKind,
        };
        // Producer: par for i in 0..64 { A[i] = 1.0 }
        // Consumer: par for j in 0..64 { idx = (j + 1) % 64; v = A[idx]; B[j] = v }
        // Equal extents (64 == 64), but shifted-index dependency A[i] -> A[(j+1)%64]
        // MUST NOT fuse into the same CTA without a launch split / barrier.
        let tensors = vec![
            make_1d_tensor_decl(TensorId(0), StorageId(0), 64, StorageAccess::DeviceReadWrite),
            make_1d_tensor_decl(TensorId(1), StorageId(1), 64, StorageAccess::DeviceReadWrite),
        ];
        let prod_stmt = (
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    domain: WorkDomainId(1),
                    scope: ControlScopeId(0),
                    params: Vec::new(),
                    local_scratches: Vec::new(),
                    stmts: vec![(
                        StmtId(2),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(0),
                            indices: vec![PureExpr::Axis(AxisId(0))],
                            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                        },
                    )],
                    yields: Vec::new(),
                },
            },
        );
        let cons_stmt = (
            StmtId(3),
            Stmt::For {
                domain: WorkDomainId(2),
                axis: AxisId(1),
                start: SymExpr::Const(0),
                end: SymExpr::Const(64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    domain: WorkDomainId(2),
                    scope: ControlScopeId(0),
                    params: Vec::new(),
                    local_scratches: Vec::new(),
                    stmts: vec![
                        (
                            StmtId(4),
                            Stmt::DivRem {
                                dst: ValId(10),
                                is_rem: true,
                                lhs: PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Axis(AxisId(1))),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                                    dtype: DType::U32,
                                },
                                rhs: PureExpr::Const(ReferenceScalar::U32(64)),
                                dtype: DType::U32,
                            },
                        ),
                        (
                            StmtId(5),
                            Stmt::Load {
                                scope: ControlScopeId(0),
                                dst: ValId(11),
                                tensor: TensorId(0),
                                indices: vec![PureExpr::Val(ValId(10))],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            StmtId(6),
                            Stmt::Store {
                                scope: ControlScopeId(0),
                                tensor: TensorId(1),
                                indices: vec![PureExpr::Axis(AxisId(1))],
                                value: PureExpr::Val(ValId(11)),
                            },
                        ),
                    ],
                    yields: Vec::new(),
                },
            },
        );
        let wds = vec![
            make_wd(0, WorkDomainKind::StraightLine),
            make_wd(1, WorkDomainKind::Parallel),
            make_wd(2, WorkDomainKind::Parallel),
        ];
        let stmts = vec![prod_stmt, cons_stmt];
        let lowered = make_test_lowered_for_grouping(tensors, stmts.clone(), wds);
        let grouping = plan_parallel_or_control_launch_groups(
            &lowered,
            stmts,
            vec![WorkDomainId(0), WorkDomainId(1), WorkDomainId(2)],
            32,
            32,
            [u32::MAX; 3],
            None,
            None,
        )
        .expect("grouping must succeed and split shifted-index siblings");
        assert_eq!(
            grouping.groups.len(),
            2,
            "A[i] -> A[(i+1)%N] must NOT fuse into 1 CTA launch"
        );
        assert_eq!(grouping.inter_group_edge_count, 1);
        assert!(grouping.groups[0].graph.nodes[0]
            .work_domains
            .contains(&WorkDomainId(1)));
        assert!(grouping.groups[1].graph.nodes[0]
            .work_domains
            .contains(&WorkDomainId(2)));
    }

    #[test]
    fn setup_load_across_aliased_write_cannot_be_hoisted_as_pure_setup() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            AxisId, Block, ControlScopeId, StorageAccess, StorageId, WorkDomainKind,
        };
        // TensorId(0) and TensorId(1) alias the SAME StorageId(0)!
        // Top-level:
        //   v0 = Load(TensorId(0)[0])
        //   par for i in 0..32 { Store(TensorId(1)[i], v0) }
        // Because TensorId(1) writes StorageId(0), Load(TensorId(0)[0]) is NOT pure setup
        // and CANNOT be hoisted/replicated into every CTA of the parallel launch!
        let tensors = vec![
            make_1d_tensor_decl(TensorId(0), StorageId(0), 32, StorageAccess::DeviceReadWrite),
            make_1d_tensor_decl(TensorId(1), StorageId(0), 32, StorageAccess::DeviceReadWrite),
        ];
        let load_stmt = (
            StmtId(1),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(1),
                tensor: TensorId(0),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                dtype: DType::F32,
                component: None,
            },
        );
        let par_stmt = (
            StmtId(2),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(32),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    domain: WorkDomainId(1),
                    scope: ControlScopeId(0),
                    params: Vec::new(),
                    local_scratches: Vec::new(),
                    stmts: vec![(
                        StmtId(3),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(1),
                            indices: vec![PureExpr::Axis(AxisId(0))],
                            value: PureExpr::Val(ValId(1)),
                        },
                    )],
                    yields: Vec::new(),
                },
            },
        );
        let stmts = vec![load_stmt.clone(), par_stmt];
        let scope_mem = LaunchScopeMemory::build(&tensors, &stmts);
        assert!(
            !stmt_is_pure_launch_setup_in_scope(&load_stmt.1, &scope_mem),
            "Load from storage written via aliased TensorId MUST NOT be treated as pure setup"
        );
        let wds = vec![
            make_wd(0, WorkDomainKind::StraightLine),
            make_wd(1, WorkDomainKind::Parallel),
        ];
        let lowered = make_test_lowered_for_grouping(tensors, stmts.clone(), wds);
        let grouping = plan_parallel_or_control_launch_groups(
            &lowered,
            stmts,
            vec![WorkDomainId(0), WorkDomainId(1)],
            32,
            32,
            [u32::MAX; 3],
            None,
            None,
        )
        .expect("grouping must separate aliased load from parallel writer");
        assert_eq!(
            grouping.groups.len(),
            2,
            "aliased Load before parallel write must NOT be folded into the parallel launch"
        );
        assert_eq!(grouping.inter_group_edge_count, 1);
        assert!(matches!(
            grouping.groups[0].graph.nodes[0].kind,
            ScheduledNodeKind::ControlOrScalar { .. }
        ));
        assert!(matches!(
            grouping.groups[1].graph.nodes[0].kind,
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
        ));
    }

    #[test]
    fn disjoint_parallel_siblings_and_orphan_domain_fail_closed() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            AxisId, Block, ControlScopeId, StorageAccess, StorageId, WorkDomainKind,
        };
        let tensors = vec![
            make_1d_tensor_decl(TensorId(0), StorageId(0), 16, StorageAccess::DeviceReadWrite),
            make_1d_tensor_decl(TensorId(1), StorageId(1), 32, StorageAccess::DeviceReadWrite),
        ];
        let sib_a = (
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(16),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    domain: WorkDomainId(1),
                    scope: ControlScopeId(0),
                    params: Vec::new(),
                    local_scratches: Vec::new(),
                    stmts: vec![(
                        StmtId(2),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(0),
                            indices: vec![PureExpr::Axis(AxisId(0))],
                            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                        },
                    )],
                    yields: Vec::new(),
                },
            },
        );
        let sib_b = (
            StmtId(3),
            Stmt::For {
                domain: WorkDomainId(2),
                axis: AxisId(1),
                start: SymExpr::Const(0),
                end: SymExpr::Const(32),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    domain: WorkDomainId(2),
                    scope: ControlScopeId(0),
                    params: Vec::new(),
                    local_scratches: Vec::new(),
                    stmts: vec![(
                        StmtId(4),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(1),
                            indices: vec![PureExpr::Axis(AxisId(1))],
                            value: PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits())),
                        },
                    )],
                    yields: Vec::new(),
                },
            },
        );
        let wds = vec![
            make_wd(0, WorkDomainKind::StraightLine),
            make_wd(1, WorkDomainKind::Parallel),
            make_wd(2, WorkDomainKind::Parallel),
            make_wd(99, WorkDomainKind::Parallel),
        ];
        let stmts = vec![sib_a, sib_b];
        let lowered = make_test_lowered_for_grouping(tensors, stmts.clone(), wds);

        // 1. Disjoint parallel extents (16 vs 32) produce 2 distinct launch groups
        //    with innermost-axis `CtaTiled(X, 32)` grids (`CeilDiv(16, 32) = 1`,
        //    `CeilDiv(32, 32) = 1`).
        let grouping = plan_parallel_or_control_launch_groups(
            &lowered,
            stmts.clone(),
            vec![WorkDomainId(0), WorkDomainId(1), WorkDomainId(2)],
            32,
            32,
            [u32::MAX; 3],
            None,
            None,
        )
        .expect("disjoint siblings with valid domains must group into 2 separate launches");
        assert_eq!(grouping.groups.len(), 2);
        assert_eq!(grouping.inter_group_edge_count, 1);
        assert_eq!(
            grouping.groups[0].grid,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
        );
        assert_eq!(
            grouping.groups[1].grid,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
        );
        for (gi, expected_ext) in [(0usize, 16i64), (1usize, 32i64)] {
            let cmap = grouping.groups[gi]
                .coordinate_map_override
                .as_ref()
                .expect("1D pure leaf must carry explicit CtaTiled coordinate map");
            assert!(
                cmap.bindings.iter().any(|(_, b)| matches!(
                    b,
                    seismic_schedule::AxisBinding::CtaTiled {
                        dim: seismic_schedule::GpuAxisDim::X,
                        tile_size: 32,
                        extent,
                        ..
                    } if extent.simplify() == SymExpr::Const(expected_ext)
                )),
                "group[{gi}] must bind 1D leaf axis with CtaTiled(X, 32, extent={expected_ext}), got {:?}",
                cmap.bindings
            );
        }
        assert!(grouping.groups[0].graph.nodes[0]
            .work_domains
            .contains(&WorkDomainId(1)));
        assert!(!grouping.groups[0].graph.nodes[0]
            .work_domains
            .contains(&WorkDomainId(2)));
        assert_eq!(
            grouping.groups[1].graph.nodes[0].work_domains,
            vec![WorkDomainId(2)]
        );

        // 2. Orphan WorkDomainId(99) MUST fail closed — never silently dumped onto last node!
        let orphan_res = plan_parallel_or_control_launch_groups(
            &lowered,
            stmts,
            vec![
                WorkDomainId(0),
                WorkDomainId(1),
                WorkDomainId(2),
                WorkDomainId(99),
            ],
            32,
            32,
            [u32::MAX; 3],
            None,
            None,
        );
        assert!(
            orphan_res.is_err(),
            "orphan WorkDomainId(99) must fail closed instead of attaching to last node"
        );
    }

    #[test]
    fn readout_top_rows_warptiled_grid_passes_gpu_coordinate_map_verification() {
        let source = include_str!("../../../../engine/kernels/computations/readout.seismic");
        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".to_owned(), seismic_lang::registry::dense(DType::F16));
        bindings
            .reprs
            .insert("NW".to_owned(), seismic_lang::registry::dense(DType::F32));
        bindings.optional_ports.insert("norm".to_owned(), true);
        bindings.optional_ports.insert("mask".to_owned(), false);

        let cuda_spec = test_cuda_device_spec(89);
        let cuda_opts = ScheduleProgramOptions::for_device(&cuda_spec);
        let cuda_prepared = compile_cached_entry(
            source,
            "readout_top_rows",
            &bindings,
            PrecisionContract::default(),
            &cuda_spec,
            &cuda_opts,
            Arc::new(ValidatedIndexCache::new()),
        )
        .expect("readout_top_rows must compile and pass ScheduledCoordinateMap verification on CUDA");
        assert!(
            !cuda_prepared.lowered_kernels().is_empty(),
            "readout_top_rows on CUDA must produce lowered kernels"
        );

        let vk_spec = test_vulkan_rdna3_device_spec(
            Vec::new(),
            SubgroupContract::GuaranteedFixed(32),
        );
        let vk_opts = ScheduleProgramOptions::for_device(&vk_spec);
        let vk_prepared = compile_cached_entry(
            source,
            "readout_top_rows",
            &bindings,
            PrecisionContract::default(),
            &vk_spec,
            &vk_opts,
            Arc::new(ValidatedIndexCache::new()),
        )
        .expect("readout_top_rows must compile and pass ScheduledCoordinateMap verification on Vulkan");
        assert!(
            !vk_prepared.lowered_kernels().is_empty(),
            "readout_top_rows on Vulkan must produce lowered kernels"
        );
    }

    #[test]
    fn manifest_preserves_wire_equality_without_reviving_dead_specializations() {
        use seismic_schedule::planning::ProofObligation;
        let (producer, consumer, absent) = (ValId(4), ValId(9), ValId(11));
        let facts = seismic_loop_ir::compute::EntryValFacts {
            present_indices: Default::default(),
            disjoint_segments: Default::default(),
            unique_indices: Default::default(),
            known_consts: BTreeMap::from([(producer, 8192), (absent, 0)]),
            divisibility: Vec::new(),
        };
        let wire = ProofObligation::DimEqual {
            origin: "wire".into(),
            lhs: SymExpr::Param(producer),
            rhs: SymExpr::Param(consumer),
        };
        let mut obligations = vec![wire.clone()];
        for (&id, &value) in &facts.known_consts {
            obligations.push(ProofObligation::DimEqual {
                origin: "specialization".into(),
                lhs: SymExpr::Param(id),
                rhs: SymExpr::Const(i64::from(value)),
            });
        }
        let mut manifest = Vec::new();
        collect_wire_obligations(&facts, &obligations, &mut manifest);
        assert_eq!(manifest, [wire]);
        let mut live = HashSet::new();
        collect_proof_obligation_params(&manifest, &mut live);
        assert_eq!(live, HashSet::from([producer, consumer]));
    }

    #[test]
    fn readout_top_and_refine_composed_emit_warptiled_coalesced_across_all_gpu_backends() {
        use seismic_schedule::planning::{
            build_plan_graph_from_composed_for_device_spec, compose_region_for_device_spec,
            partition::visit_plan_graph_recipes, RegionDispatchRegime, RegionEntryInput,
        };
        use seismic_schedule::{AxisBinding, GpuAxisDim};

        let source = include_str!("../../../../engine/kernels/computations/readout.seismic");
        let ast = parse_module(source).expect("parse readout.seismic");
        let checked = check_module(source, &ast).expect("check readout.seismic");

        let mut b_top = StagedBindings::default();
        b_top
            .reprs
            .insert("A".to_owned(), seismic_lang::registry::dense(DType::F16));
        b_top
            .reprs
            .insert("NW".to_owned(), seismic_lang::registry::dense(DType::F32));
        b_top.optional_ports.insert("norm".to_owned(), true);
        b_top.optional_ports.insert("mask".to_owned(), false);

        let mut b_ref = StagedBindings::default();
        b_ref
            .reprs
            .insert("A".to_owned(), seismic_lang::registry::dense(DType::F16));
        b_ref.optional_ports.insert("mask".to_owned(), false);

        let backends: [(&str, DeviceSpec); 3] = [
            ("metal-apple9", test_metal_device_spec(9, true, Vec::new())),
            ("cuda-sm86", test_cuda_device_spec(86)),
            (
                "vulkan-rdna3",
                test_vulkan_rdna3_device_spec(Vec::new(), SubgroupContract::GuaranteedFixed(32)),
            ),
        ];

        for (backend_name, spec) in &backends {
            let opts = ScheduleProgramOptions::for_device(spec);
            for (entry_name, bindings, target_launch_idx) in [
                ("readout_top_rows", &b_top, 4usize),
                ("readout_refine_rows", &b_ref, 0usize),
            ] {
                let mono = monomorphize_entry(
                    &checked,
                    entry_name,
                    bindings.clone(),
                    PrecisionContract::default(),
                )
                .expect("monomorphize readout entry");
                let lifted = lift_monomorphized_entry(&mono).expect("lift readout entry");
                let composed = compose_region_for_device_spec(
                    &[RegionEntryInput {
                        entry_name: entry_name.to_string(),
                        bindings_signature: "f16".to_string(),
                        program: lifted.program.clone(),
                        port_bindings: Vec::new(),
                        parallel_domain: Default::default(),
                        resource_estimate: Default::default(),
                    }],
                    RegionDispatchRegime::Decode { batch_m: 1 },
                    spec,
                )
                .expect("compose singleton readout region");
                let plan_graph = build_plan_graph_from_composed_for_device_spec(
                    &composed,
                    spec,
                    Some(1),
                    None,
                    None,
                    None,
                )
                .expect("build plan graph");
                let mut visited = 0usize;
                let mut first_rejection = None;
                let mut selected = None;
                let mut cache = LoweringPlanCache::default();
                visit_plan_graph_recipes(
                    &plan_graph, &composed.program, false, spec, false, None, |recipe| {
                        visited += 1;
                        if selected.is_none() {
                            match verify_region_for_search(
                                &composed.program, recipe.materialize(),
                                Some(&composed.stmt_origin_map), Some(&composed.val_equiv),
                                spec, &opts, &mut cache, &recipe,
                            ) {
                                Ok((ra, verified)) => selected = Some((visited, ra, verified)),
                                Err(err) => { first_rejection.get_or_insert(err); }
                            }
                        }
                        Ok(())
                    },
                ).expect("propose plan graph alternatives");
                let (first_legal, ra, verified) = selected.unwrap_or_else(|| {
                    panic!("[{backend_name}/{entry_name}] no legal composed alternative, first rejection: {first_rejection:?}, lifted checks: {:?}", lifted.check_sites)
                });
                eprintln!("[{backend_name}/{entry_name}] proposals={visited} first_legal={first_legal}");
                let winning = ra.into_execution(0, vec![0]);
                let (artifact, _lowered, lowered_kernels, _lctx) =
                    inspect_region(
                        entry_name, &composed, &winning, spec, &opts, verified.materialize(),
                    )
                    .unwrap_or_else(|e| {
                        panic!("[{backend_name}/{entry_name}] compile_resolved_region failed: {e}")
                    });

                let kernels: Vec<&ScheduledKernel> = artifact
                    .step_graph()
                    .nodes()
                    .iter()
                    .filter_map(|n| match n {
                        StepNode::Kernel(k) => Some(k),
                        _ => None,
                    })
                    .collect();
                for (index, launch) in lowered_kernels.iter().enumerate() {
                    if let Some(words) = launch.payload.as_spirv_words() {
                        run_spirv_val(words).unwrap_or_else(|error| {
                            panic!("[{entry_name}#{index}] spirv-val failed: {error}")
                        });
                        eprintln!(
                            "[{backend_name}/{entry_name}#{index}] exact={} words={} id_bound={}",
                            kernels[index].requires_exact_math(), words.len(), words[3],
                        );
                    } else {
                        eprintln!(
                            "[{backend_name}/{entry_name}#{index}] exact={} bytes={}",
                            kernels[index].requires_exact_math(), launch.source.text.len(),
                        );
                    }
                }
                let k = kernels[target_launch_idx];
                let cmap = k.coordinate_map();
                let block = k.block();
                assert!(
                    block[0] >= 128 && block[0] % 32 == 0,
                    "[{backend_name}/{entry_name}#{target_launch_idx}] expected block[0] >= 128 and multiple of 32, got {block:?}"
                );
                let has_warp_tiled = cmap.bindings.iter().any(|(_, b)| {
                    matches!(
                        b,
                        AxisBinding::WarpTiled {
                            subgroup_size: 32,
                            items_per_warp,
                            ..
                        } if *items_per_warp >= 1
                    )
                });
                let has_y_row = cmap
                    .bindings
                    .iter()
                    .any(|(_, b)| b.is_cta_single_dim(GpuAxisDim::Y));
                assert!(
                    has_warp_tiled && has_y_row,
                    "[{backend_name}/{entry_name}#{target_launch_idx}] expected WarpTiled(X) + CtaDirect/GridStrided(Y), got grid={:?} cmap={cmap:?}",
                    k.grid()
                );

                assert_eq!(k.budget().smem_bytes, 0, "warp outputs need no CTA partials");

                // Verify grid.x is tiled by `warps_per_cta * items_per_warp` (never 1 CTA/token or unit grid).
                let items_per_warp = cmap
                    .bindings
                    .iter()
                    .find_map(|(_, b)| match b {
                        AxisBinding::WarpTiled { items_per_warp, .. } => Some(*items_per_warp),
                        _ => None,
                    })
                    .expect("WarpTiled binding");
                let tile_n = (block[0] / 32) * items_per_warp;
                assert!(
                    tile_n >= 16,
                    "[{backend_name}/{entry_name}#{target_launch_idx}] expected tile_n >= 16 tokens/CTA, got {tile_n}"
                );
                let grid_str = format!("{:?}", k.grid());
                assert!(
                    grid_str.contains(&format!("Const({tile_n})")),
                    "[{backend_name}/{entry_name}#{target_launch_idx}] expected CeilDiv(V, {tile_n}) in grid, got {grid_str}"
                );

                let text = &lowered_kernels[target_launch_idx].source.text;
                if *backend_name == "metal-apple9" {
                    assert!(
                        text.contains("simd_shuffle_xor"),
                        "[{backend_name}/{entry_name}#{target_launch_idx}] expected warp shuffle reduction in MSL"
                    );
                    assert!(
                        !text.contains("threadgroup_barrier"),
                        "[{backend_name}/{entry_name}#{target_launch_idx}] WarpTiled MSL must emit 0 threadgroup_barriers"
                    );
                    if entry_name == "readout_top_rows" {
                        assert!(
                            text.contains("uint4"),
                            "[{backend_name}/{entry_name}#{target_launch_idx}] expected coalesced 128-bit uint4 loads in MSL"
                        );
                    }
                } else if *backend_name == "cuda-sm86" {
                    assert!(
                        text.contains("shfl.sync.bfly"),
                        "[{backend_name}/{entry_name}#{target_launch_idx}] expected shfl.sync.bfly in CUDA PTX"
                    );
                    let ptx_lines: Vec<&str> = text.lines().collect();
                    let bar_ctx: Vec<String> = ptx_lines
                        .iter()
                        .enumerate()
                        .filter(|(_, l)| {
                            let t = l.trim();
                            !t.starts_with("//") && t.contains("bar.sync")
                        })
                        .map(|(i, _)| {
                            let lo = i.saturating_sub(3);
                            let hi = (i + 4).min(ptx_lines.len());
                            ptx_lines[lo..hi].join("\n")
                        })
                        .collect();
                    assert!(
                        bar_ctx.is_empty(),
                        "[{backend_name}/{entry_name}#{target_launch_idx}] smem={} WarpTiled PTX must emit 0 bar.sync, got:\n{}",
                        k.budget().smem_bytes,
                        bar_ctx.join("\n---\n")
                    );
                    if entry_name == "readout_top_rows" {
                        assert!(
                            text.contains("v4.u32"),
                            "[{backend_name}/{entry_name}#{target_launch_idx}] expected coalesced 128-bit v4.u32 loads in PTX"
                        );
                    }
                }
            }
        }
    }

    fn make_map_alt(
        id: &str,
        grid_x: u32,
        global_bytes: u64,
    ) -> seismic_schedule::planning::providers::ExecutableAlternative {
        use seismic_schedule::planner::{CandidateEligibility, PhysicalCandidateSpec};
        use seismic_schedule::planning::providers::{ExecutableAlternative, ExecutionPhaseSpec};

        ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: false,
                elems_per_thread: 1,
                block_threads: 32,
                grid_strided: false,
            }),
            diagnostic_label: "map",
            phases: vec![ExecutionPhaseSpec::single_launch(0, "map")],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: CandidateEligibility::generic(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: PhysicalCandidateSpec {
                id: id.to_string(),
                block_threads: 32,
                subgroup_width: 32,
                estimated_grid: [u64::from(grid_x), 1, 1],
                smem_bytes: 0,
                regs_per_thread: 16,
                union_tax_extra_regs: 0,
                compute: seismic_schedule::planner::ComputeDemand::vector_fp32(f64::from(grid_x)),
                link_us: 0.0,
                global_bytes,
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: Default::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
                launch_count: 1,
            },
        }
    }

    #[test]
    fn launch_grid_limits_are_per_axis_at_admission() {
        let spec = test_vulkan_rdna3_device_spec(
            Vec::new(),
            SubgroupContract::GuaranteedFixed(32),
        );
        let graph = ScheduledGraph { nodes: Vec::new() };
        let fixed = |grid: DispatchGrid| {
            let alt = make_map_alt("fixed", 65_536, 256);
            let payload = alt.launch_payloads().remove(0);
            // A committed map cannot rebalance or grid-stride a fixed axis.
            let map = seismic_schedule::LogicalParticipantMap::from_scheduled_graph(
                &graph, grid.clone(), [32, 1, 1], 32, None,
            ).to_coordinate_map();
            let mut launch = ResolvedLaunchPayload::from_owned(
                alt, payload, Default::default(), Vec::new(), grid,
            ).with_coordinate_map(map);
            launch.resolve_geometry(&graph, &spec, None)?;
            Ok::<_, String>(launch)
        };

        let square = DispatchGrid::Direct([256, 256, 1].map(SymExpr::Const));
        let legal = fixed(square.clone()).unwrap();
        assert_eq!(legal.grid, square);
        assert_eq!(legal.launch_payload.physical_spec.estimated_grid, [256, 256, 1]);
        assert_eq!(legal.launch_payload.physical_spec.grid_ctas(), 65_536);
        let long = DispatchGrid::Direct([65_536, 1, 1].map(SymExpr::Const));
        assert!(fixed(long).unwrap_err().contains("grid_dim[0]"));

        let param = SymExpr::Param(ValId(7));
        let dynamic = DispatchGrid::Direct([param.clone(), SymExpr::Const(1), SymExpr::Const(1)]);
        assert_eq!(fixed(dynamic.clone()).unwrap().grid, dynamic);
        let indirect = DispatchGrid::Indirect {
            command_tensor: TensorId(1),
            producer_step: seismic_schedule::StepNodeId(0),
            max_grid: [param, SymExpr::Const(65_536), SymExpr::Const(1)],
        };
        assert!(fixed(indirect).unwrap_err().contains("grid_dim[1]"));
    }

    fn disjoint_maps() -> (
        seismic_loop_ir::compute::Computation,
        DeviceSpec,
        seismic_schedule::planning::PlanGraph,
    ) {
        let src = r#"
fn disjoint_two_maps(
    x0: &[16] f32,
    x1: &[32] f32,
    y0: &mut [16] f32,
    y1: &mut [32] f32,
) {
    par for i in 0..16 {
        y0[i] = x0[i] + 1.0;
    }
    par for j in 0..32 {
        y1[j] = x1[j] + 2.0;
    }
}
"#;
        let ast = parse_module(src).expect("parse disjoint_two_maps");
        let checked = check_module(src, &ast).expect("check disjoint_two_maps");
        let mono = monomorphize_entry(
            &checked,
            "disjoint_two_maps",
            StagedBindings::default(),
            PrecisionContract::default(),
        )
        .expect("monomorphize disjoint_two_maps");
        let computation = lift_monomorphized_entry(&mono).expect("lift disjoint_two_maps").program;

        let cuda_spec = test_cuda_device_spec(89);
        let pg = seismic_schedule::planning::build_plan_graph_for_device_spec(
            &computation,
            &cuda_spec,
            &PrecisionContract::default(),
            Some(1),
            None,
        )
        .expect("build plan graph for disjoint_two_maps");
        assert_eq!(
            pg.ops.len(),
            2,
            "disjoint_two_maps must produce 2 Map ops in PlanGraph"
        );
        (computation, cuda_spec, pg)
    }

    #[test]
    fn lowering_cache_keys_each_split_and_releases_unpinned_products() {
        let src = r#"
fn pair(x: &[2, 256] f32, w: &[4, 256] f32, y: &mut [2, 4] f32, z: &mut [2, 4] f32) {
    par for (m, n) in (0..2, 0..4) {
        let a: f32 = contract for k in 0..256 { (x[m, k], w[n, k]) };
        y[m, n] = a;
    }
    par for (i, j) in (0..2, 0..4) {
        let b: f32 = contract for k in 0..256 { (x[i, k], w[j, k]) };
        z[i, j] = b;
    }
}
"#;
        let ast = parse_module(src).unwrap();
        let checked = check_module(src, &ast).unwrap();
        let mono = monomorphize_entry(
            &checked, "pair", StagedBindings::default(), PrecisionContract::default_fidelity_margin(),
        ).unwrap();
        let program = lift_monomorphized_entry(&mono).unwrap().program;
        let entry = EntryInstanceId(program.source_hash);
        let mut cache = LoweringPlanCache::default();
        cache.inputs.get_or_init(|| LoweringInputs::new(&program, None, RingTransport::Shared));
        let direct = cache.get_or_lower(&program, entry, &LoweringPlan::default()).unwrap();
        let [left, right] = direct.lowered.contractions.as_slice() else { panic!("expected two contractions") };
        let origins = [left.source_origin, right.source_origin];
        let mut lower = |counts: [u32; 2], reverse: bool| {
            let mut plan = LoweringPlan::default();
            for i in if reverse { [1, 0] } else { [0, 1] } {
                plan.decisions.insert(origins[i], StatementLoweringDecision::Contract(
                    ContractLoweringDecision { exact_required: false, split_k: counts[i] },
                ));
            }
            let body = &cache.get_or_lower(&program, entry, &plan).unwrap().lowered;
            for (handle, count) in body.contractions.iter().zip(counts) {
                let partial = handle.split_partial.unwrap();
                let tensor = body.program.tensors.iter().find(|t| t.id == partial).unwrap();
                assert_eq!(tensor.view.extents[3], SymExpr::Const(i64::from(count)));
            }
            Arc::clone(body)
        };
        let pinned = lower([2, 3], false);
        let dead = Arc::downgrade(&lower([3, 2], false));
        for a in 2..=6 {
            for b in 2..=6 {
                lower([a, b], false);
            }
        }
        assert!(dead.upgrade().is_none());
        assert!(Arc::ptr_eq(&pinned, &lower([2, 3], true)));
        assert!(cache.entries.len() < 25);
    }

    #[test]
    fn region_recipe_replay_shares_only_the_verified_launch_assignment() {
        let (program, device, graph) = disjoint_maps();
        let options = ScheduleProgramOptions::for_device(&device);
        let mut cache = LoweringPlanCache::default();
        let mut checked = false;
        seismic_schedule::planning::partition::visit_plan_graph_recipes(
            &graph, &program, false, &device, false, None, |recipe| {
                if checked || recipe.launch_choices().count() != 2 {
                    return Ok(());
                }
                let mut admit = |ra| verify_region_for_search(
                    &program, ra, None, Some(&graph.val_equiv), &device, &options, &mut cache, &recipe,
                );
                let (proposal, first) = admit(recipe.materialize()).unwrap();
                let mut replay = recipe.materialize();
                first.project_into(&mut replay);
                assert_eq!(proposal, replay);
                let (_, repeated) = admit(recipe.materialize()).unwrap();
                assert!(first.launches.iter().zip(&repeated.launches)
                    .all(|(a, b)| Arc::ptr_eq(a, b)));
                assert_eq!(first.materialize(), repeated.materialize());
                assert!(!Arc::ptr_eq(&first.launches[0], &first.launches[1]));

                // Same group choices, different region-wide eligibility.
                let mut different = recipe.materialize();
                different.alternative.eligibility.divisibility = 16;
                let eligibility = different.alternative.eligibility.clone();
                let (_, changed) = admit(different).unwrap();
                assert!(Arc::ptr_eq(&first.lowered, &changed.lowered));
                assert!(first.launches.iter().zip(&changed.launches)
                    .all(|(a, b)| Arc::ptr_eq(a, b)));
                for (launch, _) in changed.materialize().launches {
                    assert_eq!(launch.alternative.eligibility, eligibility);
                }
                assert_ne!(first.materialize(), changed.materialize());
                checked = true;
                Ok(())
            },
        ).unwrap();
        assert!(checked, "expected two independently scheduled maps");
    }

    #[test]
    fn pre_selection_admission_filters_unpriced_split_and_selects_legal_candidate() {
        use seismic_schedule::planning::partition::RegionProposals;
        use seismic_schedule::physics::ResourceGraph;
        use seismic_schedule::planner::CandidateEligibility;
        use seismic_schedule::scratch::LaunchLocalSmemLayout;
        use seismic_schedule::planning::partition::{
            search_optimal_partition_plan_with_resources, GlobalSearchConfig, OpBarrierFlags,
            OriginLaunchSubDag, RegionAlternative, RegionCandidateContext, StepOpPortDesc,
            StepOperatorNode,
        };
        use seismic_schedule::planning::providers::{
            ContinuationSignature, EffectBarrierContract,
        };
        use seismic_schedule::planning::{
            EntryResourceEstimate, ParallelDomainSummary,
            RegionDispatchRegime,
        };

        let (program, cuda_spec, pg) = disjoint_maps();
        let computation = &program;
        let opts = ScheduleProgramOptions::for_device(&cuda_spec);
        let orig0 = pg.ops[0].origin;
        let orig1 = pg.ops[1].origin;

        let alt0 = make_map_alt("map0", 16, 128);
        let alt1 = make_map_alt("map1", 32, 256);

        // Candidate A (CHEAPER nominal cost: 1 launch, minimal global_bytes):
        // packs BOTH disjoint-extent loops (`16` vs `32`) into ONE ComposedLaunchUnit,
        // which would require an unpriced post-selection split at `:5027`.
        let illegal_alt = make_map_alt("illegal_merged", 32, 64);
        let illegal_unit = ComposedLaunchUnit {
            loaded: None,
            launch_index: 0,
            owned_origins: vec![orig0, orig1],
            payload: illegal_alt.payload.clone(),
            diagnostic_label: "illegal_merged",
            launch_payload: illegal_alt.launch_payloads()[0].clone(),
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            collective_hop_plans: Vec::new(),
        };
        let illegal_cheaper_ra = RegionAlternative {
            exchange: None,
            alternative: illegal_alt,
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            continuation: ContinuationSignature::global_row_major(
                None,
                16,
                &CandidateEligibility::generic(),
            ),
            effects: EffectBarrierContract {
                max_fence_scope: None,
                preserves_exact_order: true,
                has_external_sync: false,
            },
            internal_edges: Vec::new(),
            internal_global_bytes: 0,
            origin_sub_dags: vec![
                OriginLaunchSubDag {
                    origin: orig0,
                    alternative: alt0.clone(),
                    launch_indices: vec![0],
                    phase_provenance: Vec::new(),
                    local_layout: LaunchLocalSmemLayout::default(),
                    derived_fences: Vec::new(),
                },
                OriginLaunchSubDag {
                    origin: orig1,
                    alternative: alt1.clone(),
                    launch_indices: vec![0],
                    phase_provenance: Vec::new(),
                    local_layout: LaunchLocalSmemLayout::default(),
                    derived_fences: Vec::new(),
                },
            ],
            launch_units: vec![illegal_unit],
        };

        // Candidate B (HIGHER nominal cost: 2 launches, larger global_bytes):
        // gives each disjoint parallel loop its own explicit priced ComposedLaunchUnit.
        let mut unit1_payload = alt1.launch_payloads()[0].clone();
        unit1_payload.launch_index = 1;
        let legal_unit0 = ComposedLaunchUnit {
            loaded: None,
            launch_index: 0,
            owned_origins: vec![orig0],
            payload: alt0.payload.clone(),
            diagnostic_label: "map0",
            launch_payload: alt0.launch_payloads()[0].clone(),
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            collective_hop_plans: Vec::new(),
        };
        let legal_unit1 = ComposedLaunchUnit {
            loaded: None,
            launch_index: 1,
            owned_origins: vec![orig1],
            payload: alt1.payload.clone(),
            diagnostic_label: "map1",
            launch_payload: unit1_payload,
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            collective_hop_plans: Vec::new(),
        };
        let mut legal_composite_alt = make_map_alt("legal_two_launches", 32, 1024);
        legal_composite_alt.physical_spec.launch_count = 2;
        let legal_pricier_ra = RegionAlternative {
            exchange: None,
            alternative: legal_composite_alt,
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            continuation: ContinuationSignature::global_row_major(
                None,
                16,
                &CandidateEligibility::generic(),
            ),
            effects: EffectBarrierContract {
                max_fence_scope: None,
                preserves_exact_order: true,
                has_external_sync: false,
            },
            internal_edges: Vec::new(),
            internal_global_bytes: 0,
            origin_sub_dags: vec![
                OriginLaunchSubDag {
                    origin: orig0,
                    alternative: alt0,
                    launch_indices: vec![0],
                    phase_provenance: Vec::new(),
                    local_layout: LaunchLocalSmemLayout::default(),
                    derived_fences: Vec::new(),
                },
                OriginLaunchSubDag {
                    origin: orig1,
                    alternative: alt1,
                    launch_indices: vec![1],
                    phase_provenance: Vec::new(),
                    local_layout: LaunchLocalSmemLayout::default(),
                    derived_fences: Vec::new(),
                },
            ],
            launch_units: vec![legal_unit0, legal_unit1],
        };

        // 1. Pre-selection legality gate rejects the cheaper illegal candidate
        //    before scoring (citing the unpriced post-selection split refusal).
        let err = verify_region_alternative_realization_legality(
            computation,
            &illegal_cheaper_ra,
            None,
            &cuda_spec,
            &opts,
            None,
        )
        .expect_err("illegal single-launch candidate with disjoint parallel extents must be rejected pre-selection");
        assert!(
            matches!(err, LaunchRealizationError::Infeasible(_))
                && err
                    .to_string()
                    .contains("refusing uncosted post-selection launch splitting"),
            "expected typed Infeasible unpriced split rejection, got: {err:?}"
        );
        verify_region_alternative_realization_legality(
            computation,
            &legal_pricier_ra,
            None,
            &cuda_spec,
            &opts,
            None,
        )
        .expect("legal 2-launch candidate must pass pre-selection legality gate");

        // 2. When search receives candidates gated by pre-selection admission,
        //    it skips the cheaper illegal candidate and selects the legal 2-launch
        //    candidate instead of picking the illegal one and failing at `:5027`.
        let dag_nodes = vec![StepOperatorNode {
            node_idx: 0,
            entry_name: "disjoint_two_maps".to_string(),
            bindings_signature: "default".to_string(),
            regime: RegionDispatchRegime::Decode { batch_m: 1 },
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("1".to_string()),
                col_extent: Some("32".to_string()),
                row_owned_cta: false,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            inputs: Vec::<StepOpPortDesc>::new(),
            outputs: Vec::<StepOpPortDesc>::new(),
        }];
        let cuda_physics = cuda_spec
            .calibrate_fixture(|service| {
                use seismic_operand::PhysicalService::*;
                Ok(match service {
                    DramRead => 1_000.0,
                    L2Read => 4_000.0,
                    VectorF32 => 80_000.0,
                    Matrix(_) => 300_000.0,
                    Launch => 4_000.0,
                    _ => 100.0,
                })
            })
            .expect("calibrate test cuda_spec");
        let resources = ResourceGraph::from_physics(&cuda_physics);

        // First verify that WITHOUT pre-selection gating, search WOULD pick
        // the cheaper illegal 1-launch candidate (proving the test is non-trivial).
        let (ungated, _) = search_optimal_partition_plan_with_resources(
            &dag_nodes,
            &cuda_physics,
            &resources,
            &GlobalSearchConfig::default(),
            |_ctx: &RegionCandidateContext<'_>| {
                Ok(RegionProposals::from(vec![
                    (illegal_cheaper_ra.clone(), ()),
                    (legal_pricier_ra.clone(), ()),
                ]))
            },
        )
        .expect("ungated search selects a winner");
        let (_, ungated_wins) = ungated.into_winning_regions();
        assert_eq!(
            ungated_wins[0].launch_units.len(),
            1,
            "without pre-selection gating, cheaper illegal 1-launch candidate wins on cost"
        );
        assert!(
            build_resolved_artifact_from_computation(computation, &ungated_wins[0], None, &cuda_spec, &opts)
                .is_err(),
            "ungated winning illegal candidate fails post-selection at `:5027`"
        );

        // Now verify WITH pre-selection gating, search filters out the illegal
        // candidate before scoring and selects the legal 2-launch candidate!
        let (gated, verified) = search_optimal_partition_plan_with_resources(
            &dag_nodes,
            &cuda_physics,
            &resources,
            &GlobalSearchConfig::default(),
            |_ctx: &RegionCandidateContext<'_>| {
                let proposals = [illegal_cheaper_ra.clone(), legal_pricier_ra.clone()]
                    .into_iter()
                    .filter_map(|ra| {
                        verify_region_alternative_realization_legality(
                            computation,
                            &ra,
                            None,
                            &cuda_spec,
                            &opts,
                            None,
                        )
                        .ok().map(|verified| (ra, verified))
                    })
                    .collect::<Vec<_>>();
                Ok(RegionProposals::from(proposals))
            },
        )
        .expect("gated search must succeed by selecting the legal 2-launch candidate");
        let (_, gated_wins) = gated.into_winning_regions();
        assert_eq!(gated_wins.len(), 1);
        let winning = &gated_wins[0];
        assert_eq!(
            winning.launch_units.len(),
            2,
            "gated search must select the legal 2-launch candidate"
        );
        let [admitted]: [_; 1] = verified.try_into().expect("one region admitted");
        let (artifact, _, _) = admitted.build_artifact(computation, winning, &cuda_spec)
            .expect("consume the selected verified launches directly");
        let kernel_count = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter(|n| matches!(n, StepNode::Kernel(_)))
            .count();
        assert_eq!(kernel_count, 2);
    }

    #[test]
    fn dense_expand_composed_emits_priced_contraction_and_epilogue_launches() {
        use seismic_schedule::planning::partition::propose_plan_graph_alternatives_for_device_spec;
        use seismic_schedule::planning::build_plan_graph_for_device_spec;

        let source = include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".to_owned(), seismic_lang::registry::dense(DType::F16));
        bindings
            .reprs
            .insert("NW".to_owned(), seismic_lang::registry::dense(DType::F32));
        bindings
            .reprs
            .insert("GW".to_owned(), seismic_lang::registry::representation("q8g32s").expect("q8g32s"));
        bindings
            .reprs
            .insert("UW".to_owned(), seismic_lang::registry::representation("q8g32s").expect("q8g32s"));
        bindings.consts.insert(
            "ACT".to_owned(),
            seismic_lang::program::ConstValue::EnumVariant {
                enum_name: "GluActivation".to_owned(),
                ordinal: 0,
            },
        );
        bindings.optional_ports.insert("GLU_LIMIT".to_owned(), false);
        bindings.optional_ports.insert("norm".to_owned(), true);
        bindings.optional_ports.insert("gate_scale".to_owned(), false);
        bindings.optional_ports.insert("up_scale".to_owned(), false);
        bindings.optional_ports.insert("gate_bound".to_owned(), false);
        bindings.optional_ports.insert("up_bound".to_owned(), false);

        let ast = parse_module(source).expect("parse feed_forward.seismic");
        let checked = check_module(source, &ast).expect("check feed_forward.seismic");
        let mono = monomorphize_entry(
            &checked,
            "dense_expand",
            bindings,
            PrecisionContract::default(),
        )
        .expect("monomorphize dense_expand");
        let lifted = lift_monomorphized_entry(&mono).expect("lift dense_expand");
        let computation = &lifted.program;

        let cuda_spec = test_cuda_device_spec(86);
        let opts = ScheduleProgramOptions::for_device(&cuda_spec);
        let pg = build_plan_graph_for_device_spec(
            computation,
            &cuda_spec,
            &PrecisionContract::default(),
            Some(512),
            None,
        )
        .expect("build plan graph for dense_expand");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &pg,
            computation,
            true,
            &cuda_spec,
            false,
            None,
        )
        .expect("propose alternatives for dense_expand").alternatives;
        assert!(!alts.is_empty(), "dense_expand must propose alternatives");

        let mut errs = Vec::new();
        let mut legal = Vec::new();
        let mut lowering_cache = LoweringPlanCache::default();
        for ra in &alts {
            match verify_region_alternative_realization_legality(
                computation,
                ra,
                None,
                &cuda_spec,
                &opts,
                Some(&mut lowering_cache),
            ) {
                Ok(realized) => {
                    // Check every feasible commitment, including paired gate/up
                    // launches where the tile geometry is shared but the weights differ.
                    for (idx, (_, graph)) in realized.launches.iter().enumerate() {
                        let selected: Vec<_> = ra.origin_sub_dags.iter()
                            .filter(|sub| sub.launch_indices.contains(&(idx as u32)))
                            .filter_map(|sub| {
                                let (selected, partial) = match &sub.alternative.payload {
                                    TypedOpExecutionPayload::ContractMap(
                                        ContractMapPayload::ContractTensorCoreMma { realization, .. }
                                    ) => (&realization.contract_map, false),
                                    TypedOpExecutionPayload::ContractMap(
                                        ContractMapPayload::ContractMultiRowWarp { realization, .. }
                                    ) => {
                                        let partial = realization.split.as_ref().is_some_and(|split| {
                                            let phase = sub.phase_provenance.iter()
                                                .find(|p| p.physical_launch_index == idx as u32)
                                                .expect("split launch has phase provenance");
                                            split.role(phase.local_launch_index) == SplitReduceRole::Partial
                                        });
                                        (&realization.contract_map, partial)
                                    }
                                    _ => return None,
                                };
                                // The provider commits the coordinates. Only lowering assigns
                                // statement IDs, including a fissioned scratch destination.
                                assert!(selected.output_body.is_none());
                                let mut expected = selected.clone();
                                let mut handles = realized.lowered.contractions.iter()
                                    .filter(|c| c.source_origin == sub.origin);
                                let handle = handles.next().expect("missing selected contraction");
                                assert!(handles.next().is_none(), "ambiguous contraction owner");
                                if !partial {
                                    expected.output_body.clone_from(&handle.output_body);
                                }
                                Some(expected)
                            })
                            .collect();
                        let emitted: Vec<_> = graph.nodes.iter()
                            .filter_map(ScheduledNode::contraction_map)
                            .cloned()
                            .collect();
                        assert_eq!(emitted, selected, "dense_expand launch #{idx} changed its operand maps");
                    }
                    legal.push(ra);
                }
                Err(e) => errs.push((ra.launch_units.len(), e.to_string())),
            }
        }
        assert!(
            !legal.is_empty(),
            "dense_expand must have at least one legal alternative; all {} failed: {errs:?}",
            alts.len()
        );
    }

    #[test]
    fn readout_vocab_128000_on_grid_y_legalizes_within_65535_and_visits_every_index_once() {
        use seismic_schedule::participant::{GridSpecializationBounds, LogicalParticipantMap};
        use seismic_schedule::{AxisBinding, CtaGridStrideDomain, GpuAxisDim};

        // Construct a 2-axis parallel launch with X=1 (row) and Y=128000 (vocab),
        // matching `readout_head_rows` launch[2] on decode M=1.
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(0)],
                    parallel_output_axes: vec![0, 1],
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 0,
                },
                outputs: Vec::new(),
            }],
        };
        let raw_grid = DispatchGrid::Direct([
            SymExpr::Const(1),
            SymExpr::Const(128_000),
            SymExpr::Const(1),
        ]);
        let block = [32, 1, 1];
        let bounds = GridSpecializationBounds::default();

        for (label, max_grid_dim) in [
            ("cuda", [i32::MAX as u32, 65_535, 65_535]),
            ("vulkan", [65_535, 65_535, 65_535]),
        ] {
            let mut lpm = LogicalParticipantMap::from_scheduled_graph(
                &graph,
                raw_grid.clone(),
                block,
                32,
                None,
            );
            assert!(
                lpm.legalize_grid(max_grid_dim, &bounds),
                "{label}: Y=128000 > 65535 must trigger legalize_grid"
            );
            let DispatchGrid::Direct([gx, gy, gz]) = lpm.dispatch_grid() else {
                panic!("expected Direct grid");
            };
            let (SymExpr::Const(vx), SymExpr::Const(vy), SymExpr::Const(vz)) =
                (gx.simplify(), gy.simplify(), gz.simplify())
            else {
                panic!("{label}: expected constant legalized grid, got [{gx:?}, {gy:?}, {gz:?}]");
            };
            assert!(
                vx >= 1
                    && vx <= i64::from(max_grid_dim[0])
                    && vy >= 1
                    && vy <= i64::from(max_grid_dim[1])
                    && vz >= 1
                    && vz <= i64::from(max_grid_dim[2]),
                "{label}: legalized grid [{vx}, {vy}, {vz}] exceeds max_grid_dim {max_grid_dim:?}"
            );
            let cmap = lpm.to_coordinate_map();
            cmap.validate(lpm.dispatch_grid(), block)
                .unwrap_or_else(|e| panic!("{label}: coordinate_map validation failed: {e}"));

            // Simulate CTA execution across the legalized grid (including any
            // `CtaGridStrided` loop) and prove every logical vocab index
            // `0..128_000` (including `127_999`) is visited EXACTLY ONCE.
            let vocab_binding = cmap
                .bindings
                .iter()
                .find(|(ax, _)| *ax == seismic_loop_ir::AxisId(1))
                .expect("vocab axis binding");
            let mut visited = vec![0u32; 128_000];
            match &vocab_binding.1 {
                AxisBinding::CtaDirect { dim, .. } => {
                    let dim_len = match dim {
                        GpuAxisDim::X => vx as usize,
                        GpuAxisDim::Y => vy as usize,
                        GpuAxisDim::Z => vz as usize,
                    };
                    for bid in 0..dim_len {
                        visited[bid] += 1;
                    }
                }
                AxisBinding::CtaLinearized {
                    dim,
                    stride,
                    is_outermost,
                    ..
                } => {
                    let SymExpr::Const(st) = stride.simplify() else {
                        panic!("expected const stride");
                    };
                    let dim_len = match dim {
                        GpuAxisDim::X => vx as usize,
                        GpuAxisDim::Y => vy as usize,
                        GpuAxisDim::Z => vz as usize,
                    };
                    let stride_domain: Option<&CtaGridStrideDomain> = cmap
                        .grid_stride_domains
                        .iter()
                        .find(|d| d.dim == *dim);
                    let logical_total = if let Some(sd) = stride_domain {
                        let SymExpr::Const(le) = sd.logical_extent.simplify() else {
                            panic!("expected const logical_extent");
                        };
                        le as usize
                    } else {
                        dim_len
                    };
                    for bid in 0..dim_len {
                        let mut linear = bid;
                        while linear < logical_total {
                            let idx = if *is_outermost {
                                linear / (st as usize)
                            } else {
                                (linear / (st as usize)) % 128_000
                            };
                            visited[idx] += 1;
                            linear += dim_len;
                        }
                    }
                }
                AxisBinding::CtaGridStrided {
                    dim, grid_limit, ..
                } => {
                    assert!(*grid_limit <= max_grid_dim[0]);
                    let dim_len = match dim {
                        GpuAxisDim::X => vx as usize,
                        GpuAxisDim::Y => vy as usize,
                        GpuAxisDim::Z => vz as usize,
                    };
                    for bid in 0..dim_len {
                        let mut idx = bid;
                        while idx < 128_000 {
                            visited[idx] += 1;
                            idx += dim_len;
                        }
                    }
                }
                AxisBinding::SequentialExact { extent, .. } => {
                    let SymExpr::Const(ext) = extent.simplify() else {
                        panic!("{label}: expected const SequentialExact extent");
                    };
                    assert_eq!(ext, 128_000);
                    for idx in 0..(ext as usize) {
                        visited[idx] += 1;
                    }
                }
                other => panic!("{label}: unexpected vocab binding {other:?}"),
            }
            assert_eq!(visited[0], 1, "{label}: index 0 must be visited once");
            assert_eq!(
                visited[127_999], 1,
                "{label}: index 127999 must be visited once"
            );
            assert!(
                visited.iter().all(|&c| c == 1),
                "{label}: every logical index 0..128000 must be visited exactly once"
            );
        }
    }

    #[test]
    fn codegen_used_origin_aligned_16b_emits_manifest_aligned_origin_obligations() {
        use seismic_schedule::planning::region_compose::ProofObligation;

        let device_spec = test_cuda_device_spec(86);
        let precision = PrecisionContract::default_fidelity_margin();
        let options = ScheduleProgramOptions::for_device(&device_spec)
            .with_precision(precision.clone());

        let source = r#"
fn dense_gemm_16b<dim M, dim N, dim K>(
    a: &[M, K] f16,
    b: &[N, K] f16,
    out: &mut [M, N] f32,
) where K % 16 == 0 {
    par for (m, n) in (0..M, 0..N) {
        out[m, n] = contract for k in 0..K { (a[m, k], b[n, k]) };
    }
}
"#;
        // 1. End-to-end contraction kernel (`M=32`, `f16`) using 16B `cp.async`/vector
        //    loads: every external parameter in `used_origin_aligned_16b` MUST have
        //    `ProofObligation::AlignedOrigin { align_bytes: >= 16 }` in the manifest.
        let mut spec = StagedBindings::default();
        spec.known_dims.insert("M".to_owned(), 32);
        spec.known_dims.insert("N".to_owned(), 256);
        spec.known_dims.insert("K".to_owned(), 256);

        let prepared = compile_cached_entry(
            source,
            "dense_gemm_16b",
            &spec,
            precision.clone(),
            &device_spec,
            &options,
            Arc::new(ValidatedIndexCache::new()),
        )
        .expect("compile dense_gemm_16b");

        let used_16b: HashSet<TensorId> = prepared
            .lowered_kernels()
            .iter()
            .flat_map(|k| k.used_origin_aligned_16b.iter().copied())
            .collect();
        assert!(
            !used_16b.is_empty(),
            "expected dense_gemm_16b (M=32, N=256, K=256, f16) on sm_86 to emit 16B-aligned global loads and record used_origin_aligned_16b"
        );

        let layout = prepared.dispatch_layout();
        let manifest = layout
            .manifest
            .as_ref()
            .expect("compiled layout must carry ExecutableManifest");

        let mut checked_params = 0usize;
        for tp in &layout.tensor_params {
            if !used_16b.contains(&tp.tensor_id) {
                continue;
            }
            checked_params += 1;
            let matched = manifest.proof_obligations.iter().find(|ob| {
                matches!(
                    ob,
                    ProofObligation::AlignedOrigin {
                        tensor,
                        align_bytes,
                        ..
                    } if *tensor == tp.tensor_id && *align_bytes >= 16
                )
            });
            assert!(
                matched.is_some(),
                "tensor `{}` ({:?}) was in used_origin_aligned_16b but missing ProofObligation::AlignedOrigin(>=16) in manifest: {:?}",
                tp.name, tp.tensor_id, manifest.proof_obligations
            );
        }
        assert!(
            checked_params >= 2,
            "expected both `a` and `b` in used_origin_aligned_16b, got {checked_params}"
        );

        // 2. Directly verify `collect_normalized_manifest_obligations` bridges a
        //    codegen-only `used_origin_aligned_16b` tensor (`out`, not covered by
        //    the scheduler) into `ProofObligation::AlignedOrigin { align_bytes: 16 }`
        //    with the exact parameter name in `origin`, without duplicating already-
        //    covered tensors (`a`, `b`).
        let out_param = layout
            .tensor_params
            .iter()
            .find(|tp| tp.name == "out")
            .expect("out param");
        assert!(
            !manifest.proof_obligations.iter().any(|ob| matches!(
                ob,
                ProofObligation::AlignedOrigin { tensor, .. } if *tensor == out_param.tensor_id
            )),
            "precondition: scheduler does not emit AlignedOrigin for `out`"
        );
        let mut synthetic_lowered = prepared.lowered_kernels().to_vec();
        synthetic_lowered[0]
            .used_origin_aligned_16b
            .insert(out_param.tensor_id);
        let kernels: Vec<&ScheduledKernel> = prepared
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let (bridged_obs, _) = collect_normalized_manifest_obligations(
            "dense_gemm_16b",
            prepared.artifact(),
            &kernels,
            &synthetic_lowered,
            &layout.specialized_extent_bounds,
            &HashMap::new(),
            &[],
            &layout.tensor_params,
            &layout.scratch_tensor_layouts,
        )
        .expect("collect normalized manifest obligations for bound `out` param");
        let out_ob = bridged_obs.iter().find(|ob| {
            matches!(
                ob,
                ProofObligation::AlignedOrigin {
                    tensor,
                    align_bytes: 16,
                    origin,
                } if *tensor == out_param.tensor_id
                    && origin.contains("::codegen::")
                    && origin.contains("out")
            )
        });
        assert!(
            out_ob.is_some(),
            "expected codegen-bridged ProofObligation::AlignedOrigin(16) for `out` in bridged obligations: {bridged_obs:?}"
        );
        assert_eq!(
            bridged_obs.len(),
            manifest.proof_obligations.len() + 1,
            "bridging `out` must add exactly one AlignedOrigin without duplicating already-covered tensors"
        );

        // 3. Determinism check: a second fresh compilation must produce identical
        //    proof obligations and identical manifest fingerprint.
        let prepared2 = compile_cached_entry(
            source,
            "dense_gemm_16b",
            &spec,
            precision,
            &device_spec,
            &options,
            Arc::new(ValidatedIndexCache::new()),
        )
        .expect("recompile dense_gemm_16b");
        let manifest2 = prepared2
            .dispatch_layout()
            .manifest
            .as_ref()
            .expect("manifest2");
        assert_eq!(manifest.proof_obligations, manifest2.proof_obligations);
        assert_eq!(manifest.fingerprint, manifest2.fingerprint);
    }

    #[test]
    fn used_origin_aligned_16b_subview_requires_proven_zero_mod_16_relative_offset() {
        use seismic_schedule::planning::region_compose::ProofObligation;

        let device_spec = test_cuda_device_spec(86);
        let precision = PrecisionContract::default_fidelity_margin();
        let options = ScheduleProgramOptions::for_device(&device_spec)
            .with_precision(precision.clone());

        let source = r#"
fn dense_gemm_16b_subview<dim M, dim N, dim K>(
    a: &[M, K] f16,
    b: &[N, K] f16,
    out: &mut [M, N] f32,
) where K % 16 == 0 {
    par for (m, n) in (0..M, 0..N) {
        out[m, n] = contract for k in 0..K { (a[m, k], b[n, k]) };
    }
}
"#;
        let mut spec = StagedBindings::default();
        spec.known_dims.insert("M".to_owned(), 32);
        spec.known_dims.insert("N".to_owned(), 256);
        spec.known_dims.insert("K".to_owned(), 256);

        let prepared = compile_cached_entry(
            source,
            "dense_gemm_16b_subview",
            &spec,
            precision,
            &device_spec,
            &options,
            Arc::new(ValidatedIndexCache::new()),
        )
        .expect("compile dense_gemm_16b_subview");

        let layout = prepared.dispatch_layout();
        let out_param = layout
            .tensor_params
            .iter()
            .find(|tp| tp.name == "out")
            .expect("out param");
        let kernels: Vec<&ScheduledKernel> = prepared
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();

        let mk_decl = |id: TensorId, storage: seismic_loop_ir::StorageId, byte_offset: SymExpr| {
            TensorDecl {
                id,
                role: TensorRole::Output,
                view: seismic_loop_ir::PhysicalView {
                    storage,
                    repr: seismic_lang::registry::dense(DType::F16),
                    decoded_dtype: DType::F16,
                    extents: vec![SymExpr::Const(32), SymExpr::Const(256)],
                    strides: vec![SymExpr::Const(256), SymExpr::Const(1)],
                    byte_offset,
                    generation: 0,
                    access: seismic_loop_ir::StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            }
        };

        let run_with_used = |extra_tid: TensorId, lowered_tensors: &[TensorDecl]| {
            let mut synthetic_lowered = prepared.lowered_kernels().to_vec();
            synthetic_lowered[0]
                .used_origin_aligned_16b
                .insert(extra_tid);
            collect_normalized_manifest_obligations(
                "dense_gemm_16b_subview",
                prepared.artifact(),
                &kernels,
                &synthetic_lowered,
                &layout.specialized_extent_bounds,
                &HashMap::new(),
                lowered_tensors,
                &layout.tensor_params,
                &layout.scratch_tensor_layouts,
            )
        };

        // 1. Exact falsifier: 16B-aligned owner tensor (`out`, offset 0) + subview
        //    sharing its `StorageId` at `+2B` offset MUST NOT be treated as 16B-aligned
        //    and must fail closed.
        let subview_plus_2 = TensorId(900);
        let tensors_plus_2 = vec![
            mk_decl(out_param.tensor_id, out_param.storage_id, SymExpr::Const(0)),
            mk_decl(subview_plus_2, out_param.storage_id, SymExpr::Const(2)),
        ];
        let err_plus_2 = run_with_used(subview_plus_2, &tensors_plus_2).expect_err(
            "16B-aligned owner tensor + +2B subview must NOT be mapped as 16B-aligned",
        );
        assert!(
            matches!(
                err_plus_2,
                CompilationError::Codegen(CompileBridgeError::AbiMismatch { ref detail, .. })
                    if detail.contains("0 mod 16")
            ),
            "expected AbiMismatch mentioning 0 mod 16 for +2B subview, got {err_plus_2:?}"
        );

        // A four-byte load through a +4 subview still relies on the owner's
        // origin. Its own TensorId would claim an untrue 16-byte guarantee.
        let subview_plus_4 = TensorId(903);
        let tensors_plus_4 = [
            mk_decl(subview_plus_4, out_param.storage_id, SymExpr::Const(4)),
            mk_decl(out_param.tensor_id, out_param.storage_id, SymExpr::Const(0)),
        ];
        let mut ctx = LoweringContext::default();
        let (buffer_count, _) = assign_region_buffer_ordinals(
            &tensors_plus_4,
            &[],
            &HashSet::from([out_param.tensor_id]),
            &HashMap::new(),
            &mut ctx,
        );
        assert_eq!(buffer_count, 1);
        assert_eq!(ctx.abi.tensor_ordinals[&subview_plus_4], 0);
        assert!(!ctx.abi.tensor_origin_aligned_16b.contains(&subview_plus_4));
        assert!(run_with_used(subview_plus_4, &tensors_plus_4).is_err());
        let owner = ctx.abi.aligned_binding_origin(subview_plus_4).unwrap();
        assert_eq!(owner, out_param.tensor_id);
        let (obs, _) = run_with_used(owner, &tensors_plus_4).expect("bound origin proof");
        assert!(obs.iter().any(|ob| matches!(
            ob,
            ProofObligation::AlignedOrigin { tensor, align_bytes: 16, .. } if *tensor == owner
        )));

        // 2. Unproven symbolic subview offset on the owner's `StorageId` must fail closed.
        let subview_unproven = TensorId(901);
        let tensors_unproven = vec![
            mk_decl(out_param.tensor_id, out_param.storage_id, SymExpr::Const(0)),
            mk_decl(
                subview_unproven,
                out_param.storage_id,
                SymExpr::Param(ValId(99)),
            ),
        ];
        assert!(
            matches!(
                run_with_used(subview_unproven, &tensors_unproven),
                Err(CompilationError::Codegen(CompileBridgeError::AbiMismatch { .. }))
            ),
            "unproven symbolic subview offset must fail closed"
        );

        // 3. Completely unresolved TensorId must fail closed (never silently skipped).
        let unresolved_tid = TensorId(999);
        assert!(
            matches!(
                run_with_used(unresolved_tid, &[]),
                Err(CompilationError::Codegen(CompileBridgeError::AbiMismatch { .. }))
            ),
            "unresolved used_origin_aligned_16b tensor must fail closed"
        );

        // 4. Positive control: subview with relative offset statically proven 0 mod 16
        //    (both from owner offset 0 and with cancelling symbolic base offset) maps
        //    to the bound owner and emits `ProofObligation::AlignedOrigin { align_bytes: 16 }`.
        let subview_aligned_sym = TensorId(902);
        let tensors_aligned_sym = vec![
            mk_decl(
                out_param.tensor_id,
                out_param.storage_id,
                SymExpr::Add(Box::new(SymExpr::Param(ValId(99))), Box::new(SymExpr::Const(2))),
            ),
            mk_decl(
                subview_aligned_sym,
                out_param.storage_id,
                SymExpr::Add(
                    Box::new(SymExpr::Param(ValId(99))),
                    Box::new(SymExpr::Const(18)),
                ),
            ),
        ];
        let (obs_aligned, _) = run_with_used(subview_aligned_sym, &tensors_aligned_sym)
            .expect("subview with relative offset 18 - 2 == 16 (0 mod 16) must succeed");
        assert!(
            obs_aligned.iter().any(|ob| matches!(
                ob,
                ProofObligation::AlignedOrigin {
                    tensor,
                    align_bytes: 16,
                    ..
                } if *tensor == out_param.tensor_id
            )),
            "expected AlignedOrigin(16) on owner `out` for 0-mod-16 subview, got {obs_aligned:?}"
        );
    }

    #[test]
    fn lfm3_attention_kv_prefill_region_fuses_epilogue_and_forbids_duplicate_fa_launch() {
        use seismic_lang::registry;
        use seismic_lang::program::ConstValue;
        use seismic_schedule::planning::build_plan_graph_for_device_spec;
        use seismic_schedule::planning::partition::visit_plan_graph_recipes;
        use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;

        let source = include_str!("../../../../engine/kernels/computations/attention.seismic");
        let ast = parse_module(source).expect("parse attention.seismic");
        let checked = check_module(source, &ast).expect("check attention.seismic");

        // Exact LFM3-1.7B attention_kv bindings:
        // dense f16 KV cache, separate head gate, query_norm, key_norm, fresh K/V.
        let f16 = registry::representation("f16").expect("f16");
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), f16);
        bindings.reprs.insert("K".into(), f16);
        bindings.reprs.insert("V".into(), f16);
        bindings.consts.insert(
            "ROTARY_LAYOUT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryLayout".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert(
            "ROTARY_PLACEMENT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryPlacement".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
        bindings.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
        bindings.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
        bindings.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
        bindings.optional_ports.insert("gate".into(), true);
        bindings.optional_ports.insert("fresh_k".into(), true);
        bindings.optional_ports.insert("fresh_v".into(), true);
        bindings.optional_ports.insert("query_norm".into(), true);
        bindings.optional_ports.insert("key_norm".into(), true);
        bindings.optional_ports.insert("value_norm".into(), false);
        bindings.optional_ports.insert("sinks".into(), false);
        bindings.optional_ports.insert("selection".into(), false);
        bindings.optional_ports.insert("selected_rows".into(), false);
        bindings.optional_ports.insert("selected".into(), false);
        bindings.optional_ports.insert("history_v".into(), true);
        bindings.known_dims.insert("W".into(), 128);
        bindings.known_dims.insert("G".into(), 4);

        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize lfm3 attention_kv");
        let lifted = lift_monomorphized_entry(&mono).expect("lift lfm3 attention_kv");

        let cuda_spec = test_cuda_device_spec(86);
        let metal_spec = test_metal_device_spec(
            9,
            false,
            vec![seismic_operand::MatrixAtomSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: seismic_operand::recipe::MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: seismic_operand::MatrixScaleSupport::None,
                layout: seismic_operand::recipe::MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
        );

        for (name, spec) in [("metal-apple9", metal_spec), ("cuda-sm86", cuda_spec)] {
            let opts = RowRegime::Prefill
                .apply_to_options(
                    ScheduleProgramOptions::for_device(&spec)
                        .with_precision(lifted.program.precision.clone()),
                )
                .with_known_head_dim_w(128)
                .with_known_group_heads_g(4);
            let composed = seismic_schedule::planning::region_compose::compose_region_for_device_spec(
                &[seismic_schedule::planning::region_compose::RegionEntryInput {
                    entry_name: "attention_kv".to_string(),
                    bindings_signature: "lfm3_f16".to_string(),
                    program: lifted.program.clone(),
                    port_bindings: Vec::new(),
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                seismic_schedule::planning::region_compose::RegionDispatchRegime::Prefill {
                    batch_m: 2048,
                },
                &spec,
            )
            .expect("compose singleton attention_kv region");
            let plan_graph = build_plan_graph_from_composed_for_device_spec(
                &composed,
                &spec,
                Some(2048),
                Some(&opts),
                None,
                None,
            )
            .expect("plan graph");
            let mut visited = 0usize;
            let mut verified_count = 0usize;
            let mut first_legal = None;
            let mut first_rejection = None;
            let mut cache = LoweringPlanCache::default();
            visit_plan_graph_recipes(&plan_graph, &composed.program, true, &spec, false, None, |recipe| {
                visited += 1;
                let (ra, v) = match verify_region_for_search(
                    &composed.program, recipe.materialize(),
                    Some(&composed.stmt_origin_map), Some(&plan_graph.val_equiv),
                    &spec, &opts, &mut cache, &recipe,
                ) {
                    Ok(pair) => pair,
                    Err(err) => {
                        first_rejection.get_or_insert(err);
                        return Ok(());
                    }
                };
                first_legal.get_or_insert(visited);
                verified_count += 1;
                // Regression guard for P0-ATTN: `attention_kv` prefill must produce
                // exactly 5 launches (#0 prepared_k, #1 prepared_v, #2 history append,
                // #3 publish, #4 fused Fa2Prefill including gated epilogue) — NEVER a
                // 6th duplicate scalar launch re-executing `outer_par_for_sid`!
                assert_eq!(
                    v.launches.len(),
                    5,
                    "[{name}] expected exactly 5 launches (no duplicate k#5 scalar FA loop), got {}",
                    v.launches.len()
                );
                let fa_launches: Vec<usize> = v
                    .launches
                    .iter()
                    .enumerate()
                    .filter_map(|(i, launch)| launch.0.flash_attention_mma.is_some().then_some(i))
                    .collect();
                assert_eq!(
                    fa_launches,
                    vec![4],
                    "[{name}] expected launch #4 to own FlashAttentionMmaPlan"
                );
                // Full codegen + emission verification (`try_finish_module()`) on all 5 launches!
                if verified_count == 1 {
                    let winning = ra.into_execution(0, Vec::new());
                    let (_art, _low, lowered_kernels, _ctx) = inspect_region(
                        "attention_kv", &composed, &winning, &spec, &opts, v.materialize(),
                    )
                    .unwrap_or_else(|e| {
                        panic!("[{name}] inspect_region failed: {e}")
                    });
                    assert_eq!(
                        lowered_kernels.len(),
                        5,
                        "[{name}] expected 5 verified lowered kernels"
                    );
                    assert!(
                        !lowered_kernels[4].source.text.is_empty(),
                        "[{name}] k#4 must emit non-empty verified kernel source"
                    );
                }
                // Negative witness on the fail-closed duplicate-StmtId invariant:
                // cloning launch #4's graph without FlashAttentionMma onto a synthetic
                // 6th launch referencing the same `outer_par_for_sid` must fail closed.
                let mut dup_launches = v.launches.clone();
                let (mut dup_res, dup_graph) = (*v.launches[4]).clone();
                dup_res.flash_attention_mma = None;
                dup_launches.push(Arc::new((dup_res, dup_graph)));
                let dup_err = verify_disjoint_referenced_stmts_across_launches(&dup_launches)
                    .expect_err("duplicate StmtId across launches must fail closed");
                assert!(
                    matches!(dup_err, LaunchRealizationError::Infeasible(_)),
                    "[{name}] expected Infeasible error for duplicate StmtId, got {dup_err:?}"
                );
                Ok(())
            }).expect("propose alts");
            assert!(visited > 0, "[{name}] expected region alternatives");
            eprintln!("[{name}/prefill] proposals={visited} first_legal={first_legal:?} legal={verified_count}");
            assert!(
                verified_count > 0,
                "[{name}] at least one LFM3 attention_kv prefill alternative must verify, first rejection: {first_rejection:?}"
            );

            // Positive witness for Decode Split-KV (`Partial` + `Merge` sharing one
            // outer `StmtId`): must verify cleanly and NEVER be rejected as duplicate!
            let decode_opts = RowRegime::Decode
                .apply_to_options(
                    ScheduleProgramOptions::for_device(&spec)
                        .with_precision(lifted.program.precision.clone()),
                )
                .with_known_head_dim_w(128)
                .with_known_group_heads_g(4);
            let decode_pg = build_plan_graph_for_device_spec(
                &lifted.program,
                &spec,
                &lifted.program.precision,
                Some(1),
                None,
            )
            .expect("decode plan graph");
            let mut decode_visited = 0usize;
            let mut decode_first = None;
            let mut first_rejection = None;
            let mut decode_cache = LoweringPlanCache::default();
            visit_plan_graph_recipes(&decode_pg, &lifted.program, false, &spec, false, None, |recipe| {
                decode_visited += 1;
                if decode_first.is_some() {
                    return Ok(());
                }
                let verified = verify_region_for_search(
                    &lifted.program, recipe.materialize(), None, Some(&decode_pg.val_equiv),
                    &spec, &decode_opts, &mut decode_cache, &recipe,
                );
                if let Ok((_, v)) = verified {
                    decode_first = Some(decode_visited);
                    // Direct positive/negative witness on complementary split-phase sharing:
                    // a 2-stage `(Partial, Merge)` pair sharing one `StmtId` MUST pass,
                    // while `(Partial, Partial)` or a 3rd launch sharing that `StmtId`
                    // MUST fail closed as `Infeasible`.
                    let (base_res, base_graph) = (*v.launches[4]).clone();
                    let mk_split = |role: seismic_schedule::OnlineSoftmaxSplitRole| {
                        let mut r = base_res.clone();
                        r.flash_attention_mma = None;
                        r.online_softmax_split = Some(seismic_schedule::OnlineSoftmaxSplitSpec {
                            role,
                            exp_base: seismic_schedule::OnlineSoftmaxExpBase::Exp2,
                            split_count: SymExpr::Const(4),
                            outer0_extent: SymExpr::Const(1),
                            outer1_extent: SymExpr::Const(4),
                            split_token_axis: seismic_loop_ir::AxisId(0),
                            m_tensor: TensorId(0),
                            l_tensor: TensorId(1),
                            acc_tensor: TensorId(2),
                            g_extent: SymExpr::Const(4),
                            w_extent: SymExpr::Const(128),
                            neg_inf_nan_finalizer_stmts: Vec::new(),
                            split0_only_stmts: Vec::new(),
                            implementation: seismic_schedule::OnlineSoftmaxSplitImpl::Cooperative,
                        });
                        (r, base_graph.clone())
                    };
                    let partial = mk_split(seismic_schedule::OnlineSoftmaxSplitRole::Partial);
                    let merge = mk_split(seismic_schedule::OnlineSoftmaxSplitRole::Merge);
                    verify_disjoint_referenced_stmts_across_launches(&[
                        partial.clone(),
                        merge.clone(),
                    ])
                    .expect("legitimate Partial+Merge split pair sharing one StmtId must pass");
                } else if first_rejection.is_none() {
                    first_rejection = verified.err();
                }
                Ok(())
            }).expect("propose decode alts");
            eprintln!("[{name}/decode] proposals={decode_visited} first_legal={decode_first:?}");
            assert!(
                decode_first.is_some(),
                "[{name}] at least one LFM3 attention_kv decode alternative must verify, first rejection: {first_rejection:?}"
            );
        }
    }

    #[test]
    fn short_conv_rows_prefill_metal_passes_realization_legality() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, StagedBindings,
        };
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
        use seismic_schedule::planning::partition::propose_plan_graph_alternatives_for_device_spec;
        use seismic_schedule::planning::region_compose::{
            compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
        };
        use seismic_schedule::ScheduleProgramOptions;

        let source = include_str!("../../../../engine/kernels/computations/short_conv.seismic");
        let ast = parse_module(source).expect("parse short_conv.seismic");
        let checked = check_module(source, &ast).expect("check short_conv.seismic");
        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".into(), registry::representation("bf16").expect("bf16"));
        let mono = monomorphize_entry(
            &checked,
            "short_conv_rows",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize short_conv_rows");
        let lifted = lift_monomorphized_entry(&mono).expect("lift short_conv_rows");

        let metal_spec = test_metal_device_spec(9, false, Vec::new());

        let opts = RowRegime::Prefill.apply_to_options(
            ScheduleProgramOptions::for_device(&metal_spec)
                .with_precision(lifted.program.precision.clone()),
        );
        let composed = compose_region_for_device_spec(
            &[RegionEntryInput {
                entry_name: "short_conv_rows".to_string(),
                bindings_signature: "bf16".to_string(),
                program: lifted.program.clone(),
                port_bindings: Vec::new(),
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            RegionDispatchRegime::Prefill { batch_m: 360 },
            &metal_spec,
        )
        .expect("compose short_conv_rows");
        let plan_graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &metal_spec,
            Some(360),
            None,
            None,
            None,
        )
        .expect("plan graph");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &plan_graph,
            &composed.program,
            true,
            &metal_spec,
            false,
            None,
        )
        .expect("propose alts").alternatives;
        let mut verified = 0usize;
        let mut last_err = String::new();
        for ra in &alts {
            match verify_region_alternative_realization_legality(
                &composed.program,
                ra,
                Some(&composed.stmt_origin_map),
                &metal_spec,
                &opts,
                None,
            ) {
                Ok(_) => verified += 1,
                Err(e) => last_err = e.to_string(),
            }
        }
        assert!(
            verified > 0,
            "short_conv_rows prefill on Metal must have >= 1 verified alternative; last_err={last_err}"
        );
    }

    #[test]
    fn cpu_parallel_launches_emit_multi_cta_grids_and_execute_bit_exact() {
        use seismic_codegen::cpu::{CompiledCpuKernel, CpuIsa};
        use seismic_lang::registry::representation;
        use seismic_schedule::{DispatchGrid, StepNode};

        const DENSE_SRC: &str =
            include_str!("../../../../engine/kernels/computations/dense.seismic");
        const FEED_FORWARD_SRC: &str =
            include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
        const RESIDUAL_SRC: &str =
            include_str!("../../../../engine/kernels/computations/residual.seismic");

        let host_arch = if cfg!(target_arch = "aarch64") {
            CpuArchKind::Aarch64
        } else {
            CpuArchKind::X86_64
        };
        let host_isa = if cfg!(target_arch = "aarch64") {
            CpuIsa::ArmNeonSdot
        } else {
            CpuIsa::X86Avx512Vnni
        };
        let host_lanes = host_isa.native_simd_lanes();
        let host_cpu_spec = test_baseline_cpu_device_spec(host_arch, host_lanes, "host-cpu");
        let zen4_cpu_spec = {
            let mut caps = DeviceCapabilities {
                subgroup: SubgroupContract::NoSubgroup,
                ..Default::default()
            };
            caps.packed_dots.push(seismic_operand::PackedDotSpec {
                lanes_per_acc: 4,
                input_bits: 8,
                intermediate_bits: 32,
                acc_bits: 32,
                saturates_intermediate: false,
                saturates_acc: false,
                packed_4x8_input: true,
                hardware_accelerated: true,
                sign_modes: vec![
                    seismic_operand::recipe::PackedDotSignMode::SignedSigned,
                    seismic_operand::recipe::PackedDotSignMode::MixedSignedness,
                ],
            });
            test_cpu_device_spec(CpuArchKind::X86_64, 16, "cpu-amd-zen4", caps)
        };

        let precision = PrecisionContract::default_fidelity_margin();

        // 1. `project_rows` (q8g32s) prefill on Zen 4 CPU: MUST emit multi-CTA grid (not [1, 1, 1]).
        let mut proj_spec = StagedBindings::default();
        proj_spec
            .reprs
            .insert("A".to_owned(), representation("f16").expect("f16"));
        proj_spec
            .reprs
            .insert("W".to_owned(), representation("q8g32s").expect("q8g32s"));
        proj_spec
            .reprs
            .insert("Y".to_owned(), representation("f32").expect("f32"));
        proj_spec.optional_ports.insert("weight_scale".to_owned(), false);
        proj_spec.optional_ports.insert("weight_bound".to_owned(), false);

        let proj_compiled = compile_for_device_with_regime(
            DENSE_SRC,
            "project_rows",
            &proj_spec,
            precision.clone(),
            &zen4_cpu_spec,
            RowRegime::Prefill,
        )
        .expect("Zen 4 CPU project_rows q8g32s prefill compile");
        let proj_kernels: Vec<_> = proj_compiled
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert!(!proj_kernels.is_empty());
        for (i, k) in proj_kernels.iter().enumerate() {
            eprintln!(
                "[CPU Zen4 project_rows q8g32s Prefill k{i}] grid={:?} block={:?} mrw={} tp={} nodes={:?}",
                k.grid(),
                k.block(),
                k.multi_row_warp_mapping().is_some(),
                k.tile_pipeline().is_some(),
                k.graph()
                    .nodes
                    .iter()
                    .map(|n| match &n.kind {
                        ScheduledNodeKind::ExactOrderedParallelOut { parallel_output_axes, .. } => {
                            format!("EOPO(axes={parallel_output_axes:?})")
                        }
                        ScheduledNodeKind::Contract { tile_m, tile_n, tile_k, .. } => {
                            format!("Contract({tile_m}x{tile_n}x{tile_k})")
                        }
                        ScheduledNodeKind::ControlOrScalar { .. } => "ControlOrScalar".to_string(),
                        other => format!("{other:?}"),
                    })
                    .collect::<Vec<_>>()
            );
        }
        assert!(
            proj_kernels.iter().any(|k| !matches!(
                k.grid(),
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
            )),
            "CPU project_rows prefill must emit a non-unit multi-CTA grid, got {:?}",
            proj_kernels.iter().map(|k| k.grid()).collect::<Vec<_>>()
        );

        // 2. `dense_expand` (q8g32s) prefill on Zen 4 CPU via BOTH `compile_for_device_with_regime`
        //    AND direct `build_resolved_artifact_from_computation` (the exact region path used by TargetProgram):
        //    MUST emit multi-CTA grids (not [1, 1, 1] ControlOrScalar).
        let mut expand_spec = StagedBindings::default();
        expand_spec.consts.insert(
            "ACT".to_owned(),
            seismic_lang::program::ConstValue::EnumVariant {
                enum_name: "GluActivation".to_owned(),
                ordinal: 0,
            },
        );
        expand_spec
            .optional_ports
            .insert("GLU_LIMIT".to_owned(), false);
        expand_spec
            .reprs
            .insert("A".to_owned(), representation("f16").expect("f16"));
        expand_spec
            .reprs
            .insert("NW".to_owned(), representation("f32").expect("f32"));
        expand_spec
            .reprs
            .insert("GW".to_owned(), representation("q8g32s").expect("q8g32s"));
        expand_spec
            .reprs
            .insert("UW".to_owned(), representation("q8g32s").expect("q8g32s"));
        expand_spec.optional_ports.insert("norm".to_owned(), false);
        expand_spec
            .optional_ports
            .insert("gate_scale".to_owned(), false);
        expand_spec
            .optional_ports
            .insert("up_scale".to_owned(), false);
        expand_spec
            .optional_ports
            .insert("gate_bound".to_owned(), false);
        expand_spec
            .optional_ports
            .insert("up_bound".to_owned(), false);
        let expand_compiled = compile_for_device_with_regime(
            FEED_FORWARD_SRC,
            "dense_expand",
            &expand_spec,
            precision.clone(),
            &zen4_cpu_spec,
            RowRegime::Prefill,
        )
        .expect("Zen 4 CPU dense_expand q8g32s prefill compile");
        let expand_kernels: Vec<_> = expand_compiled
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        for (i, k) in expand_kernels.iter().enumerate() {
            eprintln!(
                "[CPU Zen4 dense_expand q8g32s Prefill k{i}] grid={:?} block={:?} mrw={} tp={}",
                k.grid(),
                k.block(),
                k.multi_row_warp_mapping().is_some(),
                k.tile_pipeline().is_some(),
            );
        }
        assert!(
            expand_kernels.iter().all(|k| !matches!(
                k.grid(),
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
            )),
            "CPU dense_expand prefill launches must all be multi-CTA, got {:?}",
            expand_kernels.iter().map(|k| k.grid()).collect::<Vec<_>>()
        );

        // 2b. Direct `build_resolved_artifact_from_computation` (TargetProgram region path ->
        //     `build_scheduled_launch_from_payload` -> `plan_parallel_or_control_launch_groups`)
        //     on Zen 4 CPU for `project_rows` (q8g32s, Prefill) and `post_norm_residual` (Prefill):
        {
            use seismic_lang::program::{check_module, monomorphize_entry, parse_module};
            use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
            use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
            use seismic_schedule::planning::partition::{
                propose_plan_graph_alternatives_for_device_spec, WinningRegionExecution,
            };
            use seismic_schedule::planning::region_compose::{
                compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
            };

            let check_region_cpu = |label: &str, src: &str, entry: &str, bindings: StagedBindings| {
                let ast = parse_module(src).expect("parse");
                let checked = check_module(src, &ast).expect("check");
                let mono = monomorphize_entry(&checked, entry, bindings, precision.clone())
                    .expect("monomorphize");
                let lifted = lift_monomorphized_entry(&mono).expect("lift");
                let composed = compose_region_for_device_spec(
                    &[RegionEntryInput {
                        entry_name: entry.to_string(),
                        bindings_signature: label.to_string(),
                        program: lifted.program.clone(),
                        port_bindings: Vec::new(),
                        parallel_domain: Default::default(),
                        resource_estimate: Default::default(),
                    }],
                    RegionDispatchRegime::Prefill { batch_m: 64 },
                    &zen4_cpu_spec,
                )
                .expect("compose");
                let plan_graph = build_plan_graph_from_composed_for_device_spec(
                    &composed,
                    &zen4_cpu_spec,
                    Some(64),
                    None,
                    None,
                    None,
                )
                .expect("plan_graph");
                let alts = propose_plan_graph_alternatives_for_device_spec(
                    &plan_graph,
                    &composed.program,
                    true,
                    &zen4_cpu_spec,
                    false,
                    None,
                )
                .expect("propose alts").alternatives;
                let opts = RowRegime::Prefill.apply_to_options(
                    ScheduleProgramOptions::for_device(&zen4_cpu_spec)
                        .with_precision(precision.clone()),
                );
                let mut verified_winning: Option<WinningRegionExecution> = None;
                let mut last_err = String::new();
                for ra in &alts {
                    match verify_region_alternative_realization_legality(
                        &composed.program,
                        ra,
                        Some(&composed.stmt_origin_map),
                        &zen4_cpu_spec,
                        &opts,
                        None,
                    ) {
                        Ok(_) => {
                            verified_winning = Some(WinningRegionExecution {
                                exchange: None,
                                region_idx: 0,
                                node_indices: Vec::new(),
                                alternative: ra.alternative.clone(),
                                local_layout: ra.local_layout.clone(),
                                derived_fences: ra.derived_fences.clone(),
                                launch_payloads: ra
                                    .launch_units
                                    .iter()
                                    .map(|u| u.launch_payload.clone())
                                    .collect(),
                                launch_units: ra.launch_units.clone(),
                                origin_sub_dags: ra.origin_sub_dags.clone(),
                                launch_edges: Vec::new(),
                                continuation: ra.continuation.clone(),
                                effects: ra.effects.clone(),
                            });
                            break;
                        }
                        Err(e) => last_err = e.to_string(),
                    }
                }
                let winning = verified_winning.unwrap_or_else(|| {
                    panic!("[{label}] no verified CPU region alternative; last_err={last_err}")
                });
                let (artifact, _, _) = build_resolved_artifact_from_computation(
                    &composed.program,
                    &winning,
                    Some(&composed.stmt_origin_map),
                    &zen4_cpu_spec,
                    &opts,
                )
                .unwrap_or_else(|e| panic!("[{label}] build_resolved_artifact_from_computation failed: {e}"));
                let kernels: Vec<_> = artifact
                    .step_graph()
                    .nodes()
                    .iter()
                    .filter_map(|n| match n {
                        StepNode::Kernel(k) => Some(k),
                        _ => None,
                    })
                    .collect();
                assert!(!kernels.is_empty(), "[{label}] expected >=1 kernel");
                for (i, k) in kernels.iter().enumerate() {
                    eprintln!(
                        "[Region CPU Zen4 {label} k{i}] grid={:?} block={:?} mrw={} tp={} nodes={:?}",
                        k.grid(),
                        k.block(),
                        k.multi_row_warp_mapping().is_some(),
                        k.tile_pipeline().is_some(),
                        k.graph()
                            .nodes
                            .iter()
                            .map(|n| match &n.kind {
                                ScheduledNodeKind::ExactOrderedParallelOut {
                                    parallel_output_axes,
                                    ..
                                } => format!("EOPO(axes={parallel_output_axes:?})"),
                                ScheduledNodeKind::Contract {
                                    tile_m,
                                    tile_n,
                                    tile_k,
                                    ..
                                } => format!("Contract({tile_m}x{tile_n}x{tile_k})"),
                                ScheduledNodeKind::ControlOrScalar { .. } => {
                                    "ControlOrScalar".to_string()
                                }
                                other => format!("{other:?}"),
                            })
                            .collect::<Vec<_>>()
                    );
                }
                assert!(
                    kernels.iter().all(|k| !matches!(
                        k.grid(),
                        DispatchGrid::Direct([
                            SymExpr::Const(1),
                            SymExpr::Const(1),
                            SymExpr::Const(1)
                        ])
                    )),
                    "[{label}] Region CPU path must emit multi-CTA grids (never [1, 1, 1]), got {:?}",
                    kernels.iter().map(|k| k.grid()).collect::<Vec<_>>()
                );
                assert!(
                    kernels.iter().all(|k| k.graph().nodes.iter().all(|n| !matches!(
                        n.kind,
                        ScheduledNodeKind::ControlOrScalar { .. }
                    ))),
                    "[{label}] Region CPU parallel launch must NOT fall back to ControlOrScalar"
                );
            };

            check_region_cpu("project_rows_q8g32s", DENSE_SRC, "project_rows", proj_spec.clone());
            let mut norm_b = StagedBindings::default();
            norm_b
                .reprs
                .insert("NW".to_owned(), representation("f32").expect("f32"));
            check_region_cpu("post_norm_residual", RESIDUAL_SRC, "post_norm_residual", norm_b);
        }

        // 3. `post_norm_residual` on host CPU: MUST emit multi-CTA grid `[M, 1, 1]` (not `[1, 1, 1]`).
        let mut norm_spec = StagedBindings::default();
        norm_spec
            .reprs
            .insert("NW".to_owned(), representation("f32").expect("f32"));
        let norm_compiled = compile_for_device_with_regime(
            RESIDUAL_SRC,
            "post_norm_residual",
            &norm_spec,
            precision.clone(),
            &host_cpu_spec,
            RowRegime::Prefill,
        )
        .expect("host CPU post_norm_residual prefill compile");
        let norm_k0 = norm_compiled
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("post_norm_residual kernel node");
        eprintln!(
            "[CPU host post_norm_residual Prefill] grid={:?} block={:?}",
            norm_k0.grid(),
            norm_k0.block(),
        );
        assert!(
            !matches!(
                norm_k0.grid(),
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
            ),
            "CPU post_norm_residual must emit a multi-CTA grid, got {:?}",
            norm_k0.grid()
        );

        // 4. True scalar/control kernel on CPU MUST stay `[1, 1, 1]` `ControlOrScalar`.
        let scalar_src = r#"
fn scalar_bump(
    x: &[1] f32,
    y: &mut [1] f32,
) {
    y[0] = x[0] + 2.0;
}
"#;
        let scalar_compiled = compile_for_device_with_regime(
            scalar_src,
            "scalar_bump",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            &host_cpu_spec,
            RowRegime::Decode,
        )
        .expect("host CPU scalar_bump compile");
        let scalar_k0 = scalar_compiled
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("scalar_bump kernel node");
        assert_eq!(
            *scalar_k0.grid(),
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            "true scalar CPU kernel must stay unit [1, 1, 1] grid"
        );
        assert!(
            scalar_k0
                .graph()
                .nodes
                .iter()
                .all(|n| matches!(n.kind, ScheduledNodeKind::ControlOrScalar { .. })),
            "true scalar CPU kernel must stay ControlOrScalar"
        );

        // 5. Execute a real 2D parallel contraction/elementwise kernel on host CPU across
        //    multiple threads via `run_compiled_cpu_cta_item` and verify:
        //    - `groups[0] * groups[1] * groups[2] > 1` (multi-core!),
        //    - bit-exact parity against single-core reference!
        let matmul_src = r#"
fn matmul_2d<dim M, dim N, dim K>(
    a: &[M, K] f32,
    b: &[N, K] f32,
    y: &mut [M, N] f32,
) {
    par for m in 0..M {
        par for n in 0..N {
            let acc: f32 = reduce(Sum) for k in 0..K {
                a[m, k] * b[n, k]
            };
            y[m, n] = acc;
        }
    }
}
"#;
        let matmul_compiled = compile_for_device_with_regime(
            matmul_src,
            "matmul_2d",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            &host_cpu_spec,
            RowRegime::Prefill,
        )
        .expect("host CPU matmul_2d compile");
        let mm_k0 = matmul_compiled
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("matmul_2d kernel node");
        let mm_src = matmul_compiled.lowered_kernels()[0]
            .cpu_c_source
            .as_ref()
            .expect("matmul_2d must emit CPU C source");
        let (dylib_bytes, digest) = CompiledCpuKernel::compile_to_shared_lib_bytes(
            host_isa,
            &mm_src.c_entry_name,
            &mm_src.c_source,
        )
        .expect("compile CPU C kernel");
        let compiled_kernel = CompiledCpuKernel::load_from_shared_lib_bytes(
            host_isa,
            mm_src.c_entry_name.clone(),
            digest,
            &dylib_bytes,
        )
        .expect("load CPU dylib");

        const M: usize = 16;
        const N: usize = 24;
        const K: usize = 32;
        let a: Vec<f32> = (0..M * K)
            .map(|i| ((i as i32 * 17 - 13) % 29) as f32 * 0.125)
            .collect();
        let b: Vec<f32> = (0..N * K)
            .map(|i| ((i as i32 * 23 - 7) % 31) as f32 * 0.125)
            .collect();
        let mut expected = vec![0.0f32; M * N];
        for m in 0..M {
            for n in 0..N {
                let mut acc = 0.0f32;
                for k in 0..K {
                    acc += a[m * K + k] * b[n * K + k];
                }
                expected[m * N + n] = acc;
            }
        }

        // Resolve grid dimensions and ABI scalar words from `dispatch_layout()`.
        let layout = matmul_compiled.dispatch_layout();
        let mut extents: HashMap<(TensorId, usize), i64> = HashMap::new();
        let mut param_vals: HashMap<ValId, i64> = HashMap::new();
        let tensor_shapes: [[i64; 2]; 3] = [[M as i64, K as i64], [N as i64, K as i64], [M as i64, N as i64]];
        for (i, tp) in layout.tensor_params.iter().enumerate() {
            let [d0, d1] = tensor_shapes[i];
            extents.insert((tp.tensor_id, 0), d0);
            extents.insert((tp.tensor_id, 1), d1);
        }
        let mut words = vec![0u64; layout.word_count];
        for ext in &layout.all_tensor_extents {
            if let Some(&val) = extents.get(&(ext.tensor_id, ext.axis)) {
                words[ext.word_offset] = val as u64;
                if let SymExpr::Param(vid) = ext.expr {
                    param_vals.insert(vid, val);
                }
            }
        }
        for &(vid, _, word_offset) in &layout.param_words {
            if let Some(&val) = param_vals.get(&vid) {
                words[word_offset] = val as u64;
            }
        }
        let eval_dim = |expr: &SymExpr| -> u64 {
            fn ev(
                e: &SymExpr,
                extents: &HashMap<(TensorId, usize), i64>,
                params: &HashMap<ValId, i64>,
            ) -> i64 {
                match e {
                    SymExpr::Const(c) => *c,
                    SymExpr::Param(v) => params[v],
                    SymExpr::Extent { tensor, axis } => extents[&(*tensor, *axis)],
                    SymExpr::Add(x, y) => ev(x, extents, params) + ev(y, extents, params),
                    SymExpr::Sub(x, y) => ev(x, extents, params) - ev(y, extents, params),
                    SymExpr::Mul(x, y) => ev(x, extents, params) * ev(y, extents, params),
                    SymExpr::FloorDiv(x, y) => ev(x, extents, params) / ev(y, extents, params),
                    SymExpr::CeilDiv(x, y) => {
                        let a = ev(x, extents, params);
                        let b = ev(y, extents, params);
                        (a + b - 1) / b
                    }
                    SymExpr::Min(x, y) => ev(x, extents, params).min(ev(y, extents, params)),
                    SymExpr::Max(x, y) => ev(x, extents, params).max(ev(y, extents, params)),
                    other => panic!("unexpected SymExpr in CPU test grid: {other:?}"),
                }
            }
            ev(expr, &extents, &param_vals) as u64
        };
        let DispatchGrid::Direct([gx_e, gy_e, gz_e]) = mm_k0.grid() else {
            panic!("expected Direct grid on CPU matmul_2d");
        };
        let groups = [eval_dim(gx_e), eval_dim(gy_e), eval_dim(gz_e)];
        let total_ctas = groups[0] * groups[1] * groups[2];
        assert!(
            total_ctas > 1,
            "CPU matmul_2d must emit multi-CTA grid (groups[0]*groups[1]*groups[2] > 1), got {groups:?}"
        );
        let block_x = mm_k0.block()[0].max(1);
        let workers = 4;
        let items = total_ctas;
        assert!(
            items > 1,
            "CPU matmul_2d must have >1 claimable work items for multi-core dispatch, got items={items} for groups={groups:?}"
        );

        let mut y_par = vec![0.0f32; M * N];
        let mut y_seq = vec![0.0f32; M * N];

        // Single-core execution:
        let bufs_seq = [
            a.as_ptr() as u64,
            b.as_ptr() as u64,
            y_seq.as_mut_ptr() as u64,
        ];
        for item in 0..items {
            unsafe {
                crate::native::cpu::run_compiled_cpu_cta_item(
                    &compiled_kernel,
                    &bufs_seq,
                    &words,
                    groups,
                    block_x,
                    item..item + 1,
                );
            }
        }

        // Multi-threaded execution across 4 OS threads:
        let bufs_par = [
            a.as_ptr() as u64,
            b.as_ptr() as u64,
            y_par.as_mut_ptr() as u64,
        ];
        std::thread::scope(|s| {
            for t in 0..workers {
                let kernel_ref = &compiled_kernel;
                let bufs_ref = &bufs_par;
                let words_ref = &words;
                s.spawn(move || {
                    let mut item = t as u64;
                    while item < items {
                        unsafe {
                            crate::native::cpu::run_compiled_cpu_cta_item(
                                kernel_ref, bufs_ref, words_ref, groups, block_x, item..item + 1,
                            );
                        }
                        item += workers as u64;
                    }
                });
            }
        });

        for i in 0..M * N {
            assert_eq!(
                y_par[i].to_bits(),
                y_seq[i].to_bits(),
                "multi-core vs single-core mismatch at idx {i}: par={} seq={}",
                y_par[i],
                y_seq[i]
            );
            assert_eq!(
                y_par[i].to_bits(),
                expected[i].to_bits(),
                "multi-core vs reference mismatch at idx {i}: got={} expected={}",
                y_par[i],
                expected[i]
            );
        }
        eprintln!(
            "[CPU host matmul_2d] groups={groups:?} block_x={block_x} workers={workers} items={items} -> BIT-EXACT across {workers} threads!"
        );
    }

    #[test]
    fn parallel_eopo_launches_tile_innermost_axis_for_dense_expand_project_rows_and_short_conv() {
        use seismic_lang::registry::representation;
        use seismic_schedule::{AxisBinding, DispatchGrid, GpuAxisDim, StepNode};

        let metal_spec = test_metal_device_spec(9, false, Vec::new());
        let cuda_spec = test_cuda_device_spec(86);
        let vulkan_spec = test_vulkan_rdna3_device_spec(
            Vec::new(),
            SubgroupContract::GuaranteedFixed(32),
        );
        let precision = PrecisionContract::default_fidelity_margin();

        // Use the same composition, admission and winner as a real entry.
        let compile_composed = |entry_name: &str, source: &str, bindings: &StagedBindings, dev_spec: &DeviceSpec| {
            let options = ScheduleProgramOptions::for_device(dev_spec)
                .with_precision(precision.clone())
                .with_row_range(1384..1385);
            compile_for_device_with_options(
                source, entry_name, bindings, precision.clone(), dev_spec, &options,
            ).unwrap_or_else(|error| panic!("{entry_name} on {:?}: {error}", dev_spec.dialect_floor()))
        };

        // 1. `dense_expand` (q8g32s) Prefill: trailing elementwise `silu(gate) * up` (`[O, F]`)
        let ff_src = include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
        let mut de_bindings = StagedBindings::default();
        de_bindings
            .reprs
            .insert("A".to_owned(), representation("bf16").expect("bf16"));
        de_bindings
            .reprs
            .insert("NW".to_owned(), representation("f32").expect("f32"));
        de_bindings
            .reprs
            .insert("GW".to_owned(), representation("q8g32s").expect("q8g32s"));
        de_bindings
            .reprs
            .insert("UW".to_owned(), representation("q8g32s").expect("q8g32s"));
        de_bindings.consts.insert(
            "ACT".to_owned(),
            seismic_lang::program::ConstValue::EnumVariant {
                enum_name: "GluActivation".to_owned(),
                ordinal: 0,
            },
        );
        de_bindings
            .optional_ports
            .insert("GLU_LIMIT".to_owned(), false);
        de_bindings.optional_ports.insert("norm".to_owned(), true);
        de_bindings
            .optional_ports
            .insert("gate_scale".to_owned(), false);
        de_bindings
            .optional_ports
            .insert("up_scale".to_owned(), false);
        de_bindings
            .optional_ports
            .insert("gate_bound".to_owned(), false);
        de_bindings
            .optional_ports
            .insert("up_bound".to_owned(), false);

        // 2. `project_rows` (q8g32s) Prefill: epilogue (`[M, G, N]`)
        let dense_src = include_str!("../../../../engine/kernels/computations/dense.seismic");
        let mut pr_bindings = StagedBindings::default();
        pr_bindings
            .reprs
            .insert("A".to_owned(), representation("bf16").expect("bf16"));
        pr_bindings
            .reprs
            .insert("W".to_owned(), representation("q8g32s").expect("q8g32s"));
        pr_bindings
            .reprs
            .insert("Y".to_owned(), representation("bf16").expect("bf16"));
        pr_bindings
            .optional_ports
            .insert("weight_scale".to_owned(), false);
        pr_bindings
            .optional_ports
            .insert("weight_bound".to_owned(), false);

        // 3. `short_conv_rows` (bf16) Prefill: both 2D launches (`[M, CH]` and `[B, CH]`)
        let sc_src = include_str!("../../../../engine/kernels/computations/short_conv.seismic");
        let mut sc_bindings = StagedBindings::default();
        sc_bindings
            .reprs
            .insert("A".to_owned(), representation("bf16").expect("bf16"));

        let check_eopo_tiled = |label: &str,
                                prepared: &PreparedCompiledKernel,
                                expect_cta_tiled_min: usize| {
            let lowered_kernels = prepared.lowered_kernels();
            let kernels: Vec<_> = prepared.artifact()
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let mut tiled_count = 0usize;
            for (ki, k) in kernels.iter().enumerate() {
                let is_pure_eopo = !k.graph().nodes.is_empty()
                    && k.graph().nodes.iter().all(|n| {
                        matches!(
                            n.kind,
                            ScheduledNodeKind::ExactOrderedParallelOut { .. }
                        )
                    })
                    && k.tile_pipeline().is_none()
                    && k.multi_row_warp_mapping().is_none()
                    && k.flash_attention_mma().is_none()
                    && k.online_softmax_split().is_none();
                let max_rank = k
                    .graph()
                    .nodes
                    .iter()
                    .filter_map(|n| match &n.kind {
                        ScheduledNodeKind::ExactOrderedParallelOut {
                            parallel_output_axes,
                            ..
                        } => Some(parallel_output_axes.len()),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0);
                let has_cta_tiled_x = k.coordinate_map().bindings.iter().any(|(_, b)| {
                    matches!(
                        b,
                        AxisBinding::CtaTiled {
                            dim: GpuAxisDim::X,
                            tile_size,
                            ..
                        } if *tile_size == k.block()[0] && *tile_size > 1
                    )
                });
                let is_row_coop_thread_strided = k.coordinate_map().bindings.iter().any(|(_, b)| {
                    matches!(b, AxisBinding::ThreadStrided { block_x, .. } if *block_x > 1)
                });
                eprintln!(
                    "[{label} k{ki}] grid={:?} block={:?} pure_eopo={is_pure_eopo} rank={max_rank} cta_tiled_x={has_cta_tiled_x} row_coop_ts={is_row_coop_thread_strided} bindings={:?}",
                    k.grid(),
                    k.block(),
                    k.coordinate_map().bindings
                );
                if is_pure_eopo && max_rank >= 2 && !is_row_coop_thread_strided {
                    // Standalone reductions can distribute columns among
                    // warps. Check their coverage separately; they do not
                    // count toward the required scalar epilogue launches.
                    if k.coordinate_map().tiles_output_across_warps(k.graph(), k.block()[0]) {
                        let DispatchGrid::Direct([gx, _, _]) = k.grid() else {
                            panic!("{label} k{ki}: expected direct reduction grid");
                        };
                        let x_tiles = match gx {
                            SymExpr::Min(value, _) => value.as_ref(),
                            other => other,
                        };
                        for (_, binding) in &k.coordinate_map().bindings {
                            let AxisBinding::WarpTiled { subgroup_size, items_per_warp, extent } = binding else { continue };
                            let columns = k.block()[0] / subgroup_size * items_per_warp;
                            assert_eq!(*x_tiles, SymExpr::CeilDiv(
                                Box::new(extent.clone()), Box::new(SymExpr::Const(i64::from(columns))),
                            ).simplify(), "{label} k{ki}: warp tile coverage");
                        }
                        assert!(!lowered_kernels[ki].source.text.is_empty());
                        continue;
                    }
                    assert!(
                        has_cta_tiled_x,
                        "{label} k{ki}: rank-{max_rank} ExactOrderedParallelOut MUST bind innermost axis as CtaTiled(X, block_x={}), got grid={:?} bindings={:?}",
                        k.block()[0],
                        k.grid(),
                        k.coordinate_map().bindings
                    );
                    let DispatchGrid::Direct([gx, _, _]) = k.grid() else {
                        panic!("{label} k{ki}: expected Direct grid");
                    };
                    let gx_uses_ceil_div = matches!(gx, SymExpr::CeilDiv(_, _))
                        || matches!(gx, SymExpr::Min(a, _) if matches!(a.as_ref(), SymExpr::CeilDiv(_, _)));
                    assert!(
                        gx_uses_ceil_div,
                        "{label} k{ki}: CtaTiled(X) grid.x must be CeilDiv(inner, block_x) (or Min(CeilDiv(..), cap)), got {gx:?}"
                    );
                    if let Some(lk) = lowered_kernels.get(ki) {
                        assert!(
                            !lk.source.text.is_empty(),
                            "{label} k{ki}: emitted kernel source must be non-empty"
                        );
                        let has_grid_stride_with_smem = k.budget().smem_bytes > 0
                            && (!k.coordinate_map().grid_stride_domains.is_empty()
                                || k.coordinate_map().bindings.iter().any(|(_, b)| {
                                    matches!(b, AxisBinding::CtaGridStrided { .. })
                                }));
                        if !has_grid_stride_with_smem {
                            assert!(
                                !lk.source.text.contains("threadgroup_barrier")
                                    && !lk.source.text.contains("bar.sync"),
                                "{label} k{ki}: CtaTiled launch without grid-stride SMEM should not emit CTA barriers; source:\n{}",
                                &lk.source.text[..lk.source.text.len().min(1200)]
                            );
                        }
                    }
                    tiled_count += 1;
                }
            }
            assert!(
                tiled_count >= expect_cta_tiled_min,
                "{label}: expected at least {expect_cta_tiled_min} CtaTiled(X) rank>=2 EOPO launch(es), found {tiled_count}"
            );
        };

        for (dev_label, dev_spec) in [
            ("Metal Apple9", &metal_spec),
            ("CUDA SM86", &cuda_spec),
            ("Vulkan RDNA3", &vulkan_spec),
        ] {
            let de = compile_composed("dense_expand", ff_src, &de_bindings, dev_spec);
            check_eopo_tiled(&format!("{dev_label} dense_expand"), &de, 1);

            let pr = compile_composed("project_rows", dense_src, &pr_bindings, dev_spec);
            assert_eq!(
                pr.lowered_kernels().len(),
                1,
                "{dev_label} project_rows (unscaled) must absorb its direct store epilogue into 1 launch"
            );
            check_eopo_tiled(&format!("{dev_label} project_rows"), &pr, 0);

            let sc = compile_composed("short_conv_rows", sc_src, &sc_bindings, dev_spec);
            check_eopo_tiled(&format!("{dev_label} short_conv_rows"), &sc, 2);
        }
    }

    #[test]
    fn cta_tiled_asymmetric_capped_xyz_odd_tails_fused_siblings_and_local_scratch_guard() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            AxisId, Block, ControlScopeId, StorageAccess, StorageId, WorkDomainKind,
        };
        use seismic_schedule::{AxisBinding, CtaGridStrideDomain, DispatchGrid, GpuAxisDim};

        // Build two fused participant-local 3D siblings over odd extents (Z=17, Y=13, X=29)
        // with block_x=8 (tiles_x = ceil(29/8) = 4, odd tail 5 lanes) under asymmetric caps
        // max_grid_dim = [3, 5, 7] so ALL THREE dimensions overflow simultaneously.
        let make_3d_tensor = |tid: TensorId, sid: StorageId| TensorDecl {
            id: tid,
            role: TensorRole::Output,
            view: seismic_loop_ir::PhysicalView {
                storage: sid,
                repr: seismic_lang::registry::dense(DType::F32),
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(17), SymExpr::Const(13), SymExpr::Const(29)],
                strides: vec![SymExpr::Const(13 * 29), SymExpr::Const(29), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };
        let make_3d_for = |base_sid: u32,
                           base_ax: u32,
                           wd: u32,
                           src_tid: TensorId,
                           dst_tid: TensorId,
                           val_id: u32| {
            let ax_z = AxisId(base_ax);
            let ax_y = AxisId(base_ax + 1);
            let ax_x = AxisId(base_ax + 2);
            let inner = Block {
                domain: WorkDomainId(wd),
                scope: ControlScopeId(0),
                params: Vec::new(),
                local_scratches: Vec::new(),
                stmts: vec![
                    (
                        StmtId(base_sid + 3),
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: ValId(val_id),
                            tensor: src_tid,
                            indices: vec![
                                PureExpr::Axis(ax_z),
                                PureExpr::Axis(ax_y),
                                PureExpr::Axis(ax_x),
                            ],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(base_sid + 4),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: dst_tid,
                            indices: vec![
                                PureExpr::Axis(ax_z),
                                PureExpr::Axis(ax_y),
                                PureExpr::Axis(ax_x),
                            ],
                            value: PureExpr::Val(ValId(val_id)),
                        },
                    ),
                ],
                yields: Vec::new(),
            };
            let for_x = (
                StmtId(base_sid + 2),
                Stmt::For {
                    domain: WorkDomainId(wd),
                    axis: ax_x,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(29),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: Vec::new(),
                    body: inner,
                },
            );
            let for_y = (
                StmtId(base_sid + 1),
                Stmt::For {
                    domain: WorkDomainId(wd),
                    axis: ax_y,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(13),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: Vec::new(),
                    body: Block {
                        domain: WorkDomainId(wd),
                        scope: ControlScopeId(0),
                        params: Vec::new(),
                        local_scratches: Vec::new(),
                        stmts: vec![for_x],
                        yields: Vec::new(),
                    },
                },
            );
            (
                StmtId(base_sid),
                Stmt::For {
                    domain: WorkDomainId(wd),
                    axis: ax_z,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(17),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: Vec::new(),
                    body: Block {
                        domain: WorkDomainId(wd),
                        scope: ControlScopeId(0),
                        params: Vec::new(),
                        local_scratches: Vec::new(),
                        stmts: vec![for_y],
                        yields: Vec::new(),
                    },
                },
            )
        };

        let tensors = vec![
            make_3d_tensor(TensorId(0), StorageId(0)),
            make_3d_tensor(TensorId(1), StorageId(1)),
            make_3d_tensor(TensorId(2), StorageId(2)),
        ];
        let sib0 = make_3d_for(1, 0, 1, TensorId(0), TensorId(1), 1);
        let sib1 = make_3d_for(10, 3, 2, TensorId(1), TensorId(2), 2);
        let wds = vec![
            make_wd(0, WorkDomainKind::StraightLine),
            make_wd(1, WorkDomainKind::Parallel),
            make_wd(2, WorkDomainKind::Parallel),
        ];
        let stmts = vec![sib0, sib1];
        let lowered = make_test_lowered_for_grouping(tensors, stmts.clone(), wds);
        let grouping = plan_parallel_or_control_launch_groups(
            &lowered,
            stmts,
            vec![WorkDomainId(0), WorkDomainId(1), WorkDomainId(2)],
            8,
            8,
            [3, 5, 7],
            None,
            None,
        )
        .expect("asymmetric capped 3D fused siblings must plan cleanly");
        assert_eq!(grouping.groups.len(), 1, "participant-local 3D siblings must fuse into 1 group");
        let group = &grouping.groups[0];
        assert_eq!(group.graph.nodes.len(), 2);
        assert_eq!(
            group.grid,
            DispatchGrid::Direct([SymExpr::Const(3), SymExpr::Const(5), SymExpr::Const(7)]),
            "asymmetric caps [3, 5, 7] must cap logical [4, 13, 17] via legalize_grid"
        );
        let cmap = group
            .coordinate_map_override
            .as_ref()
            .expect("CtaTiled 3D group must provide legalized coordinate map");
        cmap.validate(&group.grid, [8, 1, 1])
            .expect("legalized coordinate map must validate");
        assert_eq!(
            cmap.grid_stride_domains,
            vec![CtaGridStrideDomain {
                dim: GpuAxisDim::X,
                logical_extent: SymExpr::Const(4),
                physical_cap: 3,
            }],
            "overflowing tiled X must record CtaGridStrideDomain(X, logical=4, cap=3)"
        );
        // Verify both fused siblings' axes are bound consistently: Z->CtaGridStrided(Z,7),
        // Y->CtaGridStrided(Y,5), X->CtaTiled(X,8).
        for (ax_z, ax_y, ax_x) in [(AxisId(0), AxisId(1), AxisId(2)), (AxisId(3), AxisId(4), AxisId(5))] {
            assert!(cmap.bindings.iter().any(|(a, b)| *a == ax_z
                && matches!(b, AxisBinding::CtaGridStrided { dim: GpuAxisDim::Z, grid_limit: 7, .. })));
            assert!(cmap.bindings.iter().any(|(a, b)| *a == ax_y
                && matches!(b, AxisBinding::CtaGridStrided { dim: GpuAxisDim::Y, grid_limit: 5, .. })));
            assert!(cmap.bindings.iter().any(|(a, b)| *a == ax_x
                && matches!(b, AxisBinding::CtaTiled { dim: GpuAxisDim::X, tile_size: 8, .. })));
        }

        // Verify exact 1-to-1 coverage of every (z, y, x) in (0..17, 0..13, 0..29)
        // under grid=[3, 5, 7], block=[8, 1, 1], caps=[3, 5, 7], logical_x_tiles=4.
        let mut visits = vec![0u32; 17 * 13 * 29];
        for bz in 0..7u32 {
            let mut z = bz;
            while z < 17 {
                for by in 0..5u32 {
                    let mut y = by;
                    while y < 13 {
                        for bx in 0..3u32 {
                            let mut tile_x = bx;
                            while tile_x < 4 {
                                for tx in 0..8u32 {
                                    let x = tile_x * 8 + tx;
                                    if x < 29 {
                                        visits[(z as usize * 13 + y as usize) * 29 + x as usize] += 1;
                                    }
                                }
                                tile_x += 3;
                            }
                        }
                        y += 5;
                    }
                }
                z += 7;
            }
        }
        assert!(
            visits.iter().all(|&c| c == 1),
            "asymmetric capped X/Y/Z with odd tails must visit every index exactly once"
        );

        // Verify CTA-local scratch prevents CtaTiled across lanes (zero cross-lane scratch aliasing).
        let scratch_tensors = vec![make_1d_tensor_decl(
            TensorId(0),
            StorageId(0),
            64,
            StorageAccess::DeviceReadWrite,
        )];
        let inner_with_scratch = Block {
            domain: WorkDomainId(1),
            scope: ControlScopeId(0),
            params: Vec::new(),
            local_scratches: vec![TensorId(99)],
            stmts: vec![(
                StmtId(3),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(AxisId(1))],
                    value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                },
            )],
            yields: Vec::new(),
        };
        let scratch_2d = (
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(4),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    domain: WorkDomainId(1),
                    scope: ControlScopeId(0),
                    params: Vec::new(),
                    local_scratches: Vec::new(),
                    stmts: vec![(
                        StmtId(2),
                        Stmt::For {
                            domain: WorkDomainId(1),
                            axis: AxisId(1),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(64),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: Vec::new(),
                            body: inner_with_scratch,
                        },
                    )],
                    yields: Vec::new(),
                },
            },
        );
        let scratch_wds = vec![
            make_wd(0, WorkDomainKind::StraightLine),
            make_wd(1, WorkDomainKind::Parallel),
        ];
        let scratch_lowered =
            make_test_lowered_for_grouping(scratch_tensors, vec![scratch_2d.clone()], scratch_wds);
        let scratch_grouping = plan_parallel_or_control_launch_groups(
            &scratch_lowered,
            vec![scratch_2d],
            vec![WorkDomainId(0), WorkDomainId(1)],
            32,
            32,
            [u32::MAX; 3],
            None,
            None,
        )
        .expect("CTA-local scratch 2D launch must still plan");
        let has_cta_tiled = scratch_grouping.groups[0]
            .coordinate_map_override
            .as_ref()
            .is_some_and(|cm| {
                cm.bindings.iter().any(|(_, b)| {
                    matches!(b, seismic_schedule::AxisBinding::CtaTiled { .. })
                })
            });
        assert!(
            !has_cta_tiled,
            "2D launch with CTA-local scratch must NOT CtaTiled across lanes"
        );
    }

    #[test]
    fn lfm3_project_rows_sm86_m1384_realization_and_ptx_audit() {
        use seismic_lang::registry::representation;
        use seismic_schedule::planning::partition::visit_plan_graph_recipes;
        use seismic_schedule::planning::plan_graph::build_plan_graph_from_composed_for_device_spec;
        use seismic_schedule::planning::providers::{
            ContractMapPayload, TypedOpExecutionPayload,
        };
        use seismic_schedule::planning::region_compose::{
            compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
        };
        use seismic_schedule::StepNode;

        let dense_src = include_str!("../../../../engine/kernels/computations/dense.seismic");
        let parsed = parse_module(dense_src).expect("parse dense.seismic");
        let checked = check_module(dense_src, &parsed).expect("check dense.seismic");
        let precision = PrecisionContract::default_fidelity_margin();
        let topo = seismic_topology::fixtures::recorded::rtx3090();
        let cuda_exec = topo
            .executors()
            .iter()
            .find(|e| e.backend() == seismic_topology::BackendName::Cuda)
            .expect("recorded rtx3090 cuda executor");
        // Keep the recorded ISA and limits. The offline topology has no
        // calibrated service prices. Test emission under an explicit synthetic
        // no-reuse model, alongside the actual unresolved quote.
        let recorded = crate::compile_bridge::device_spec_from_topology(cuda_exec);
        let cuda_spec = recorded.clone().with_hierarchy(
            seismic_schedule::without_l2(
                seismic_schedule::contraction_hierarchy(82, false, 35.6, 142.0, 936.0, 2800.0),
            ),
        ).unwrap();
        let cuda_physics = cuda_spec
            .calibrate_fixture(|service| {
                use seismic_operand::PhysicalService::*;
                Ok(match service {
                    DramRead => 936.0,
                    L2Read => 2_800.0,
                    VectorF32 => 35_600.0,
                    Matrix(_) => 142_000.0,
                    Launch => 4_000.0,
                    _ => 1_000.0,
                })
            })
            .expect("calibrate rtx3090 fixture physics");
        let resources = seismic_schedule::physics::ResourceGraph::from_physics(&cuda_physics);
        let opts = RowRegime::Prefill.apply_to_options(
            ScheduleProgramOptions::for_device(&cuda_spec).with_precision(precision.clone()),
        );

        for (a_name, w_name, y_name, has_scale, known_m, set_gkn) in [
            ("bf16", "q8g32s@mma16", "f32", false, None, false),
            ("bf16", "q8g32s@mma16", "f32", true, None, false),
            ("bf16", "q8g32s@mma16", "f32", false, Some(1384u32), true),
            ("bf16", "q8g32s@rows16", "f32", false, None, false),
            ("bf16", "gguf_q8_0", "f32", false, None, false),
            ("bf16", "q8g32s", "f32", false, None, false),
            ("bf16", "q8g32s@mma16", "bf16", false, None, false),
        ] {
            let mut bindings = StagedBindings::default();
            bindings
                .reprs
                .insert("A".to_owned(), representation(a_name).unwrap());
            bindings
                .reprs
                .insert("W".to_owned(), representation(w_name).unwrap());
            bindings
                .reprs
                .insert("Y".to_owned(), representation(y_name).unwrap());
            bindings
                .optional_ports
                .insert("weight_scale".to_owned(), has_scale);
            bindings
                .optional_ports
                .insert("weight_bound".to_owned(), false);
            if let Some(m) = known_m {
                bindings.known_dims.insert("M".to_owned(), m);
            }
            if set_gkn {
                bindings.known_dims.insert("G".to_owned(), 1);
                bindings.known_dims.insert("K".to_owned(), 8192);
                bindings.known_dims.insert("N".to_owned(), 2048);
            }

            let mono =
                monomorphize_entry(&checked, "project_rows", bindings, precision.clone())
                    .expect("mono");
            let lifted = lift_monomorphized_entry(&mono).expect("lift");
            let composed = compose_region_for_device_spec(
                &[RegionEntryInput {
                    entry_name: "project_rows".to_string(),
                    bindings_signature: format!("{a_name}_{w_name}_{y_name}_{has_scale}"),
                    program: lifted.program.clone(),
                    port_bindings: Vec::new(),
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                RegionDispatchRegime::Prefill { batch_m: 1384 },
                &cuda_spec,
            )
            .expect("compose");
            let pg = build_plan_graph_from_composed_for_device_spec(
                &composed,
                &cuda_spec,
                Some(1384),
                None,
                None,
                None,
            )
            .expect("plan_graph");
            let mut legal_alts = Vec::new();
            let mut first_rejections = Vec::new();
            let mut visited = 0;
            let mut cache = LoweringPlanCache::default();
            visit_plan_graph_recipes(
                &pg, &composed.program, true, &cuda_spec, false, None,
                |recipe| {
                    let ai = visited;
                    visited += 1;
                    match verify_region_for_search(
                        &composed.program, recipe.materialize(),
                        Some(&composed.stmt_origin_map), Some(&pg.val_equiv),
                        &cuda_spec, &opts, &mut cache, &recipe,
                    ) {
                        Ok((ra, verified)) => legal_alts.push((ai, ra, verified)),
                        Err(err) if first_rejections.len() < 4 => {
                            first_rejections.push(format!("alt#{ai}: {err:?}"));
                        }
                        Err(_) => {}
                    }
                    Ok(())
                },
            ).expect("propose alts");
            assert!(!legal_alts.is_empty(), "{first_rejections:?}");
            // Audit the realized projection. The optional scaling pass is
            // independent of the choice of projection implementation.
            let legal_specs: Vec<_> = legal_alts
                .iter()
                .map(|(_, ra, _)| ra.launch_units[0].launch_payload.physical_spec.clone())
                .collect();
            let sel = seismic_schedule::planner::evaluate_physical_candidates_with_resources(
                &legal_specs,
                &cuda_physics,
                &resources,
            )
            .expect("evaluate legal alts");
            let inspected = if set_gkn {
                assert!(sel.cost.service_load.missing.is_empty(), "{sel:?}");
                sel.winner_index
            } else {
                // Arbitrary unbound widths do not identify a fastest tile.
                // Inspect a legal MMA witness independently of its rank.
                assert!(legal_specs.iter().all(|spec| spec.is_symbolic()));
                assert!(sel.cost.service_load.missing.contains(
                    seismic_schedule::planner::MissingServiceRates::SYMBOLIC_DOMAIN,
                ));
                legal_alts.iter().position(|(_, ra, _)| matches!(
                    ra.launch_units[0].payload,
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractTensorCoreMma { .. }
                    )
                )).expect("symbolic projection retains a legal MMA implementation")
            };
            let (win_ai, ra, verified) = &legal_alts[inspected];
            let winning = ra.clone().into_execution(0, vec![0]);
            let (art, _lowered, kerns, _ctx) = inspect_region(
                "project_rows", &composed, &winning, &cuda_spec, &opts, verified.materialize(),
            ).expect("emit the admitted projection");

            let step_kernels: Vec<_> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let k0 = step_kernels[0];
            let ptx = &kerns[0].source.text;
            let mma_cnt = ptx.matches("mma.sync").count();
            let cp_async_cnt = ptx.matches("cp.async").count();
            let has_local = ptx.contains(".local");
            eprintln!(
                "[A={a_name} W={w_name} Y={y_name} scale={has_scale} M={known_m:?}] total_alts={} legal={} inspected=alt#{win_ai}({}) launches={} grid={:?} block={:?} tp={:?} mrw={:?} mma.sync={mma_cnt} cp.async={cp_async_cnt} .local={has_local} ptx_len={} rejections={first_rejections:?}",
                visited,
                legal_alts.len(),
                ra.alternative.diagnostic_label,
                kerns.len(),
                k0.grid(),
                k0.block(),
                k0.tile_pipeline().map(|tp| (tp.tile_m, tp.tile_n, tp.tile_k, tp.stage_count)),
                k0.multi_row_warp_mapping().map(|m| (m.tile_m, m.tile_n)),
                ptx.len(),
            );
            if !has_scale {
                assert_eq!(kerns.len(), 1, "unscaled project_rows must emit 1 launch");
                assert!(
                    matches!(
                        ra.alternative.payload,
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractTensorCoreMma { .. }
                        )
                    ),
                    "project_rows prefill must emit the admitted MMA projection"
                );
                assert!(mma_cnt > 0, "unscaled project_rows prefill PTX must emit mma.sync");
            }
        }
    }

    #[test]
    fn p5_production_search_selects_enumerated_policy_with_physical_lowering_witnesses() {
        use seismic_codegen::lower::QuantAccumulationAdmission;
        use seismic_codegen::PdlPolicy;
        use seismic_loop_ir::PrecisionContract;

        let source = r#"
fn sensitive(x: &[4] f32, y: &mut [4] f32) {
    par for i in 0..4 {
        y[i] = exp(x[i]) + rsqrt(x[i]);
    }
}
"#;
        let lift = |precision: &PrecisionContract| {
            let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
            let mono = monomorphize_entry(
                &checked,
                "sensitive",
                StagedBindings::default(),
                precision.clone(),
            )
            .unwrap();
            lift_monomorphized_entry(&mono).unwrap().program
        };

        // 1. CUDA SM120 (Hopper/Blackwell class: PDL + TMA + host poll supported):
        //    Production `inspect_program` must validate cleanly against device capabilities
        //    and emit matching physical PTX witnesses.
        let mut sm120_limits = test_gpu_limits(96 * 1024, 65535);
        sm120_limits.supports_in_dispatch_host_poll = true;
        let sm120 = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([120u8; 16]),
            test_cuda_device_spec(120).capabilities().clone(),
            sm120_limits,
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec {
                execution_domain_ids: (0..170).collect(),
                ..test_hierarchy()
            },
        )
        .unwrap();

        let relaxed = PrecisionContract::default_fidelity_margin();
        let exact = PrecisionContract::Exact;

        let sm120_relaxed_opts = ScheduleProgramOptions::for_device(&sm120)
            .with_precision(relaxed.clone())
            .with_known_head_dim_w(128);
        let (_art, _low, kernels_relaxed, ctx_relaxed) =
            inspect_program(&lift(&relaxed), &sm120, &sm120_relaxed_opts)
                .expect("SM120 relaxed production search + lowering must succeed");
        ctx_relaxed
            .policy
            .validate_for_device(&sm120)
            .expect("selected SM120 relaxed policy must validate");
        assert_eq!(
            ctx_relaxed.policy.precision,
            PrecisionContract::default_fidelity_margin()
        );
        assert_eq!(ctx_relaxed.policy.pdl_policy, PdlPolicy::for_waves(1));
        assert_eq!(ctx_relaxed.policy.prefill_head_dim, Some(128));
        assert!(ctx_relaxed.policy.supports_in_dispatch_host_poll);
        let [k_rel] = kernels_relaxed.as_slice() else {
            panic!("expected 1 lowered SM120 kernel");
        };
        assert!(!k_rel.disable_fmad);
        assert!(k_rel.source.text.contains(".target sm_120"));
        assert!(k_rel.source.text.contains("griddepcontrol.wait;"));
        assert!(k_rel.source.text.contains("griddepcontrol.launch_dependents;"));
        assert!(k_rel.source.text.contains("ex2.approx"));
        assert!(k_rel.source.text.contains("rsqrt.approx"));

        let sm120_exact_opts = ScheduleProgramOptions::for_device(&sm120)
            .with_precision(exact.clone())
            .with_known_head_dim_w(128);
        let (_art, _low, kernels_exact, ctx_exact) =
            inspect_program(&lift(&exact), &sm120, &sm120_exact_opts)
                .expect("SM120 exact production search + lowering must succeed");
        ctx_exact
            .policy
            .validate_for_device(&sm120)
            .expect("selected SM120 exact policy must validate");
        assert_eq!(ctx_exact.policy.precision, PrecisionContract::Exact);
        assert_eq!(
            ctx_exact.policy.quant_accum_admission,
            QuantAccumulationAdmission::WideF32
        );
        assert_eq!(ctx_exact.policy.pdl_policy, PdlPolicy::for_waves(1));
        let [k_ex] = kernels_exact.as_slice() else {
            panic!("expected 1 lowered SM120 exact kernel");
        };
        assert!(k_ex.disable_fmad);
        assert!(k_ex.source.text.contains("griddepcontrol.wait;"));
        assert!(k_ex.source.text.contains("griddepcontrol.launch_dependents;"));
        assert!(!k_ex.source.text.contains("ex2.approx"));
        assert!(!k_ex.source.text.contains("rsqrt.approx"));
        assert_ne!(k_rel.source_digest, k_ex.source_digest);

        // 2. CUDA SM86 (no PDL / no TMA): PDL must NOT be selected or emitted.
        let sm86 = test_cuda_device_spec(86);
        let sm86_opts = ScheduleProgramOptions::for_device(&sm86).with_precision(relaxed.clone());
        let (_art, _low, kernels_sm86, ctx_sm86) =
            inspect_program(&lift(&relaxed), &sm86, &sm86_opts)
                .expect("SM86 production search + lowering must succeed");
        ctx_sm86
            .policy
            .validate_for_device(&sm86)
            .expect("selected SM86 policy must validate");
        assert_eq!(ctx_sm86.policy.pdl_policy, PdlPolicy::disabled());
        assert!(!ctx_sm86.policy.use_tma_warp_spec);
        let [k_86] = kernels_sm86.as_slice() else {
            panic!("expected 1 SM86 kernel");
        };
        assert!(k_86.source.text.contains(".target sm_86"));
        assert!(!k_86.source.text.contains("griddepcontrol"));

        // 3. Metal (Apple9 MSL 3.2): Exact vs Relaxed physical witness (`require_safe_math`).
        let metal = test_metal_device_spec(9, true, vec![]);
        let (_art, _low, msl_rel, msl_ctx_rel) = inspect_program(
            &lift(&relaxed),
            &metal,
            &ScheduleProgramOptions::for_device(&metal).with_precision(relaxed.clone()),
        )
        .expect("Metal relaxed production lowering must succeed");
        let (_art, _low, msl_ex, msl_ctx_ex) = inspect_program(
            &lift(&exact),
            &metal,
            &ScheduleProgramOptions::for_device(&metal).with_precision(exact.clone()),
        )
        .expect("Metal exact production lowering must succeed");
        msl_ctx_rel
            .policy
            .validate_for_device(&metal)
            .expect("selected Metal relaxed policy must validate");
        msl_ctx_ex
            .policy
            .validate_for_device(&metal)
            .expect("selected Metal exact policy must validate");
        assert!(!msl_rel[0].require_safe_math);
        assert!(msl_ex[0].require_safe_math);
        assert!(msl_ex[0].source.text.contains("kernel void"));

        // 4. Vulkan (SPIR-V 1.6, host poll disabled): SPIR-V magic + exact/relaxed witness.
        let mut vk_limits = test_gpu_limits(65536, 65535);
        vk_limits.supports_in_dispatch_host_poll = false;
        let vulkan = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xD4; 16]),
            test_vulkan_rdna3_device_spec(vec![], SubgroupContract::GuaranteedFixed(32))
                .capabilities()
                .clone(),
            vk_limits,
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            test_hierarchy(),
        )
        .unwrap();
        let (_art, _low, vk_rel, vk_ctx_rel) = inspect_program(
            &lift(&relaxed),
            &vulkan,
            &ScheduleProgramOptions::for_device(&vulkan).with_precision(relaxed.clone()),
        )
        .expect("Vulkan relaxed production lowering must succeed");
        let (_art, _low, vk_ex, vk_ctx_ex) = inspect_program(
            &lift(&exact),
            &vulkan,
            &ScheduleProgramOptions::for_device(&vulkan).with_precision(exact.clone()),
        )
        .expect("Vulkan exact production lowering must succeed");
        assert!(!vk_ctx_rel.policy.supports_in_dispatch_host_poll);
        assert!(!vk_ctx_ex.policy.supports_in_dispatch_host_poll);
        vk_ctx_ex
            .policy
            .validate_for_device(&vulkan)
            .expect("selected Vulkan exact policy must validate");
        let spv_words = vk_ex[0]
            .spirv_words
            .as_ref()
            .expect("Vulkan must emit SPIR-V words");
        assert_eq!(spv_words[0], 0x0723_0203);
        assert_ne!(vk_rel[0].source_digest, vk_ex[0].source_digest);

        // 5. CPU (Aarch64): no persistent SM / PDL / TMA, exact vs relaxed selection witness.
        let cpu = test_baseline_cpu_device_spec(CpuArchKind::Aarch64, 4, "p5-cpu");
        let (_art, _low, cpu_rel, cpu_ctx_rel) = inspect_program(
            &lift(&relaxed),
            &cpu,
            &ScheduleProgramOptions::for_device(&cpu).with_precision(relaxed.clone()),
        )
        .expect("CPU relaxed production lowering must succeed");
        let (_art, _low, cpu_ex, cpu_ctx_ex) = inspect_program(
            &lift(&exact),
            &cpu,
            &ScheduleProgramOptions::for_device(&cpu).with_precision(exact.clone()),
        )
        .expect("CPU exact production lowering must succeed");
        assert!(cpu_ctx_rel.policy.persistent_sm_count.is_none());
        assert!(cpu_ctx_ex.policy.persistent_sm_count.is_none());
        assert_eq!(
            cpu_ctx_rel.policy.precision,
            PrecisionContract::default_fidelity_margin()
        );
        assert_eq!(cpu_ctx_ex.policy.precision, PrecisionContract::Exact);
        cpu_ctx_ex
            .policy
            .validate_for_device(&cpu)
            .expect("selected CPU exact policy must validate");
        assert_ne!(cpu_rel[0].source_digest, cpu_ex[0].source_digest);
    }

    #[test]
    fn p5_production_compile_path_enforces_forbidden_exact_mode_and_wrong_target_controls() {
        use seismic_codegen::lower::QuantAccumulationAdmission;
        use seismic_codegen::PdlPolicy;
        use seismic_loop_ir::PrecisionContract;
        use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
        use seismic_schedule::planning::partition::visit_plan_graph_recipes;
        use seismic_schedule::planning::region_compose::{
            compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
        };

        let build_region_and_winner =
            |source: &str, entry_name: &str, precision: &PrecisionContract, spec: &DeviceSpec| {
                let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
                let mono = monomorphize_entry(
                    &checked,
                    entry_name,
                    StagedBindings::default(),
                    precision.clone(),
                )
                .unwrap();
                let lifted = lift_monomorphized_entry(&mono).unwrap();
                let composed = compose_region_for_device_spec(
                    &[RegionEntryInput {
                        entry_name: entry_name.to_string(),
                        bindings_signature: "f32".to_string(),
                        program: lifted.program,
                        port_bindings: Vec::new(),
                        parallel_domain: Default::default(),
                        resource_estimate: Default::default(),
                    }],
                    RegionDispatchRegime::General,
                    spec,
                )
                .unwrap();
                let opts = ScheduleProgramOptions::for_device(spec).with_precision(precision.clone());
                let plan_graph = build_plan_graph_from_composed_for_device_spec(
                    &composed, spec, Some(4), None, None, None,
                )
                .unwrap();
                let mut cache = LoweringPlanCache::default();
                let mut winner = None;
                visit_plan_graph_recipes(
                    &plan_graph,
                    &composed.program,
                    false,
                    spec,
                    false,
                    None,
                    |recipe| {
                        if winner.is_none() {
                            if let Ok((ra, _)) = verify_region_for_search(
                                &composed.program,
                                recipe.materialize(),
                                Some(&composed.stmt_origin_map),
                                Some(&composed.val_equiv),
                                spec,
                                &opts,
                                &mut cache,
                                &recipe,
                            ) {
                                winner = Some(ra.into_execution(0, vec![0]));
                            }
                        }
                        Ok(())
                    },
                )
                .unwrap();
                (composed, winner.expect("must find legal schedule"), opts)
            };

        let relaxed_src = r#"
fn math_kernel(x: &[4] f32, y: &mut [4] f32) {
    par for i in 0..4 {
        y[i] = exp(x[i]) + rsqrt(x[i]);
    }
}
"#;
        let exact_fn_src = r#"
exact fn exact_math_kernel(x: &[4] f32, y: &mut [4] f32) {
    par for i in 0..4 {
        y[i] = exp(x[i]) + rsqrt(x[i]);
    }
}
"#;

        let sm120 = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([120u8; 16]),
            test_cuda_device_spec(120).capabilities().clone(),
            test_gpu_limits(96 * 1024, 65535),
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec {
                execution_domain_ids: (0..170).collect(),
                ..test_hierarchy()
            },
        )
        .unwrap();

        // 1. Positive control on SM120 Exact: legal device policy succeeds and emits exact PTX.
        let (composed_exact, win_exact, opts_exact) =
            build_region_and_winner(relaxed_src, "math_kernel", &PrecisionContract::Exact, &sm120);
        let legal_exact_pdl = LoweringPolicy::for_device(
            PrecisionContract::Exact,
            &sm120,
            None,
        )
        .expect("SM120 Exact policy must validate")
        .with_pdl_policy(PdlPolicy::for_waves(1));
        legal_exact_pdl
            .validate_for_device(&sm120)
            .expect("SM120 Exact PDL policy must validate");
        let (_art, _low, kerns_ok, ctx_ok) = inspect_selected_region_with_policy(
            "math_kernel",
            &composed_exact,
            &win_exact,
            &sm120,
            &opts_exact,
            &legal_exact_pdl,
        )
        .expect("legal SM120 Exact policy must succeed in production compile path");
        assert_eq!(ctx_ok.policy, legal_exact_pdl);
        assert!(kerns_ok[0].disable_fmad);
        assert!(!kerns_ok[0].source.text.contains("ex2.approx"));

        // 2. Forbidden exact-mode negative controls MUST fail closed in production compile path!
        let illegal_exact_policies = [
            // Forcing relaxed fast-math under PrecisionContract::Exact
            LoweringPolicy::default().with_in_dispatch_host_poll(true),
            // Lossy int8 activation quantization under Exact
            LoweringPolicy::default()
                .with_precision(PrecisionContract::Exact)
                .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8)
                .with_in_dispatch_host_poll(true),
            // Lossy FP16x2 sub-group accumulation under Exact
            LoweringPolicy::default()
                .with_precision(PrecisionContract::Exact)
                .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 {
                    max_abs_x: 4.0,
                })
                .with_in_dispatch_host_poll(true),
            // TMA warp-spec without a TilePipelineSpec
            LoweringPolicy::default()
                .with_precision(PrecisionContract::Exact)
                .with_tma_warp_spec(true)
                .with_in_dispatch_host_poll(true),
        ];
        for illegal in &illegal_exact_policies {
            let err = inspect_selected_region_with_policy(
                "math_kernel",
                &composed_exact,
                &win_exact,
                &sm120,
                &opts_exact,
                illegal,
            )
            .err()
            .unwrap_or_else(|| {
                panic!("illegal policy under Exact must fail closed in production compile path: {illegal:?}")
            });
            assert!(
                matches!(err, CompilationError::Codegen(_)),
                "expected CompilationError::Codegen for {illegal:?}, got {err:?}"
            );
        }

        // 3. `exact fn` kernel rejects fast-math policy even when caller passed FidelityMargin options!
        let (composed_exact_fn, win_exact_fn, opts_exact_fn) = build_region_and_winner(
            exact_fn_src,
            "exact_math_kernel",
            &PrecisionContract::default_fidelity_margin(),
            &sm120,
        );
        let forced_fast_math = LoweringPolicy::default().with_in_dispatch_host_poll(true);
        assert!(
            inspect_selected_region_with_policy(
                "exact_math_kernel",
                &composed_exact_fn,
                &win_exact_fn,
                &sm120,
                &opts_exact_fn,
                &forced_fast_math,
            )
            .is_err(),
            "exact fn must reject fast-math policy fail-closed"
        );

        // 4. Wrong-SM (SM86) negative controls: forcing PDL or TMA fails closed!
        let sm86 = test_cuda_device_spec(86);
        let (composed_86, win_86, opts_86) = build_region_and_winner(
            relaxed_src,
            "math_kernel",
            &PrecisionContract::default_fidelity_margin(),
            &sm86,
        );
        for wrong_sm_policy in [
            LoweringPolicy::default()
                .with_pdl_policy(PdlPolicy::for_waves(1))
                .with_in_dispatch_host_poll(true),
            LoweringPolicy::default()
                .with_tma_warp_spec(true)
                .with_in_dispatch_host_poll(true),
        ] {
            assert!(
                inspect_selected_region_with_policy(
                    "math_kernel",
                    &composed_86,
                    &win_86,
                    &sm86,
                    &opts_86,
                    &wrong_sm_policy,
                )
                .is_err(),
                "SM86 must reject sm_90+ policy fail-closed: {wrong_sm_policy:?}"
            );
        }

        // 5. Wrong-target negative controls: Vulkan host poll=true and CPU persistent_sm_count fail closed!
        let mut vk_limits = test_gpu_limits(65536, 65535);
        vk_limits.supports_in_dispatch_host_poll = false;
        let vulkan = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xD5; 16]),
            test_vulkan_rdna3_device_spec(vec![], SubgroupContract::GuaranteedFixed(32))
                .capabilities()
                .clone(),
            vk_limits,
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            test_hierarchy(),
        )
        .unwrap();
        let (composed_vk, win_vk, opts_vk) = build_region_and_winner(
            relaxed_src,
            "math_kernel",
            &PrecisionContract::default_fidelity_margin(),
            &vulkan,
        );
        assert!(
            inspect_selected_region_with_policy(
                "math_kernel",
                &composed_vk,
                &win_vk,
                &vulkan,
                &opts_vk,
                &LoweringPolicy::default().with_in_dispatch_host_poll(true),
            )
            .is_err(),
            "Vulkan without host-poll support must reject host-poll policy fail-closed"
        );

        let cpu = test_baseline_cpu_device_spec(CpuArchKind::Aarch64, 4, "p5-cpu-neg");
        let (composed_cpu, win_cpu, opts_cpu) = build_region_and_winner(
            relaxed_src,
            "math_kernel",
            &PrecisionContract::default_fidelity_margin(),
            &cpu,
        );
        assert!(
            inspect_selected_region_with_policy(
                "math_kernel",
                &composed_cpu,
                &win_cpu,
                &cpu,
                &opts_cpu,
                &LoweringPolicy::default()
                    .with_persistent_sm_count(Some(16))
                    .unwrap()
                    .with_in_dispatch_host_poll(true),
            )
            .is_err(),
            "CPU target must reject persistent_sm_count fail-closed"
        );
    }

    #[test]
    fn bounded_map_enforces_fifo_capacity_and_preserves_first_winner() {
        let mut cache: BoundedMap<u32, Arc<u32>> = BoundedMap::new(3);
        let a = Arc::clone(cache.get_or_insert_with(1, || Arc::new(10)));
        let _b = cache.get_or_insert_with(2, || Arc::new(20));
        let _c = cache.get_or_insert_with(3, || Arc::new(30));
        assert_eq!(cache.len(), 3);

        // Re-inserting an existing key must preserve the first winner and not evict.
        let a_again = Arc::clone(cache.get_or_insert_with(1, || Arc::new(999)));
        assert!(Arc::ptr_eq(&a, &a_again));
        assert_eq!(cache.len(), 3);

        // Inserting a 4th distinct key evicts the oldest key (1), keeping 2, 3, 4.
        let _d = cache.get_or_insert_with(4, || Arc::new(40));
        assert_eq!(cache.len(), 3);
        assert!(cache.get(&1).is_none());
        assert_eq!(cache.get(&2).map(|v| **v), Some(20));
        assert_eq!(cache.get(&3).map(|v| **v), Some(30));
        assert_eq!(cache.get(&4).map(|v| **v), Some(40));

        // Inserting a 5th distinct key evicts 2.
        let _e = cache.get_or_insert_with(5, || Arc::new(50));
        assert_eq!(cache.len(), 3);
        assert!(cache.get(&2).is_none());
        assert_eq!(cache.get(&5).map(|v| **v), Some(50));
    }

    #[test]
    fn split_projection_prove_range_and_counts_partition_subdomain_without_cloning_specs() {
        use seismic_schedule::planner::{
            CandidateEligibility, ComputeDemand, EventDemand, PhysicalCandidateSpec,
        };
        use seismic_schedule::planning::providers::{
            ExecutableAlternative, ExecutionPhaseSpec, LaunchPayloadSpec,
        };
        use seismic_schedule::planning::ValEquiv;
        use seismic_schedule::scratch::LaunchLocalSmemLayout;
        use seismic_schedule::{
            OnlineSoftmaxExpBase, OnlineSoftmaxSplitImpl, OnlineSoftmaxSplitRole,
            OnlineSoftmaxSplitSpec, RootExecutionMode, ScheduledCoordinateMap,
        };

        let device = test_cuda_device_spec(120);
        let max_z = device.limits().max_grid_dim[2];
        let partial_spec = PhysicalCandidateSpec {
            id: "test_split_kv_partial".to_owned(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [4, 1, 2],
            smem_bytes: 0,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(1.0),
            link_us: 0.0,
            global_bytes: 128,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(1),
            launch_count: 1,
        };
        let merge_spec = PhysicalCandidateSpec {
            id: "test_split_kv_merge".to_owned(),
            estimated_grid: [4, 1, 1],
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            ..partial_spec.clone()
        };

        let alt = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: false,
                elems_per_thread: 1,
                block_threads: 128,
                grid_strided: false,
            }),
            diagnostic_label: "test_split_kv",
            phases: vec![ExecutionPhaseSpec::single_launch(0, "test_split_kv")],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: CandidateEligibility::generic(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: partial_spec.clone(),
        };
        let lp = LaunchPayloadSpec {
            launch_index: 0,
            physical_spec: partial_spec.clone(),
            phases: vec![ExecutionPhaseSpec::single_launch(0, "test_split_kv")],
        };
        let mut payload = ResolvedLaunchPayload::from_owned(
            alt,
            lp,
            LaunchLocalSmemLayout::default(),
            Vec::new(),
            DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(2)]),
        );
        payload.online_softmax_split = Some(OnlineSoftmaxSplitSpec {
            role: OnlineSoftmaxSplitRole::Partial,
            exp_base: OnlineSoftmaxExpBase::Exp2,
            split_count: SymExpr::Const(2),
            outer0_extent: SymExpr::Const(1),
            outer1_extent: SymExpr::Const(4),
            split_token_axis: seismic_loop_ir::AxisId(0),
            m_tensor: TensorId(0),
            l_tensor: TensorId(1),
            acc_tensor: TensorId(2),
            g_extent: SymExpr::Const(4),
            w_extent: SymExpr::Const(64),
            neg_inf_nan_finalizer_stmts: Vec::new(),
            split0_only_stmts: Vec::new(),
            implementation: OnlineSoftmaxSplitImpl::Cooperative,
        });
        let coord_map = ScheduledCoordinateMap {
            root_mode: RootExecutionMode::ParallelGrid,
            subgroup_size: 32,
            bindings: Vec::new(),
            grid_stride_domains: Vec::new(),
        };
        payload.coordinate_map_override = Some(coord_map.clone());

        let graph = ScheduledGraph { nodes: Vec::new() };
        let source: Arc<VerifiedLaunch> = Arc::new((payload.clone(), graph));
        let mut proj = SplitProjection {
            source,
            partial: payload,
            merge_grid: [4, 1, 1],
            merge_barriers: EventDemand::Exact(0),
            device_local: false,
            kind: SplitProjectionKind::OnlineSoftmaxSplit {
                partial_coord_map: Some(coord_map),
                partial_grid_xy: [SymExpr::Const(4), SymExpr::Const(1)],
            },
        };
        let facts = ValEquiv::default();
        let base_input = SplitGeometryInput::from_spec(&partial_spec);

        // 1. O(1) interval proof spanning below-min (0), legal [1..=max_z], and above-max (max_z + 2).
        let range_proof =
            proj.prove_range(0, max_z.saturating_add(2), base_input, None, &device, &facts);
        match &range_proof {
            SplitRangeProof::Interval {
                proved,
                grid_xy,
                dynamic_barriers_per_cta,
                unproved,
            } => {
                assert_eq!(*proved, Some((1, max_z)));
                assert_eq!(*grid_xy, Some([4, 1]));
                assert_eq!(*dynamic_barriers_per_cta, Some(EventDemand::Exact(1)));
                assert_eq!(unproved.len(), 2);
                assert_eq!((unproved[0].0, unproved[0].1), (0, 0));
                assert_eq!((unproved[1].0, unproved[1].1), (max_z + 1, max_z + 2));
            }
            SplitRangeProof::Counts(_) => {
                panic!("fixed coordinate map OnlineSoftmaxSplit should produce O(1) Interval proof");
            }
        }
        assert!(!range_proof.is_proved(0));
        assert!(range_proof.is_proved(1));
        assert!(range_proof.is_proved(64));
        assert!(range_proof.is_proved(max_z));
        assert!(!range_proof.is_proved(max_z + 1));

        // 2. Explicit count-set proof partitions legal vs illegal counts instead of failing whole domain.
        let counts = [0u32, 2, 16, max_z, max_z + 1];
        let domain_proof = proj.prove_counts(
            &counts,
            |s| {
                (
                    SplitGeometryInput {
                        estimated_grid: [4, 1, u64::from(s)],
                        ..base_input
                    },
                    None,
                )
            },
            &device,
            &facts,
        );
        assert_eq!(
            domain_proof.proved_ok.iter().map(|&(s, _)| s).collect::<Vec<_>>(),
            vec![2, 16, max_z]
        );
        assert_eq!(
            domain_proof.unproved_or_failed.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
            vec![0, max_z + 1]
        );
        // Parity check with legacy SplitProjection::project on proved counts.
        for &(s, geom) in &domain_proof.proved_ok {
            let mut s_spec = partial_spec.clone();
            s_spec.estimated_grid = [4, 1, u64::from(s)];
            let projected = proj
                .project(s, (&s_spec, &merge_spec), None, &device, &facts)
                .expect("proved count must succeed in SplitProjection::project");
            assert_eq!(projected[0].estimated_grid, geom.estimated_grid);
            assert_eq!(projected[0].dynamic_barriers_per_cta, geom.dynamic_barriers_per_cta);
            assert_eq!(range_proof.geometry_for(s), Some(geom));
        }
    }
}


fn ordered_slab_words(
    declarations: impl Iterator<Item = TensorId>,
    offsets: &HashMap<TensorId, usize>,
    rows: &HashMap<TensorId, ValId>,
) -> Vec<super::dispatch::DispatchSlabWord> {
    declarations.filter_map(|tid| Some(super::dispatch::DispatchSlabWord {
        tensor_id: tid,
        word_offset: *offsets.get(&tid)?,
        rows_param_val: rows.get(&tid).copied(),
    })).collect()
}

#[test]
fn slab_dispatch_identity_follows_declarations_and_preserves_each_binding() {
    let ids = [TensorId(9), TensorId(2), TensorId(8)];
    let canonical = [(ids[0], 3usize), (ids[1], 3), (ids[2], 5)];
    let rows = HashMap::from([(ids[0], ValId(1)), (ids[1], ValId(1)), (ids[2], ValId(4))]);
    let digest = |bindings: &[_]| crate::compile_cache::compute_graph_compat_digest(
        &[], &[], &[], &[], &[], &[], &[], bindings, &[], 0, 6, None, &[], None, &[],
    ).unwrap();
    let actual = ordered_slab_words(ids.into_iter(), &canonical.into(), &rows);
    assert_eq!(actual.iter().map(|b| b.tensor_id).collect::<Vec<_>>(), ids);
    let expected = digest(&actual);
    let offsets = canonical.into_iter().rev().collect();
    let mut rebuilt = ordered_slab_words(ids.into_iter(), &offsets, &rows);
    assert_eq!(digest(&rebuilt), expected);
    rebuilt[1].word_offset = 4;
    assert_ne!(digest(&rebuilt), expected);
    rebuilt[1].word_offset = 3;
    rebuilt[1].rows_param_val = Some(ValId(4));
    assert_ne!(digest(&rebuilt), expected);
    assert_ne!(digest(&actual[..2]), expected);
}
