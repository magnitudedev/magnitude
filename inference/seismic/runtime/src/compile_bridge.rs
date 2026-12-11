//! Single-owner 4-layer compiler bridge connecting `seismic-runtime`
//! (`seismic-topology` / `ProgramFormer`) to the 4-layer Seismic compiler:
//!
//! `seismic-loop-ir` -> `seismic-operand` -> `seismic-schedule` -> `seismic-codegen`.
//!
//! Structural invariants (EP1–EP4):
//! - **Zero SKU-name tables**: [`target_from_topology`] derives every limit and
//!   capability directly from `seismic_topology::Executor` and its
//!   `seismic_lang::device::DeviceProperties` (falling back to the backend's
//!   conservative [`BackendFloor`](seismic_lang::device::BackendFloor) only when
//!   no device properties were reported).
//! - **Zero op-name tables**: [`compile_logical_entry`] lifts, schedules, and
//!   lowers any checked [`LogicalEntry`] purely from its IR structure.
//! - **Zero silent fallbacks**: every admission mismatch, scheduling error,
//!   unsupported target, or lowering failure returns a structured, fail-closed
//!   [`CompileBridgeError`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, LazyLock, RwLock};

use seismic_codegen::cpu::{CompiledCpuKernel, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, scratch_slice_bytes, AbiLayout, LaunchScratchLayout,
    LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvCapFlags, SpirvEmitter, SpirvTarget};
use seismic_codegen::DirectLaunchAbi;
use seismic_lang::checked::{LaunchGrid, NativeNatExpr};
use seismic_lang::device::{BackendFloor, DeviceProperties, DeviceValues};
use seismic_lang::entry::{LogicalEntry, ParameterKind, PortBinding, ResultKind, TensorAccess};
use seismic_lang::expr::{AnyExpr, BinaryOp, ExprArena, NaryOp, NatExpr, NodeView, SymbolId, UnaryOp};
use seismic_lang::precision::{
    CandidateCost, CandidateMenu, CandidateSummary, CandidateToken, DeclaredProvenance,
    EmpiricalErrorObservation, MeasuredErrorSummary, ObservableTarget, PrecisionContract,
};
use seismic_lang::registry::BackendName;
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{
    AdmitContract, Block, LoopProgram, RegionParam, RegionValue, Stmt, SymExpr, TensorDecl,
    TensorId, ValId,
};
use seismic_native_target::{ProgramEntry, ProgramSource, ProgramStatistic, Toolchain};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{
    plan_program_scratch_workspace_with_smem_cap, schedule_program_with_options, CompiledArtifact,
    DispatchGrid, PageProtocolNode, ProgramScratchWorkspaceError, ProtocolNode, ScheduleError,
    ScheduleProgramOptions, ScheduledKernel, ScheduledNodeKind, StepGraph, StepNode, StepNodeId,
    TargetContext, TargetPhysics, ValueResidency, SM120_NVFP4_MMA,
};
use seismic_topology::Executor;
use sha2::{Digest, Sha256};

use crate::api::device::DeviceInner;
use crate::artifacts::ArtifactKey;
use crate::backends::OpenedKind;
pub use crate::compile_cache::{
    hash_lowering_policy, hash_precision_contract, hash_schedule_flags, CachedAdmitContract,
    CachedStepNode, CompiledEntryCacheRecord, FourLayerCacheKey, FourLayerCacheStats,
    FourLayerCompileCache, ShapeProofBits, VolatileCompileEvidence, FOUR_LAYER_CACHE_NAMESPACE,
    FOUR_LAYER_COMPILER_ABI_VERSION, FOUR_LAYER_COMPILER_BUILD_ID, FOUR_LAYER_CPU_BIN_NAMESPACE,
};
use crate::formation::ProgramFormer;
use crate::native::{Launches, NativeArtifactIdentity};

/// Fail-closed error returned by [`compile_logical_entry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileBridgeError {
    /// Automatic scheduling in `seismic-schedule` rejected the lifted program.
    Schedule(ScheduleError),
    /// The scheduled [`StepGraph`](seismic_schedule::StepGraph) contained no
    /// executable [`StepNode::Kernel`] launches.
    EmptyStepGraph { entry_name: String },
    /// The target backend configuration has no supported floor-ISA emitter.
    UnsupportedTarget { detail: String },
    /// Floor-ISA lowering in `seismic-codegen` failed.
    Codegen {
        entry_name: String,
        kernel_index: usize,
        detail: String,
    },
    /// Backend program formation through [`ProgramFormer`] failed (driver
    /// compiler / pipeline creation error).
    Formation {
        entry_name: String,
        detail: String,
    },
    /// A [`DispatchGrid::Indirect`] referenced a command tensor that cannot be
    /// bound to an entry parameter or dedicated indirect scratch buffer.
    UnsupportedIndirectGrid {
        entry_name: String,
        command_tensor: TensorId,
        producer_step: StepNodeId,
        detail: String,
    },
    /// The execution route cannot honor a required protocol node in the
    /// scheduled [`StepGraph`] (fail closed rather than silently dropping it).
    UnsupportedProtocolNode {
        entry_name: String,
        step_node: StepNodeId,
        kind: &'static str,
    },
    /// Schema/program ABI parameter mismatch or unresolved symbolic host expression
    /// (fail closed rather than silently breaking or defaulting to `1`).
    AbiMismatch {
        entry_name: String,
        detail: String,
    },
    /// Requested [`CandidateToken`] was not found in the supplied [`CompiledCandidateSet`].
    UnknownCandidateToken {
        entry_name: String,
        token_id: u64,
    },
    /// Caller supplied a different `(entry, statics, batch_m, device/target)`
    /// than the domain bound to the [`CompiledCandidateSet`].
    CandidateDomainMismatch {
        entry_name: String,
        detail: String,
    },
    /// Selected candidate does not satisfy the [`PrecisionContract`] (e.g. its
    /// error is still [`MeasuredErrorSummary::Unmeasured`] or exceeds the contract).
    CandidateContractUnsatisfied {
        entry_name: String,
        token_id: u64,
        label: String,
    },
}

impl fmt::Display for CompileBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schedule(err) => write!(f, "schedule failed: {err}"),
            Self::EmptyStepGraph { entry_name } => write!(
                f,
                "scheduled StepGraph for `{entry_name}` contains zero kernel launches"
            ),
            Self::UnsupportedTarget { detail } => write!(f, "unsupported target: {detail}"),
            Self::Codegen {
                entry_name,
                kernel_index,
                detail,
            } => write!(
                f,
                "codegen failed for `{entry_name}` kernel[{kernel_index}]: {detail}"
            ),
            Self::Formation { entry_name, detail } => write!(
                f,
                "program formation failed for `{entry_name}`: {detail}"
            ),
            Self::UnsupportedIndirectGrid {
                entry_name,
                command_tensor,
                producer_step,
                detail,
            } => write!(
                f,
                "unsupported indirect dispatch grid for `{entry_name}` (command_tensor={command_tensor:?}, producer_step={producer_step:?}): {detail}"
            ),
            Self::UnsupportedProtocolNode {
                entry_name,
                step_node,
                kind,
            } => write!(
                f,
                "execution route for `{entry_name}` cannot honor protocol step {step_node:?} ({kind})"
            ),
            Self::AbiMismatch { entry_name, detail } => write!(
                f,
                "ABI mismatch for `{entry_name}`: {detail}"
            ),
            Self::UnknownCandidateToken {
                entry_name,
                token_id,
            } => write!(
                f,
                "unknown candidate token {token_id} for `{entry_name}`"
            ),
            Self::CandidateDomainMismatch { entry_name, detail } => write!(
                f,
                "candidate set domain mismatch for `{entry_name}`: {detail}"
            ),
            Self::CandidateContractUnsatisfied {
                entry_name,
                token_id,
                label,
            } => write!(
                f,
                "candidate `{label}` (token {token_id}) for `{entry_name}` does not satisfy the precision contract"
            ),
        }
    }
}

impl std::error::Error for CompileBridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Schedule(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ScheduleError> for CompileBridgeError {
    fn from(err: ScheduleError) -> Self {
        Self::Schedule(err)
    }
}

/// Typed launch dispatch descriptor resolved from a scheduled [`DispatchGrid`],
/// preserving indirect dispatch descriptors instead of collapsing
/// [`DispatchGrid::Indirect`] to a static `[1, 1, 1]` grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeLaunchDispatch {
    /// Host-evaluated static or symbolic 3D workgroup counts.
    Direct([NativeNatExpr; 3]),
    /// Device-produced indirect 3D workgroup counts read from `grid`
    /// (`command_tensor` written by `producer_step`) at `byte_offset`.
    Indirect {
        command_tensor: TensorId,
        producer_step: StepNodeId,
        grid: LaunchGrid,
        byte_offset: u64,
        /// Non-zero upper bound on workgroups (never `[1, 1, 1]`) for device
        /// limit checks and CUDA grid-stride resident block capping.
        bound_groups: [NativeNatExpr; 3],
    },
}

impl NativeLaunchDispatch {
    /// Whether this launch dispatches indirectly from a device-written command
    /// buffer rather than host-evaluated static/symbolic workgroup counts.
    pub fn is_indirect(&self) -> bool {
        matches!(self, Self::Indirect { .. })
    }

    /// Convert into `(groups, grid)` for [`seismic_lang::checked::NativeLaunch`].
    pub fn to_native_launch_grid(&self) -> ([NativeNatExpr; 3], Option<LaunchGrid>) {
        match self {
            Self::Direct(groups) => (groups.clone(), None),
            Self::Indirect {
                grid, bound_groups, ..
            } => (bound_groups.clone(), Some(grid.clone())),
        }
    }
}

/// Kind of non-kernel host or page protocol node preserved from a scheduled
/// [`StepGraph`].
#[derive(Clone, Debug, PartialEq)]
pub enum CompiledProtocolKind {
    HostWait(ProtocolNode),
    HostPublish(ProtocolNode),
    RequestPages(PageProtocolNode),
    AwaitPages(PageProtocolNode),
}

impl CompiledProtocolKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::HostWait(_) => "HostWait",
            Self::HostPublish(_) => "HostPublish",
            Self::RequestPages(_) => "RequestPages",
            Self::AwaitPages(_) => "AwaitPages",
        }
    }
}

/// One non-kernel protocol step preserved from a scheduled [`StepGraph`] with
/// its exact [`StepNodeId`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledProtocolStep {
    pub step_node: StepNodeId,
    pub kind: CompiledProtocolKind,
}

/// Extract every non-kernel protocol node (`HostWait`, `HostPublish`,
/// `RequestPages`, `AwaitPages`) from `step_graph` in exact `StepGraph` order.
pub fn extract_protocol_steps(step_graph: &StepGraph) -> Vec<CompiledProtocolStep> {
    step_graph
        .nodes()
        .iter()
        .enumerate()
        .filter_map(|(idx, node)| {
            let kind = match node {
                StepNode::Kernel(_) => return None,
                StepNode::HostWait(proto) => CompiledProtocolKind::HostWait(proto.clone()),
                StepNode::HostPublish(proto) => CompiledProtocolKind::HostPublish(proto.clone()),
                StepNode::RequestPages(page) => CompiledProtocolKind::RequestPages(page.clone()),
                StepNode::AwaitPages(page) => CompiledProtocolKind::AwaitPages(page.clone()),
            };
            Some(CompiledProtocolStep {
                step_node: StepNodeId(idx),
                kind,
            })
        })
        .collect()
}

/// Resolve a scheduled [`DispatchGrid`] into a typed [`NativeLaunchDispatch`],
/// preserving [`DispatchGrid::Indirect`] metadata and failing closed if the
/// indirect command tensor cannot be mapped to a parameter or dedicated scratch
/// buffer.
pub fn resolve_dispatch_grid(
    entry_name: &str,
    grid: &DispatchGrid,
    extent_nat_exprs: &HashMap<(TensorId, usize), NativeNatExpr>,
    param_nat_exprs: &HashMap<ValId, NativeNatExpr>,
    tensor_param_names: &HashMap<TensorId, String>,
    scratch_tensor_names: &HashMap<TensorId, String>,
) -> Result<NativeLaunchDispatch, CompileBridgeError> {
    match grid {
        DispatchGrid::Direct(axes) => {
            let x = sym_expr_to_native_nat_with(
                entry_name,
                &axes[0],
                extent_nat_exprs,
                param_nat_exprs,
            )?;
            let y = sym_expr_to_native_nat_with(
                entry_name,
                &axes[1],
                extent_nat_exprs,
                param_nat_exprs,
            )?;
            let z = sym_expr_to_native_nat_with(
                entry_name,
                &axes[2],
                extent_nat_exprs,
                param_nat_exprs,
            )?;
            Ok(NativeLaunchDispatch::Direct([x, y, z]))
        }
        DispatchGrid::Indirect {
            command_tensor,
            producer_step,
            max_grid,
        } => {
            let launch_grid = if let Some(param_name) = tensor_param_names.get(command_tensor) {
                LaunchGrid::Parameter(param_name.clone())
            } else if let Some(scratch_name) = scratch_tensor_names.get(command_tensor) {
                LaunchGrid::Scratch(scratch_name.clone())
            } else {
                return Err(CompileBridgeError::UnsupportedIndirectGrid {
                    entry_name: entry_name.to_string(),
                    command_tensor: *command_tensor,
                    producer_step: *producer_step,
                    detail: "indirect command tensor is neither an entry tensor parameter nor a dedicated scratch buffer".to_string(),
                });
            };
            let bx = sym_expr_to_native_nat_with(
                entry_name,
                &max_grid[0],
                extent_nat_exprs,
                param_nat_exprs,
            )?;
            let by = sym_expr_to_native_nat_with(
                entry_name,
                &max_grid[1],
                extent_nat_exprs,
                param_nat_exprs,
            )?;
            let bz = sym_expr_to_native_nat_with(
                entry_name,
                &max_grid[2],
                extent_nat_exprs,
                param_nat_exprs,
            )?;
            Ok(NativeLaunchDispatch::Indirect {
                command_tensor: *command_tensor,
                producer_step: *producer_step,
                grid: launch_grid,
                byte_offset: 0,
                bound_groups: [bx, by, bz],
            })
        }
    }
}

/// One lowered host-device or split-phase page protocol step anchored to an
/// exact kernel launch boundary inside a [`CompiledArtifact`]'s [`StepGraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct LoweredProtocolStep {
    /// Original [`StepNodeId`] inside [`StepGraph`].
    pub step_node: StepNodeId,
    /// Kernel launch boundary (`0..=launch_count`):
    /// - `0` precedes the first kernel launch (`launch_dispatches[0]`).
    /// - `k` (`0 < k < launch_count`) sits between launch `k - 1` and launch `k`.
    /// - `launch_count` follows the last kernel launch.
    pub before_launch: usize,
    /// Preserved protocol payload (`HostWait`, `HostPublish`, `RequestPages`,
    /// `AwaitPages`).
    pub kind: CompiledProtocolKind,
    /// Exact runtime [`TimelineNode`](crate::native::timeline::TimelineNode)
    /// primitive that executes this step on a [`NativeGraph`](crate::native::graph):
    /// - `HostPublish`  -> `TimelineNode::Publish`
    /// - `HostWait`     -> `TimelineNode::Park`
    /// - `RequestPages` -> `TimelineNode::Signal`
    /// - `AwaitPages`   -> `TimelineNode::Wait`
    pub timeline_node: crate::native::timeline::TimelineNode,
    /// Whether this step is a host-side publication at the start of the
    /// `StepGraph` (`HostPublish` with `before_launch == 0` and no preceding
    /// kernel launch in the entry).
    pub host_originated: bool,
}

/// One contiguous range of kernel launches `launch_range` inside a
/// [`CompiledArtifact`] that executes without an internal host/page protocol
/// barrier between its launches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledProtocolPhase {
    /// Contiguous launch ordinals (`start..end`) in `CompiledLogicalEntry::launch_dispatches`.
    pub launch_range: std::ops::Range<usize>,
}

/// Complete, validated host-device and split-phase page-prefetch execution plan
/// lowered from a [`CompiledArtifact`]'s [`StepGraph`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompiledStepProtocolPlan {
    /// Total number of `StepNode::Kernel` launches in the `StepGraph`.
    pub launch_count: usize,
    /// Lowered protocol steps in deterministic topological order, each anchored
    /// to its exact `before_launch` boundary (`0..=launch_count`).
    pub steps: Vec<LoweredProtocolStep>,
    /// Contiguous launch phases separated by any internal
    /// (`0 < before_launch < launch_count`) protocol boundaries.
    pub phases: Vec<CompiledProtocolPhase>,
    /// Whether any `StepNode::Kernel` carries an `in_dispatch_wait` protocol.
    pub has_in_dispatch_wait: bool,
}

impl CompiledStepProtocolPlan {
    /// Whether the `StepGraph` contains zero non-kernel protocol nodes.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Whether the plan contains at least one `StepNode::HostWait`.
    pub fn has_host_wait(&self) -> bool {
        self.steps
            .iter()
            .any(|step| matches!(step.kind, CompiledProtocolKind::HostWait(_)))
    }

    /// Whether the plan contains at least one `StepNode::HostPublish`.
    pub fn has_host_publish(&self) -> bool {
        self.steps
            .iter()
            .any(|step| matches!(step.kind, CompiledProtocolKind::HostPublish(_)))
    }

    /// Whether the plan contains split-phase page prefetch nodes
    /// (`RequestPages` / `AwaitPages`).
    pub fn has_page_protocol(&self) -> bool {
        self.steps.iter().any(|step| {
            matches!(
                step.kind,
                CompiledProtocolKind::RequestPages(_) | CompiledProtocolKind::AwaitPages(_)
            )
        })
    }

    /// Whether executing this plan requires a host-answered park boundary
    /// (`TimelineNode::Park`) on backends without in-dispatch host polling.
    pub fn requires_host_park(&self) -> bool {
        self.has_host_wait()
    }

    /// Whether protocol barriers split the entry's kernel launches into more
    /// than one contiguous launch phase.
    pub fn has_internal_protocol_boundaries(&self) -> bool {
        self.phases.len() > 1
    }

    /// Protocol steps anchored to launch boundary `before_launch` (`0..=launch_count`).
    pub fn steps_at_boundary(
        &self,
        before_launch: usize,
    ) -> impl Iterator<Item = &LoweredProtocolStep> {
        self.steps
            .iter()
            .filter(move |step| step.before_launch == before_launch)
    }
}

/// Validate a [`CompiledArtifact`]'s [`StepGraph`] and lower its host-device
/// and split-phase page protocol nodes (`HostWait`, `HostPublish`,
/// `RequestPages`, `AwaitPages`) into a typed [`CompiledStepProtocolPlan`].
///
/// Enforces fail-closed soundness invariants:
/// - Rejects any cyclic `StepGraph`.
/// - Rejects any `StepNode::Kernel` carrying `in_dispatch_wait` when the target
///   does not support in-dispatch host polling (`!supports_in_dispatch_host_poll`).
/// - Rejects any orphan `AwaitPages` without a preceding matching `RequestPages`
///   on the same `(slot_tensor, generation)`.
pub fn lower_step_graph_protocol_plan(
    entry_name: &str,
    artifact: &CompiledArtifact,
) -> Result<CompiledStepProtocolPlan, CompileBridgeError> {
    let graph = artifact.step_graph();
    let nodes = graph.nodes();
    let n = nodes.len();

    if !artifact.target().supports_in_dispatch_host_poll {
        for (idx, node) in nodes.iter().enumerate() {
            if let StepNode::Kernel(kernel) = node {
                if kernel.in_dispatch_wait().is_some() {
                    return Err(CompileBridgeError::UnsupportedProtocolNode {
                        entry_name: entry_name.to_string(),
                        step_node: StepNodeId(idx),
                        kind: "InDispatchWait",
                    });
                }
            }
        }
    }

    graph
        .verify_acyclic()
        .map_err(|detail| CompileBridgeError::AbiMismatch {
            entry_name: entry_name.to_string(),
            detail: format!("cyclic StepGraph protocol: {detail}"),
        })?;

    // Deterministic topological sort (Kahn's algorithm breaking ties by StepNodeId)
    // so launch boundaries and protocol ordering strictly respect every StepEdge.
    let mut indegree = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for edge in graph.edges() {
        let u = edge.from.0;
        let v = edge.to.0;
        if u >= n || v >= n {
            return Err(CompileBridgeError::AbiMismatch {
                entry_name: entry_name.to_string(),
                detail: format!("StepGraph edge {edge:?} out of bounds for {n} nodes"),
            });
        }
        adj[u].push(v);
        indegree[v] += 1;
    }

    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut topo = Vec::with_capacity(n);
    while let Some(u) = ready.pop_first() {
        topo.push(u);
        for &v in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                ready.insert(v);
            }
        }
    }
    if topo.len() != n {
        return Err(CompileBridgeError::AbiMismatch {
            entry_name: entry_name.to_string(),
            detail: "StepGraph contains a cycle".to_string(),
        });
    }

    let mut seen_kernels = 0usize;
    let mut has_in_dispatch_wait = false;
    let mut requested_pages: HashSet<(TensorId, u64)> = HashSet::new();
    let mut steps = Vec::new();
    let mut split_boundaries: BTreeSet<usize> = BTreeSet::new();

    for idx in topo {
        match &nodes[idx] {
            StepNode::Kernel(kernel) => {
                if kernel.in_dispatch_wait().is_some()
                    || (artifact.target().supports_in_dispatch_host_poll
                        && kernel.has_inline_await_slot())
                {
                    has_in_dispatch_wait = true;
                }
                seen_kernels += 1;
            }
            StepNode::HostPublish(proto) => {
                steps.push(LoweredProtocolStep {
                    step_node: StepNodeId(idx),
                    before_launch: seen_kernels,
                    kind: CompiledProtocolKind::HostPublish(proto.clone()),
                    timeline_node: crate::native::timeline::TimelineNode::Publish,
                    host_originated: seen_kernels == 0,
                });
                split_boundaries.insert(seen_kernels);
            }
            StepNode::HostWait(proto) => {
                steps.push(LoweredProtocolStep {
                    step_node: StepNodeId(idx),
                    before_launch: seen_kernels,
                    kind: CompiledProtocolKind::HostWait(proto.clone()),
                    timeline_node: crate::native::timeline::TimelineNode::Park,
                    host_originated: false,
                });
                split_boundaries.insert(seen_kernels);
            }
            StepNode::RequestPages(page) => {
                requested_pages.insert((page.slot_tensor(), page.generation()));
                steps.push(LoweredProtocolStep {
                    step_node: StepNodeId(idx),
                    before_launch: seen_kernels,
                    kind: CompiledProtocolKind::RequestPages(page.clone()),
                    timeline_node: crate::native::timeline::TimelineNode::Signal,
                    host_originated: false,
                });
                split_boundaries.insert(seen_kernels);
            }
            StepNode::AwaitPages(page) => {
                if !requested_pages.contains(&(page.slot_tensor(), page.generation())) {
                    return Err(CompileBridgeError::UnsupportedProtocolNode {
                        entry_name: entry_name.to_string(),
                        step_node: StepNodeId(idx),
                        kind: "AwaitPages",
                    });
                }
                steps.push(LoweredProtocolStep {
                    step_node: StepNodeId(idx),
                    before_launch: seen_kernels,
                    kind: CompiledProtocolKind::AwaitPages(page.clone()),
                    timeline_node: crate::native::timeline::TimelineNode::Wait,
                    host_originated: false,
                });
                split_boundaries.insert(seen_kernels);
            }
        }
    }

    let launch_count = seen_kernels;
    let mut phases = Vec::new();
    if launch_count > 0 {
        let mut phase_start = 0usize;
        for boundary in split_boundaries {
            if boundary > phase_start && boundary < launch_count {
                phases.push(CompiledProtocolPhase {
                    launch_range: phase_start..boundary,
                });
                phase_start = boundary;
            }
        }
        phases.push(CompiledProtocolPhase {
            launch_range: phase_start..launch_count,
        });
    }

    Ok(CompiledStepProtocolPlan {
        launch_count,
        steps,
        phases,
        has_in_dispatch_wait,
    })
}

/// Validate a [`CompiledArtifact`]'s [`StepGraph`] for execution on a native
/// route, verifying that all protocol nodes (`HostWait`, `HostPublish`,
/// `RequestPages`, `AwaitPages`) lower cleanly and failing closed on
/// unsupported in-dispatch waits, cycles, or orphan `AwaitPages`.
pub fn validate_step_graph_for_native_route(
    entry_name: &str,
    artifact: &CompiledArtifact,
) -> Result<(), CompileBridgeError> {
    lower_step_graph_protocol_plan(entry_name, artifact).map(|_| ())
}

/// Lowered C11 + SIMD source for one CPU kernel launch, persisted in
/// [`CompiledEntryCacheRecord`] so warm CPU loads hydrate native `.so`/`.dylib`
/// artifacts from [`ArtifactStore`] without re-running Layers 1–4 or `cc`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CpuKernelCSource {
    pub c_entry_name: String,
    pub c_source: String,
}

/// Mandatory runtime bind-time physical view discharge for a ring-slot /
/// `&await` tensor (`BindRequirement::RingSlotLayout`).
///
/// Enforced fail-closed on the actual bound tensor view in BOTH direct bind
/// (`native/mod.rs`) and graph bind (`native/graph.rs`):
/// - `tensor.is_contiguous()` (when `contiguous` is true)
/// - `tensor.byte_offset() % (align_bytes as usize) == 0`
/// - `tensor.byte_len() as u64 >= min_bytes` (for non-empty / non-zero-extent views)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct RingSlotBindRequirement {
    pub ordinal: usize,
    pub align_bytes: u32,
    pub contiguous: bool,
    pub min_bytes: u64,
}

/// Complete, immutable result of compiling one [`LogicalEntry`] through the
/// 4-layer compiler into a backend-ready [`ProgramSource`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledLogicalEntry {
    /// Immutable, cacheable Lifetime-1 schedule artifact retained across
    /// preparation, binding, issue, and retirement.
    pub artifact: Arc<CompiledArtifact>,
    /// Backend-ready source for the primary kernel launch: PTX for CUDA, MSL
    /// for Metal, deterministic hex-encoded SPIR-V word stream for Vulkan, or
    /// floor-ISA assembly for CPU.
    pub source: ProgramSource,
    /// Additional kernel launch sources when the scheduled [`StepGraph`]
    /// contains more than one [`StepNode::Kernel`] (empty for single-launch entries).
    pub extra_sources: Vec<ProgramSource>,
    /// Raw SPIR-V 1.6 word stream for Vulkan primary kernel launches (`None` on
    /// non-Vulkan backends).
    pub spirv_words: Option<Vec<u32>>,
    /// Sanitized entry symbol name emitted into `source`.
    pub entry_name: String,
    /// Resolved per-kernel dispatch descriptors in `StepGraph` kernel order
    /// (preserving [`DispatchGrid::Indirect`] without collapsing to `[1, 1, 1]`).
    pub launch_dispatches: Vec<NativeLaunchDispatch>,
    /// Preserved non-kernel protocol nodes (`HostWait`, `HostPublish`,
    /// `RequestPages`, `AwaitPages`) in exact `StepGraph` order.
    pub protocol_steps: Vec<CompiledProtocolStep>,
    /// Mapping from `(TensorId, axis)` to the entry's `NativeNatExpr` for
    /// resolving symbolic `DispatchGrid` extents at launch time.
    pub(crate) extent_nat_exprs: HashMap<(TensorId, usize), NativeNatExpr>,
    /// Mapping from scalar `ValId` to the entry's `NativeNatExpr`.
    pub(crate) param_nat_exprs: HashMap<ValId, NativeNatExpr>,
    /// Compiler-allocated scratch buffers in exact ABI order (following all
    /// bound tensor parameters and tensor results), each with its symbolic
    /// byte-size expression for `NativeImplementation::scratch`.
    pub(crate) scratch_buffers: Vec<(String, NativeNatExpr)>,
    /// Executable per-launch scratch layouts derived directly from
    /// [`CompiledArtifact::dag_scratch_plans`], aligned 1:1 with `launch_dispatches`.
    pub launch_scratch_layouts: Vec<LaunchScratchLayout>,
    /// Exact per-launch dynamic shared / threadgroup memory requirement in bytes,
    /// aligned 1:1 with `launch_dispatches`.
    ///
    /// Derived directly from the backend codegen emitter:
    /// - CUDA: `PtxSignature.dynamic_smem_bytes` (`0` for static `.shared` `<= 48 KiB`,
    ///   exact aligned `.extern .shared` arena bytes for `> 48 KiB`).
    /// - Metal / Vulkan / CPU: strictly `0` (Metal `threadgroup` and Vulkan
    ///   `Workgroup` arenas are always statically declared).
    pub launch_dynamic_smem_bytes: Vec<u32>,
    /// Schema-buffer ordinals (matching `abi::buffer_writes`, `native/mod.rs`
    /// `buffers`, and `native/graph.rs` `node.sites`, including
    /// `TensorAccess::Host` ports) of external tensor parameters and results
    /// whose lowered code assumes 16-byte origin alignment
    /// (`tensor_origin_aligned_16b`). Enforced fail-closed against runtime
    /// `byte_offset % 16 == 0` at binding time.
    pub origin_aligned_16b_ordinals: Vec<usize>,
    /// Schema-buffer ordinals of external tensor parameters whose lowered code
    /// requires canonical row-major contiguous strides (`BindRequirement::ContiguousLayout`,
    /// e.g. flattened rank-3 contractions). Enforced fail-closed against runtime
    /// `tensor.is_contiguous()` at binding time.
    pub contiguous_layout_ordinals: Vec<usize>,
    /// External schema-buffer ordinals requiring
    /// `seismic_operand::BindRequirement::DecodedWeightFitsF16`. Enforced
    /// fail-closed against actual runtime weight bytes (cached per allocation
    /// write generation) on direct calls, graph runs, and captured replays.
    pub decoded_weight_fits_f16_ordinals: Vec<usize>,
    /// Mandatory ring-slot physical view requirements (`BindRequirement::RingSlotLayout`)
    /// for every `RingSlotRef` / `PortBinding::Awaited` external tensor parameter.
    /// Enforced fail-closed on the actual bound view in BOTH direct and graph bind.
    pub ring_slot_layout_requirements: Vec<RingSlotBindRequirement>,
    /// Per-launch C11 + SIMD kernel sources on CPU targets (empty on GPU
    /// backends), aligned 1:1 with `launch_dispatches`.
    pub cpu_c_sources: Vec<CpuKernelCSource>,
}

impl CompiledLogicalEntry {
    /// Compiler-allocated scratch buffers `(name, byte_size)` in exact ABI order.
    pub fn scratch_buffers(&self) -> &[(String, NativeNatExpr)] {
        &self.scratch_buffers
    }

    /// Evaluate the exact statically known total global scratch workspace arena
    /// size in bytes across all compiler-allocated scratch buffers
    /// (`scratch_workspace` and any dedicated indirect-grid scratch buffers),
    /// using `statics` for bound static dimensions.
    ///
    /// Returns `None` if ANY scratch buffer size depends on an unbound symbolic
    /// dimension, parameter, element property, or device property (never
    /// silently substituting `batch_m` or another heuristic extent).
    ///
    /// Strictly separate from per-launch dynamic shared/threadgroup memory
    /// ([`Self::max_dynamic_smem_bytes`]).
    pub fn global_workspace_bytes(&self, statics: &BTreeMap<String, u64>) -> Option<u64> {
        let mut total = 0u64;
        for (_, expr) in &self.scratch_buffers {
            let bytes = eval_native_nat_expr_for_workspace(expr, statics)?;
            total = total.checked_add(bytes)?;
        }
        Some(total)
    }

    /// Maximum per-launch dynamic shared / threadgroup memory requirement in bytes.
    pub fn max_dynamic_smem_bytes(&self) -> u64 {
        self.launch_dynamic_smem_bytes
            .iter()
            .copied()
            .map(u64::from)
            .max()
            .unwrap_or(0)
    }

    /// Lower this entry's [`StepGraph`] protocol nodes into a validated
    /// [`CompiledStepProtocolPlan`] ready for `NativeRoute` / `NativeGraph`.
    pub fn protocol_plan(&self) -> Result<CompiledStepProtocolPlan, CompileBridgeError> {
        lower_step_graph_protocol_plan(&self.entry_name, &self.artifact)
    }
}

fn eval_native_nat_expr_for_workspace(
    expr: &NativeNatExpr,
    statics: &BTreeMap<String, u64>,
) -> Option<u64> {
    match expr {
        NativeNatExpr::Constant(v) => Some(*v),
        NativeNatExpr::Dimension(name) | NativeNatExpr::Parameter(name) => {
            statics.get(name).copied()
        }
        NativeNatExpr::Element(_, _) | NativeNatExpr::Device(_) => None,
        NativeNatExpr::Add(a, b) => eval_native_nat_expr_for_workspace(a, statics)?
            .checked_add(eval_native_nat_expr_for_workspace(b, statics)?),
        NativeNatExpr::Sub(a, b) => Some(
            eval_native_nat_expr_for_workspace(a, statics)?
                .saturating_sub(eval_native_nat_expr_for_workspace(b, statics)?),
        ),
        NativeNatExpr::Mul(a, b) => eval_native_nat_expr_for_workspace(a, statics)?
            .checked_mul(eval_native_nat_expr_for_workspace(b, statics)?),
        NativeNatExpr::Div(a, b) => {
            let lhs = eval_native_nat_expr_for_workspace(a, statics)?;
            let rhs = eval_native_nat_expr_for_workspace(b, statics)?;
            (rhs != 0).then(|| lhs / rhs)
        }
        NativeNatExpr::Rem(a, b) => {
            let lhs = eval_native_nat_expr_for_workspace(a, statics)?;
            let rhs = eval_native_nat_expr_for_workspace(b, statics)?;
            (rhs != 0).then(|| lhs % rhs)
        }
        NativeNatExpr::CeilDiv(a, b) => {
            let lhs = eval_native_nat_expr_for_workspace(a, statics)?;
            let rhs = eval_native_nat_expr_for_workspace(b, statics)?;
            if rhs == 0 {
                None
            } else {
                Some(lhs.checked_add(rhs - 1)? / rhs)
            }
        }
        NativeNatExpr::Min(a, b) => Some(
            eval_native_nat_expr_for_workspace(a, statics)?
                .min(eval_native_nat_expr_for_workspace(b, statics)?),
        ),
        NativeNatExpr::Max(a, b) => Some(
            eval_native_nat_expr_for_workspace(a, statics)?
                .max(eval_native_nat_expr_for_workspace(b, statics)?),
        ),
    }
}

/// Formed backend launch metadata for one scheduled kernel launch, ready for
/// [`NativeGraph`](crate::native::graph) binding and dispatch.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledLaunchMetadata {
    /// Exact [`StepNodeId`] of this kernel inside [`CompiledArtifact::step_graph`].
    pub step_node: StepNodeId,
    /// Entry symbol name emitted in the backend source.
    pub symbol: String,
    /// Scheduled grid expression (direct symbolic `[SymExpr; 3]` or indirect).
    pub grid: DispatchGrid,
    /// Typed runtime dispatch descriptor preserving direct vs indirect grids.
    pub dispatch: NativeLaunchDispatch,
    /// Optional in-dispatch host-poll protocol node carried by this kernel.
    pub in_dispatch_wait: Option<ProtocolNode>,
    /// Scheduled block / threadgroup dimensions `(block_x, block_y, block_z)`.
    pub block: [u32; 3],
    /// Scheduled shared / threadgroup memory budget in bytes (used for
    /// telemetry and L1/SMEM carveout derivation, never passed as dynamic
    /// launch shared memory).
    pub budget_smem_bytes: u32,
    /// Exact emitter-owned dynamic shared / threadgroup memory in bytes to
    /// pass at kernel launch (`0` for static `.shared` / Metal `threadgroup` /
    /// Vulkan `Workgroup`; exact aligned `.extern .shared` arena bytes for
    /// CUDA kernels exceeding 48 KiB).
    pub dynamic_smem_bytes: u32,
    /// Content-addressed [`ArtifactKey`] under which [`ProgramFormer`] cached
    /// this launch's compiled backend artifact in `ArtifactStore`.
    pub artifact_key: ArtifactKey,
    /// Backend compiler statistics reported by the device toolchain
    /// (register count, shared memory, etc., when reported by the driver).
    pub statistics: Vec<ProgramStatistic>,
}

/// Live backend program handles formed by [`ProgramFormer`], retained so
/// [`NativePrepared`](crate::native::NativePrepared) and `NativeGraph` bind
/// them directly without recompiling.
#[derive(Clone)]
pub(crate) enum FormedCompiledRoute {
    #[cfg(target_os = "macos")]
    Metal {
        opened: Arc<crate::backends::MetalOpened>,
        launches: Launches<Vec<seismic_metal::DirectPipeline>>,
    },
    Cuda {
        opened: Arc<crate::backends::CudaOpened>,
        launches: Launches<seismic_cuda::direct::DirectModule>,
    },
    #[cfg(not(target_os = "macos"))]
    Vulkan {
        opened: Arc<crate::backends::VulkanOpened>,
        launches: Launches<seismic_vulkan::formation::DirectModule>,
    },
    Cpu {
        opened: Arc<crate::backends::CpuOpened>,
        launches: Vec<Arc<CompiledCpuKernel>>,
    },
}

/// Complete, device-formed result of compiling a [`LogicalEntry`] through the
/// 4-layer compiler and forming its backend artifact through `device`'s
/// [`ProgramFormer`] (with `ArtifactStore` caching and `seismic-threads` stack
/// isolation).
pub struct FormedCompiledLogicalEntry {
    /// The 4-layer compiler output (`CompiledArtifact`, backend sources,
    /// carveout/L2 policies, entry symbol), shared zero-clone from Tier 1 cache.
    pub compiled: Arc<CompiledLogicalEntry>,
    /// Shared immutable Lifetime-1 [`CompiledArtifact`] retained directly on
    /// this formed entry (same `Arc` as `compiled.artifact`).
    pub compiled_artifact: Arc<CompiledArtifact>,
    /// Per-launch ABI/launch metadata, `ArtifactStore` keys, and driver
    /// statistics in `StepGraph` order, ready for `NativeGraph` binding.
    pub launches: Vec<CompiledLaunchMetadata>,
    /// Preserved non-kernel protocol nodes (`HostWait`, `HostPublish`,
    /// `RequestPages`, `AwaitPages`) in exact `StepGraph` order.
    pub protocol_steps: Vec<CompiledProtocolStep>,
    /// Validated, launch-anchored host-device and page-prefetch protocol plan
    /// lowered from `compiled_artifact`'s [`StepGraph`].
    pub protocol_plan: CompiledStepProtocolPlan,
    /// Content-addressed artifact identity (`backend;entry;digest;toolchain`).
    pub artifact_identity: NativeArtifactIdentity,
    /// Live formed backend handles for direct `NativePrepared` / `NativeGraph` binding.
    pub(crate) route: FormedCompiledRoute,
}

impl FormedCompiledLogicalEntry {
    /// The retained immutable Lifetime-1 [`CompiledArtifact`].
    pub fn compiled_artifact(&self) -> &CompiledArtifact {
        &self.compiled_artifact
    }
}

/// Compile a checked [`LogicalEntry`] through the 4-layer compiler and form
/// its backend binary artifact through `device`'s [`ProgramFormer`] (with
/// `ArtifactStore` caching and `seismic-threads` stack isolation).
///
/// Derives `(TargetContext, TargetCapabilities)` directly from `device.info()`
/// via [`target_from_topology`] — zero SKU tables.
pub fn form_compiled_logical_entry(
    device: &Arc<DeviceInner>,
    entry: &LogicalEntry,
    admit: AdmitContract,
    batch_m: u32,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
) -> Result<FormedCompiledLogicalEntry, CompileBridgeError> {
    form_compiled_logical_entry_with_statics(
        device,
        entry,
        admit,
        batch_m,
        options,
        lowering_ctx,
        &BTreeMap::new(),
    )
}

pub(crate) fn vulkan_kind_s8_coop_mat_saturating(kind: &OpenedKind) -> bool {
    #[cfg(not(target_os = "macos"))]
    if let OpenedKind::Vulkan(opened) = kind {
        let tuples = opened.service().info().cooperative_matrix_tuples();
        let has_nonsat = tuples.iter().any(|t| {
            t.a == seismic_vulkan::CoopMatComponent::S8
                && t.b == seismic_vulkan::CoopMatComponent::S8
                && t.acc == seismic_vulkan::CoopMatComponent::S32
                && !t.saturating_accumulation
        });
        let has_sat = tuples.iter().any(|t| {
            t.a == seismic_vulkan::CoopMatComponent::S8
                && t.b == seismic_vulkan::CoopMatComponent::S8
                && t.acc == seismic_vulkan::CoopMatComponent::S32
                && t.saturating_accumulation
        });
        return has_sat && !has_nonsat;
    }
    #[cfg(target_os = "macos")]
    let _ = kind;
    false
}

pub(crate) fn vulkan_device_s8_coop_mat_saturating(device: &DeviceInner) -> bool {
    vulkan_kind_s8_coop_mat_saturating(&device.kind)
}

/// Compile a checked [`LogicalEntry`] with specialized static dimension
/// bindings (`NativeSpecialization::statics()`) through the 4-layer compiler
/// and form its backend binary artifact through `device`'s [`ProgramFormer`].
pub fn form_compiled_logical_entry_with_statics(
    device: &Arc<DeviceInner>,
    entry: &LogicalEntry,
    admit: AdmitContract,
    batch_m: u32,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
) -> Result<FormedCompiledLogicalEntry, CompileBridgeError> {
    let (target, caps) = target_from_device(device, batch_m);
    let effective_options = enrich_options_for_device(options, device);
    let s8_coop_mat_saturating = vulkan_device_s8_coop_mat_saturating(device);
    let compiled = FourLayerCompileCache::global().compile_logical_entry_with_statics_and_vk_sat(
        entry,
        admit,
        &target,
        caps,
        &effective_options,
        lowering_ctx,
        statics,
        s8_coop_mat_saturating,
    )?;
    form_retained_compiled_entry(device, compiled)
}

/// Form an already-compiled [`CompiledLogicalEntry`] directly into a backend
/// executable through `device`'s [`ProgramFormer`] without recompiling.
pub fn form_retained_compiled_entry(
    device: &Arc<DeviceInner>,
    compiled: Arc<CompiledLogicalEntry>,
) -> Result<FormedCompiledLogicalEntry, CompileBridgeError> {
    let (_, caps) = target_from_device(device, 1);

    let scheduled_kernels: Vec<(StepNodeId, &ScheduledKernel)> = compiled
        .artifact
        .step_graph()
        .nodes()
        .iter()
        .enumerate()
        .filter_map(|(idx, node)| match node {
            StepNode::Kernel(kernel) => Some((StepNodeId(idx), kernel)),
            _ => None,
        })
        .collect();

    let mut sources = Vec::with_capacity(1 + compiled.extra_sources.len());
    sources.push(compiled.source.clone());
    sources.extend(compiled.extra_sources.iter().cloned());

    let requests: Vec<Option<(usize, ProgramEntry)>> = sources
        .iter()
        .enumerate()
        .map(|(idx, src)| Some((idx, src.entries[0].clone())))
        .collect();

    let mut digest = Sha256::new();
    let (route, launch_keys, launch_stats, toolchain_id, backend_name) = match &device.kind {
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(opened) => {
            let former = device.programs.metal();
            let (launches, keys, stats) = form_sources_for_entry(
                former,
                &sources,
                &requests,
                &compiled.entry_name,
            )?;
            launches.identify(&mut digest);
            let toolchain = former.toolchain().identity().material.clone();
            (
                FormedCompiledRoute::Metal {
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Metal,
            )
        }
        OpenedKind::Cuda(opened) => {
            let former = device.programs.cuda_ptx();
            let (launches, keys, stats) = form_sources_for_entry(
                former,
                &sources,
                &requests,
                &compiled.entry_name,
            )?;
            launches.identify(&mut digest);
            let toolchain = format!(
                "{};driver {}",
                former.toolchain().identity().material,
                opened.info().driver_api.0,
            );
            (
                FormedCompiledRoute::Cuda {
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Cuda,
            )
        }
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            if let Some(words) = compiled.spirv_words.as_deref() {
                let _ = register_spirv_words(words);
            }
            let former = device.programs.vulkan_spirv();
            let (launches, keys, stats) = form_sources_for_entry(
                former,
                &sources,
                &requests,
                &compiled.entry_name,
            )?;
            launches.identify(&mut digest);
            let toolchain = former.toolchain().identity().material.clone();
            (
                FormedCompiledRoute::Vulkan {
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Vulkan,
            )
        }
        OpenedKind::Cpu(opened) => {
            let isa = cpu_isa_from_backend(caps.backend)?;
            let (cpu_kernels, _metrics) = form_cpu_kernels_with_store(
                FourLayerCompileCache::global().store().as_ref(),
                isa,
                &compiled.cpu_c_sources,
                &compiled.entry_name,
            )?;
            let mut keys = Vec::with_capacity(cpu_kernels.len());
            let mut stats = Vec::with_capacity(cpu_kernels.len());
            let isa_tag = cpu_kernels
                .first()
                .map(|k| k.isa().target_str())
                .unwrap_or("cpu");
            for (idx, kernel) in cpu_kernels.iter().enumerate() {
                let c_digest = kernel.c_source_digest();
                let symbol = &sources[idx].entries[0].symbol;
                digest.update(kernel.isa().target_str().as_bytes());
                digest.update(b"\0");
                digest.update(symbol.as_bytes());
                digest.update(b"\0");
                digest.update(c_digest);
                keys.push(ArtifactKey::of(&[
                    b"seismic-4layer-cpu-v1",
                    kernel.isa().target_str().as_bytes(),
                    symbol.as_bytes(),
                    c_digest,
                ]));
                stats.push(Vec::new());
            }
            let toolchain = format!("cpu;{};{}", std::env::consts::ARCH, isa_tag);
            (
                FormedCompiledRoute::Cpu {
                    opened: opened.clone(),
                    launches: cpu_kernels,
                },
                keys,
                stats,
                toolchain,
                BackendName::Cpu,
            )
        }
    };

    let launches = scheduled_kernels
        .iter()
        .enumerate()
        .map(|(idx, (step_node, kernel))| {
            let budget_smem_bytes = kernel.budget().smem_bytes;
            let dynamic_smem_bytes = compiled.launch_dynamic_smem_bytes[idx];
            CompiledLaunchMetadata {
                step_node: *step_node,
                symbol: sources[idx].entries[0].symbol.clone(),
                grid: kernel.grid().clone(),
                dispatch: compiled.launch_dispatches[idx].clone(),
                in_dispatch_wait: kernel.in_dispatch_wait().cloned(),
                block: kernel.block(),
                budget_smem_bytes,
                dynamic_smem_bytes,
                artifact_key: launch_keys[idx].clone(),
                statistics: launch_stats[idx].clone(),
            }
        })
        .collect();

    let artifact_identity = NativeArtifactIdentity(format!(
        "{};{};{};{}",
        backend_name.as_str(),
        compiled.entry_name,
        crate::telemetry::hex(&digest.finalize()),
        toolchain_id,
    ));

    let compiled_artifact = Arc::clone(&compiled.artifact);
    let protocol_plan = lower_step_graph_protocol_plan(&compiled.entry_name, &compiled_artifact)?;
    let protocol_steps = compiled.protocol_steps.clone();
    Ok(FormedCompiledLogicalEntry {
        compiled,
        compiled_artifact,
        launches,
        protocol_steps,
        protocol_plan,
        artifact_identity,
        route,
    })
}

fn form_sources_for_entry<T: Toolchain + Sync>(
    former: &ProgramFormer<T>,
    sources: &[ProgramSource],
    requests: &[Option<(usize, ProgramEntry)>],
    entry_name: &str,
) -> Result<(Launches<T::Program>, Vec<ArtifactKey>, Vec<Vec<ProgramStatistic>>), CompileBridgeError>
where
    T::Program: Send + Sync,
{
    let launches = Launches::form(former, sources, requests).map_err(|err| {
        CompileBridgeError::Formation {
            entry_name: entry_name.to_string(),
            detail: err.to_string(),
        }
    })?;
    let mut keys = Vec::with_capacity(requests.len());
    let mut stats = Vec::with_capacity(requests.len());
    for ordinal in 0..requests.len() {
        let key = launches
            .key(ordinal)
            .expect("every compiled kernel launch is formed")
            .clone();
        let (program, entry, _) = launches
            .formed(ordinal)
            .expect("every compiled kernel launch is formed");
        keys.push(key);
        stats.push(T::statistics(program, entry).to_vec());
    }
    Ok((launches, keys, stats))
}

/// Form a slice of [`LoweredKernelSource`]s directly through `device`'s
/// authoritative [`ProgramFormer`] (Metal / CUDA PTX / Vulkan SPIR-V) or
/// persistent CPU binary store (`form_cpu_kernels_with_store`).
pub(crate) fn form_lowered_kernels_for_device(
    device: &Arc<DeviceInner>,
    lowered_kernels: &[LoweredKernelSource],
    entry_name: &str,
    backend: BackendTarget,
) -> Result<
    (
        FormedCompiledRoute,
        Vec<ArtifactKey>,
        Vec<Vec<ProgramStatistic>>,
        NativeArtifactIdentity,
    ),
    CompileBridgeError,
> {
    if lowered_kernels.is_empty() {
        return Err(CompileBridgeError::EmptyStepGraph {
            entry_name: entry_name.to_string(),
        });
    }
    let sources: Vec<ProgramSource> = lowered_kernels.iter().map(|k| k.source.clone()).collect();
    let requests: Vec<Option<(usize, ProgramEntry)>> = sources
        .iter()
        .enumerate()
        .map(|(idx, src)| Some((idx, src.entries[0].clone())))
        .collect();

    let mut digest = Sha256::new();
    let (route, launch_keys, launch_stats, toolchain_id, backend_name) = match &device.kind {
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(opened) => {
            let former = device.programs.metal();
            let (launches, keys, stats) =
                form_sources_for_entry(former, &sources, &requests, entry_name)?;
            launches.identify(&mut digest);
            let toolchain = former.toolchain().identity().material.clone();
            (
                FormedCompiledRoute::Metal {
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Metal,
            )
        }
        OpenedKind::Cuda(opened) => {
            let former = device.programs.cuda_ptx();
            let (launches, keys, stats) =
                form_sources_for_entry(former, &sources, &requests, entry_name)?;
            launches.identify(&mut digest);
            let toolchain = format!(
                "{};driver {}",
                former.toolchain().identity().material,
                opened.info().driver_api.0,
            );
            (
                FormedCompiledRoute::Cuda {
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Cuda,
            )
        }
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            for k in lowered_kernels {
                if let ProgramPayload::SpirvWords(words) = &k.payload {
                    let _ = register_spirv_words(words);
                }
            }
            let former = device.programs.vulkan_spirv();
            let (launches, keys, stats) =
                form_sources_for_entry(former, &sources, &requests, entry_name)?;
            launches.identify(&mut digest);
            let toolchain = former.toolchain().identity().material.clone();
            (
                FormedCompiledRoute::Vulkan {
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Vulkan,
            )
        }
        OpenedKind::Cpu(opened) => {
            let isa = cpu_isa_from_backend(backend)?;
            let cpu_c_sources: Vec<CpuKernelCSource> = lowered_kernels
                .iter()
                .enumerate()
                .map(|(idx, k)| {
                    k.cpu_c_source.clone().ok_or_else(|| CompileBridgeError::Codegen {
                        entry_name: entry_name.to_string(),
                        kernel_index: idx,
                        detail: "CPU LoweredKernelSource missing cpu_c_source".to_string(),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (cpu_kernels, _metrics) = form_cpu_kernels_with_store(
                FourLayerCompileCache::global().store().as_ref(),
                isa,
                &cpu_c_sources,
                entry_name,
            )?;
            let mut keys = Vec::with_capacity(cpu_kernels.len());
            let mut stats = Vec::with_capacity(cpu_kernels.len());
            let isa_tag = cpu_kernels
                .first()
                .map(|k| k.isa().target_str())
                .unwrap_or("cpu");
            for (idx, kernel) in cpu_kernels.iter().enumerate() {
                let c_digest = kernel.c_source_digest();
                let symbol = &sources[idx].entries[0].symbol;
                digest.update(kernel.isa().target_str().as_bytes());
                digest.update(b"\0");
                digest.update(symbol.as_bytes());
                digest.update(b"\0");
                digest.update(c_digest);
                keys.push(ArtifactKey::of(&[
                    b"seismic-4layer-cpu-v1",
                    kernel.isa().target_str().as_bytes(),
                    symbol.as_bytes(),
                    c_digest,
                ]));
                stats.push(Vec::new());
            }
            let toolchain = format!("cpu;{};{}", std::env::consts::ARCH, isa_tag);
            (
                FormedCompiledRoute::Cpu {
                    opened: opened.clone(),
                    launches: cpu_kernels,
                },
                keys,
                stats,
                toolchain,
                BackendName::Cpu,
            )
        }
    };

    let artifact_identity = NativeArtifactIdentity(format!(
        "{};{};{};{}",
        backend_name.as_str(),
        entry_name,
        crate::telemetry::hex(&digest.finalize()),
        toolchain_id,
    ));
    Ok((route, launch_keys, launch_stats, artifact_identity))
}

fn cpu_isa_from_backend(backend: BackendTarget) -> Result<CpuIsa, CompileBridgeError> {
    match backend {
        BackendTarget::Cpu {
            has_sme2,
            has_neon_sdot,
            has_avx512_vnni,
        } => {
            if (has_sme2 || has_neon_sdot) && has_avx512_vnni {
                Err(CompileBridgeError::UnsupportedTarget {
                    detail: "CPU target advertises mutually incompatible AArch64 and x86-64 ISAs"
                        .to_string(),
                })
            } else if has_sme2 {
                Ok(CpuIsa::ArmSme2)
            } else if has_avx512_vnni {
                Ok(CpuIsa::X86Avx512Vnni)
            } else if has_neon_sdot {
                Ok(CpuIsa::ArmNeonSdot)
            } else {
                Err(CompileBridgeError::UnsupportedTarget {
                    detail: "CPU target advertises neither SME2, AVX-512 VNNI, nor NEON SDOT"
                        .to_string(),
                })
            }
        }
        other => Err(CompileBridgeError::UnsupportedTarget {
            detail: format!("expected CPU backend target, got {other:?}"),
        }),
    }
}

/// Metrics returned by [`form_cpu_kernels_with_store`] describing how each
/// kernel launch was hydrated (in-memory weak cache, persistent disk binary
/// cache via `dlopen`, or cold `cc` compilation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CpuBinaryFormMetrics {
    pub in_memory_hits: usize,
    pub disk_binary_hits: usize,
    pub cc_compiles: usize,
}

fn cpu_binary_artifact_key(isa: CpuIsa, c_entry_name: &str, c_digest: &[u8; 32]) -> ArtifactKey {
    ArtifactKey::of(&[
        b"seismic-4layer-cpu-bin-v1",
        std::env::consts::ARCH.as_bytes(),
        std::env::consts::OS.as_bytes(),
        isa.target_str().as_bytes(),
        FOUR_LAYER_COMPILER_BUILD_ID.as_bytes(),
        c_entry_name.as_bytes(),
        c_digest,
    ])
}

/// Hydrate natively compiled CPU kernels for `cpu_c_sources` backed by
/// persistent [`seismic_native_target::ArtifactStore`] caching of compiled
/// `.so`/`.dylib` artifacts.
///
/// Resolution order per launch:
/// 1. Process-wide weak `CompiledCpuKernel` cache (zero disk I/O, zero `cc`).
/// 2. Persistent `ArtifactStore` under [`FOUR_LAYER_CPU_BIN_NAMESPACE`] ->
///    `dlopen` cached `.so`/`.dylib` bytes directly (zero `cc`).
/// 3. Cold `cc` compilation -> persist `.so`/`.dylib` bytes to `store` -> `dlopen`.
pub(crate) fn form_cpu_kernels_with_store(
    store: &dyn seismic_native_target::ArtifactStore,
    isa: CpuIsa,
    cpu_c_sources: &[CpuKernelCSource],
    entry_name: &str,
) -> Result<(Vec<Arc<CompiledCpuKernel>>, CpuBinaryFormMetrics), CompileBridgeError> {
    let form_one = |src: &CpuKernelCSource| -> Result<(Arc<CompiledCpuKernel>, (usize, usize, usize)), CompileBridgeError> {
        let c_digest: [u8; 32] = Sha256::digest(src.c_source.as_bytes()).into();
        if let Some(cached) = CompiledCpuKernel::lookup_cached(isa, &src.c_entry_name, c_digest) {
            return Ok((cached, (1, 0, 0)));
        }

        let bin_key = cpu_binary_artifact_key(isa, &src.c_entry_name, &c_digest);
        if let Some(dylib_bytes) = store.get(FOUR_LAYER_CPU_BIN_NAMESPACE, &bin_key) {
            if let Ok(loaded) = CompiledCpuKernel::load_from_shared_lib_bytes(
                isa,
                src.c_entry_name.clone(),
                c_digest,
                &dylib_bytes,
            ) {
                return Ok((loaded, (0, 1, 0)));
            }
        }

        let (dylib_bytes, compiled_digest) = CompiledCpuKernel::compile_to_shared_lib_bytes(
            isa,
            &src.c_entry_name,
            &src.c_source,
        )
        .map_err(|detail| CompileBridgeError::Formation {
            entry_name: entry_name.to_string(),
            detail,
        })?;
        debug_assert_eq!(compiled_digest, c_digest);
        store.put(FOUR_LAYER_CPU_BIN_NAMESPACE, &bin_key, &dylib_bytes);

        let loaded = CompiledCpuKernel::load_from_shared_lib_bytes(
            isa,
            src.c_entry_name.clone(),
            c_digest,
            &dylib_bytes,
        )
        .map_err(|detail| CompileBridgeError::Formation {
            entry_name: entry_name.to_string(),
            detail,
        })?;
        Ok((loaded, (0, 0, 1)))
    };

    let formed = if cpu_c_sources.len() <= 1 {
        cpu_c_sources
            .iter()
            .map(form_one)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        seismic_threads::pool::par_for_results(cpu_c_sources, form_one)?
    };

    let mut kernels = Vec::with_capacity(formed.len());
    let mut metrics = CpuBinaryFormMetrics::default();
    for (kernel, (mem_hit, disk_hit, cc_compile)) in formed {
        kernels.push(kernel);
        metrics.in_memory_hits += mem_hit;
        metrics.disk_binary_hits += disk_hit;
        metrics.cc_compiles += cc_compile;
    }
    Ok((kernels, metrics))
}

/// Typed Vulkan scalar and cooperative-matrix capabilities queried from an
/// opened `seismic_vulkan::Device` (never scraped from `formation_identity`
/// strings or inferred across operand dtypes).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VulkanDeviceCaps {
    /// Whether pipelines require an explicit 32-lane subgroup size
    /// (`VK_EXT_subgroup_size_control` / dual-wave 32/64 GPUs).
    pub supports_dual_wave: bool,
    /// Whether scalar `VK_KHR_shader_bfloat16::shaderBFloat16Type` is enabled
    /// on the opened device (`SPV_KHR_bfloat16` `BFloat16TypeKHR`).
    pub has_bf16: bool,
    /// Queried subgroup-scope `VkCooperativeMatrixPropertiesKHR` tuples
    /// supported and enabled on the opened device. Each tuple is verified
    /// independently; scalar `has_bf16` + F16 coopmat never implies BF16
    /// coopmat.
    pub coop_mat_tuples: Vec<MmaSpec>,
}

#[cfg(not(target_os = "macos"))]
fn map_vulkan_coop_mat_elem(component: seismic_vulkan::CoopMatComponent) -> MmaElem {
    match component {
        seismic_vulkan::CoopMatComponent::F16 => MmaElem::F16,
        seismic_vulkan::CoopMatComponent::BF16 => MmaElem::BF16,
        seismic_vulkan::CoopMatComponent::F32 => MmaElem::F32,
        seismic_vulkan::CoopMatComponent::S8 => MmaElem::S8,
        seismic_vulkan::CoopMatComponent::S32 => MmaElem::S32,
    }
}

/// Typed Metal scalar and matrix capabilities queried from an opened
/// `seismic_metal::MetalDeviceInfo` (`mr278n #2`: Metal never advertises an
/// MMA tuple that failed `MetalDeviceInfo` probing).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetalDeviceCaps {
    /// Whether `bfloat` arithmetic compiled at the probed language version.
    pub has_bf16: bool,
    /// Whether Metal 4 tensor operations (`matmul2d` on cooperative tensors)
    /// compiled and formed on this device.
    pub forms_tensor_ops: bool,
    /// Probe-qualified `simdgroup_multiply_accumulate` tuples accepted by the
    /// Metal compiler on this device.
    pub simdgroup_mmas: Vec<MmaSpec>,
    /// Probe-qualified Metal 4 `mpp::tensor_ops::matmul2d` tuples accepted on
    /// this device (never extrapolated beyond probed tuples).
    pub tensor_ops_mmas: Vec<MmaSpec>,
}

#[cfg(target_os = "macos")]
fn map_metal_dtype_to_mma_elem(dtype: seismic_lang::types::DType) -> Option<MmaElem> {
    match dtype {
        seismic_lang::types::DType::F16 => Some(MmaElem::F16),
        seismic_lang::types::DType::BF16 => Some(MmaElem::BF16),
        seismic_lang::types::DType::F32 => Some(MmaElem::F32),
        _ => None,
    }
}

/// Derive [`TargetContext`] and [`TargetCapabilities`] directly from a
/// discovered [`Executor`] and its reported [`DeviceProperties`].
///
/// Zero SKU-name tables: every limit and capability comes exclusively from the
/// executor's backend, reported hardware properties (or conservative
/// [`BackendFloor`] when properties were not queried), and probed feature flags.
pub fn target_from_topology(
    executor: &Executor,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    target_from_executor_with_opened(executor, None, None, None, None, None, batch_m)
}

pub(crate) fn target_from_opened_parts(
    executor: &Executor,
    kind: &OpenedKind,
    props: &DeviceProperties,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    let (cuda_cc, cuda_max_blocks_per_sm) = match kind {
        OpenedKind::Cuda(opened) => {
            let info = opened.info();
            let cc = info.compute_capability;
            (Some((cc.major, cc.minor)), info.max_blocks_per_multiprocessor)
        }
        _ => (None, None),
    };
    #[cfg(target_os = "macos")]
    let metal_caps = match kind {
        OpenedKind::Metal(opened) => {
            let info = opened.info();
            let simdgroup_mmas = info
                .matrix_combinations()
                .iter()
                .filter_map(|c| {
                    Some(MmaSpec {
                        m: 8,
                        n: 8,
                        k: 8,
                        a: map_metal_dtype_to_mma_elem(c.left)?,
                        b: map_metal_dtype_to_mma_elem(c.right)?,
                        acc: map_metal_dtype_to_mma_elem(c.accumulator)?,
                        block_scaled: false,
                    })
                })
                .collect();
            let has_bf16 = info.bfloat_arithmetic();
            let forms_tensor_ops = info.properties().value("tensor_ops") != 0;
            let mut tensor_ops_mmas = Vec::new();
            if forms_tensor_ops {
                // `TENSOR_PROBE` qualifies Metal 4 `mpp::tensor_ops::matmul2d`
                // on `half` and `bfloat` into `float` (never extrapolate S8).
                tensor_ops_mmas.push(MmaSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                });
                if has_bf16 {
                    tensor_ops_mmas.push(MmaSpec {
                        m: 32,
                        n: 32,
                        k: 32,
                        a: MmaElem::BF16,
                        b: MmaElem::BF16,
                        acc: MmaElem::F32,
                        block_scaled: false,
                    });
                }
                if info.tensor_int8_matmul_forms() {
                    // `TENSOR_INT8_PROBE` qualified Metal 4 NAX `32x32x32`
                    // `S8 x S8 -> S32` `matmul2d` on live hardware (advertise
                    // only the exact probed tuple, never extrapolate `32x32x16`).
                    tensor_ops_mmas.push(MmaSpec {
                        m: 32,
                        n: 32,
                        k: 32,
                        a: MmaElem::S8,
                        b: MmaElem::S8,
                        acc: MmaElem::S32,
                        block_scaled: false,
                    });
                }
            }
            Some(MetalDeviceCaps {
                has_bf16,
                forms_tensor_ops,
                simdgroup_mmas,
                tensor_ops_mmas,
            })
        }
        _ => None,
    };
    #[cfg(not(target_os = "macos"))]
    let metal_caps: Option<MetalDeviceCaps> = None;

    #[cfg(not(target_os = "macos"))]
    let vulkan_caps = match kind {
        OpenedKind::Vulkan(opened) => {
            let info = opened.service().info();
            let bf16 = info.shader_bfloat16();
            let coop_mat_tuples = info
                .cooperative_matrix_tuples()
                .iter()
                .map(|t| MmaSpec {
                    m: t.m,
                    n: t.n,
                    k: t.k,
                    a: map_vulkan_coop_mat_elem(t.a),
                    b: map_vulkan_coop_mat_elem(t.b),
                    acc: map_vulkan_coop_mat_elem(t.acc),
                    block_scaled: false,
                })
                .collect();
            Some(VulkanDeviceCaps {
                supports_dual_wave: info.requires_subgroup_size(),
                has_bf16: bf16.bfloat16_type,
                coop_mat_tuples,
            })
        }
        _ => None,
    };
    #[cfg(target_os = "macos")]
    let vulkan_caps: Option<VulkanDeviceCaps> = None;
    target_from_executor_with_opened(
        executor,
        Some(*props),
        cuda_cc,
        cuda_max_blocks_per_sm,
        metal_caps.as_ref(),
        vulkan_caps.as_ref(),
        batch_m,
    )
}

/// Serializable Metal Shading Language floor selector for [`BackendCodegenFloor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum MslVersionSpec {
    Metal3_1,
    Metal3_2,
    Metal4_0,
}

impl From<MslVersion> for MslVersionSpec {
    fn from(v: MslVersion) -> Self {
        match v {
            MslVersion::Metal3_1 => Self::Metal3_1,
            MslVersion::Metal3_2 => Self::Metal3_2,
            MslVersion::Metal4_0 => Self::Metal4_0,
        }
    }
}

impl From<MslVersionSpec> for MslVersion {
    fn from(v: MslVersionSpec) -> Self {
        match v {
            MslVersionSpec::Metal3_1 => Self::Metal3_1,
            MslVersionSpec::Metal3_2 => Self::Metal3_2,
            MslVersionSpec::Metal4_0 => Self::Metal4_0,
        }
    }
}

/// Authoritative backend codegen floor and driver/API ceilings plumbed from
/// an opened device (or explicit offline floor profile) into `PtxTarget`,
/// `MslVersion`, and `SpirvTarget` with zero hardcoded overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct BackendCodegenFloor {
    /// CUDA driver maximum PTX ISA `(major, minor)` from `CudaDeviceInfo::driver_max_ptx`
    /// (`cuDriverGetVersion()`). When `None`, resolves to `PtxTarget::baseline_ptx_version()`
    /// (never `(u8::MAX, u8::MAX)`).
    pub cuda_driver_max_ptx: Option<(u8, u8)>,
    /// Metal Shading Language target version from `MetalDeviceInfo::language()`.
    pub metal_msl_version: Option<MslVersionSpec>,
    /// Vulkan maximum SPIR-V `(major, minor)` version (`(1, 5)` for Vulkan 1.2,
    /// `(1, 6)` for Vulkan 1.3).
    pub vulkan_max_spirv_version: (u8, u8),
    /// Explicit `SpirvCapFlags` bitmask supported by the Vulkan device/driver.
    pub vulkan_spirv_caps: u32,
    /// Vulkan `maxComputeSharedMemorySize` in bytes.
    pub vulkan_max_smem_bytes: u32,
    /// Vulkan `S8 x S8 -> S32` saturating cooperative-matrix accumulation flag.
    pub vulkan_s8_coop_mat_saturating: bool,
}

impl Default for BackendCodegenFloor {
    fn default() -> Self {
        Self {
            cuda_driver_max_ptx: None,
            metal_msl_version: None,
            vulkan_max_spirv_version: (1, 6),
            vulkan_spirv_caps: SpirvCapFlags::VULKAN_1_3_BASELINE.0,
            vulkan_max_smem_bytes: 49_152,
            vulkan_s8_coop_mat_saturating: false,
        }
    }
}

impl BackendCodegenFloor {
    /// Derive the exact codegen floor from an opened device's [`OpenedKind`],
    /// [`DeviceProperties`], [`TargetContext`], and [`TargetCapabilities`].
    pub(crate) fn from_opened_kind(
        kind: &OpenedKind,
        props: &DeviceProperties,
        target: &TargetContext,
        caps: &TargetCapabilities,
    ) -> Self {
        #[cfg(target_os = "macos")]
        let _ = props;
        let mut floor = Self::from_target_and_caps(target, caps, false);
        match kind {
            OpenedKind::Cuda(opened) => {
                floor.cuda_driver_max_ptx = Some(opened.info().driver_max_ptx);
            }
            #[cfg(target_os = "macos")]
            OpenedKind::Metal(opened) => {
                let lang = opened.info().language();
                floor.metal_msl_version = Some(match lang {
                    seismic_metal::device_info::LanguageVersion::V4_0
                    | seismic_metal::device_info::LanguageVersion::V4_1 => MslVersionSpec::Metal4_0,
                    seismic_metal::device_info::LanguageVersion::V3_2 => MslVersionSpec::Metal3_2,
                    _ => MslVersionSpec::Metal3_1,
                });
            }
            #[cfg(not(target_os = "macos"))]
            OpenedKind::Vulkan(opened) => {
                let info = opened.service().info();
                let vk_major = (info.api_version >> 22) & 0x7f;
                let vk_minor = (info.api_version >> 12) & 0x3ff;
                floor.vulkan_max_spirv_version = if vk_major > 1 || (vk_major == 1 && vk_minor >= 3) {
                    (1, 6)
                } else {
                    (1, 5)
                };
                let values: &dyn DeviceValues = props;
                let mut spv_caps = SpirvCapFlags::INT8
                    .union(SpirvCapFlags::INT16)
                    .union(SpirvCapFlags::INT64)
                    .union(SpirvCapFlags::INT64_ATOMICS)
                    .union(SpirvCapFlags::SUBGROUP_SHUFFLE);
                if values.value("float16") != 0 {
                    spv_caps = spv_caps.union(SpirvCapFlags::FLOAT16);
                }
                if values.value("fma_32") != 0 {
                    spv_caps = spv_caps.union(SpirvCapFlags::FMA_KHR);
                }
                if info.vulkan13.shader_integer_dot_product || values.value("mixed_dot") != 0 {
                    spv_caps = spv_caps.union(SpirvCapFlags::DOT_4X8);
                }
                if info.shader_bfloat16().bfloat16_type {
                    spv_caps = spv_caps.union(SpirvCapFlags::BF16_KHR);
                }
                if values.value("maximal_reconvergence") != 0 {
                    spv_caps = spv_caps.union(SpirvCapFlags::MAX_RECONVERGE);
                }
                if matches!(caps.backend, BackendTarget::Vulkan { has_coop_mat: true, .. }) {
                    spv_caps = spv_caps.union(SpirvCapFlags::COOP_MAT_KHR);
                }
                floor.vulkan_spirv_caps = spv_caps.0;
                floor.vulkan_max_smem_bytes = target.max_smem_bytes_per_cta.max(1);
                floor.vulkan_s8_coop_mat_saturating = vulkan_kind_s8_coop_mat_saturating(kind);
            }
            OpenedKind::Cpu(_) => {}
        }
        floor
    }

    /// Derive a truthful codegen floor from [`TargetContext`] + [`TargetCapabilities`]
    /// when no live opened device handle is present (e.g. offline compilation or tests).
    pub fn from_target_and_caps(
        target: &TargetContext,
        caps: &TargetCapabilities,
        s8_coop_mat_saturating: bool,
    ) -> Self {
        let mut floor = Self {
            vulkan_s8_coop_mat_saturating: s8_coop_mat_saturating,
            ..Self::default()
        };
        match caps.backend {
            BackendTarget::Cuda { sm_arch, .. } => {
                floor.cuda_driver_max_ptx = Some(PtxTarget::from_sm_code(sm_arch).baseline_ptx_version());
            }
            BackendTarget::Metal { gpu_family, .. } => {
                floor.metal_msl_version = Some(if gpu_family >= 10 {
                    MslVersionSpec::Metal4_0
                } else if gpu_family >= 9 {
                    MslVersionSpec::Metal3_2
                } else {
                    MslVersionSpec::Metal3_1
                });
            }
            BackendTarget::Vulkan {
                has_coop_mat,
                has_int_dot,
                has_bf16,
                ..
            } => {
                let mut spv_caps = SpirvCapFlags::VULKAN_1_2_BASELINE;
                if has_int_dot {
                    spv_caps = spv_caps.union(SpirvCapFlags::DOT_4X8);
                }
                if has_bf16 {
                    spv_caps = spv_caps.union(SpirvCapFlags::BF16_KHR);
                }
                if has_coop_mat {
                    spv_caps = spv_caps.union(SpirvCapFlags::COOP_MAT_KHR);
                }
                floor.vulkan_max_spirv_version = if has_coop_mat || has_bf16 || has_int_dot {
                    (1, 6)
                } else {
                    (1, 5)
                };
                floor.vulkan_spirv_caps = spv_caps.0;
                floor.vulkan_max_smem_bytes = target.max_smem_bytes_per_cta.max(1);
            }
            BackendTarget::Cpu { .. } => {}
        }
        floor
    }

    /// Explicit CUDA floor with a concrete `driver_max_ptx: (u8, u8)` ceiling.
    pub fn with_cuda_driver_max_ptx(mut self, major: u8, minor: u8) -> Self {
        self.cuda_driver_max_ptx = Some((major, minor));
        self
    }

    /// Explicit Metal Shading Language version (`Metal3_1` / `Metal3_2` / `Metal4_0`).
    pub fn with_metal_msl_version(mut self, version: MslVersion) -> Self {
        self.metal_msl_version = Some(version.into());
        self
    }

    /// Explicit Vulkan SPIR-V ceiling, capability flags, and workgroup SMEM limit.
    pub fn with_vulkan_floor(
        mut self,
        max_spirv_version: (u8, u8),
        caps: SpirvCapFlags,
        max_smem_bytes: u32,
    ) -> Self {
        self.vulkan_max_spirv_version = max_spirv_version;
        self.vulkan_spirv_caps = caps.0;
        self.vulkan_max_smem_bytes = max_smem_bytes.max(1);
        self
    }

    /// Resolve a concrete [`PtxTarget`] with a bounded `driver_max_ptx` (never `(u8::MAX, u8::MAX)`).
    pub fn resolve_ptx_target(&self, sm_arch: u16) -> PtxTarget {
        let base = PtxTarget::from_sm_code(sm_arch);
        let (maj, min) = self
            .cuda_driver_max_ptx
            .unwrap_or_else(|| base.baseline_ptx_version());
        base.with_driver_max_ptx(maj, min)
    }

    /// Resolve the exact [`MslVersion`] for `gpu_family`.
    pub fn resolve_msl_version(&self, gpu_family: u32) -> MslVersion {
        match self.metal_msl_version {
            Some(MslVersionSpec::Metal4_0) if gpu_family >= 10 => MslVersion::Metal4_0,
            Some(MslVersionSpec::Metal4_0 | MslVersionSpec::Metal3_2) => MslVersion::Metal3_2,
            Some(MslVersionSpec::Metal3_1) => MslVersion::Metal3_1,
            None => {
                if gpu_family >= 10 {
                    MslVersion::Metal4_0
                } else if gpu_family >= 9 {
                    MslVersion::Metal3_2
                } else {
                    MslVersion::Metal3_1
                }
            }
        }
    }

    /// Resolve the exact [`SpirvTarget`] from plumbed Vulkan API/cap/SMEM limits.
    pub fn resolve_spirv_target(
        &self,
        subgroup_size: u32,
        has_coop_mat: bool,
        has_int_dot: bool,
        has_bf16: bool,
    ) -> SpirvTarget {
        let mut caps = SpirvCapFlags(self.vulkan_spirv_caps);
        if has_coop_mat {
            caps = caps.union(SpirvCapFlags::COOP_MAT_KHR);
        } else {
            caps = caps.without(SpirvCapFlags::COOP_MAT_KHR);
        }
        if has_int_dot {
            caps = caps.union(SpirvCapFlags::DOT_4X8);
        } else {
            caps = caps.without(SpirvCapFlags::DOT_4X8);
        }
        if has_bf16 {
            caps = caps.union(SpirvCapFlags::BF16_KHR);
        } else {
            caps = caps.without(SpirvCapFlags::BF16_KHR);
        }
        let base = if self.vulkan_max_spirv_version >= (1, 6) {
            if has_coop_mat {
                SpirvTarget::vulkan_1_3_coop_mat()
            } else {
                SpirvTarget::vulkan_1_3()
            }
        } else {
            SpirvTarget::vulkan_1_2()
        };
        SpirvTarget {
            subgroup_size: subgroup_size.max(1),
            enable_coop_mat: has_coop_mat && caps.contains(SpirvCapFlags::COOP_MAT_KHR),
            max_spirv_version: self.vulkan_max_spirv_version,
            caps,
            max_smem_bytes: self.vulkan_max_smem_bytes.max(1),
            max_thread_scratch_bytes: base.max_thread_scratch_bytes,
        }
    }
}

/// Complete serializable target profile capturing an opened device's
/// authoritative [`TargetContext`], [`TargetCapabilities`], [`TargetPhysics`],
/// optional measured [`HardwareProfile`](crate::hardware_profile::HardwareProfile),
/// Vulkan `s8_coop_mat_saturating` flag, and plumbed [`BackendCodegenFloor`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TargetProfile {
    pub target: TargetContext,
    pub caps: TargetCapabilities,
    pub physics: TargetPhysics,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware_profile: Option<crate::hardware_profile::HardwareProfile>,
    #[serde(default)]
    pub s8_coop_mat_saturating: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codegen_floor: Option<BackendCodegenFloor>,
}

/// Extract a complete [`TargetProfile`] from an opened local [`DeviceInner`].
pub fn target_profile_from_device(device: &DeviceInner, batch_m: u32) -> TargetProfile {
    let (target, caps) = target_from_device(device, batch_m);
    let codegen_floor = BackendCodegenFloor::from_opened_kind(
        &device.kind,
        device.properties(),
        &target,
        &caps,
    );
    TargetProfile {
        target,
        caps,
        physics: *device.target_physics(),
        hardware_profile: Some(*device.hardware_profile()),
        s8_coop_mat_saturating: codegen_floor.vulkan_s8_coop_mat_saturating,
        codegen_floor: Some(codegen_floor),
    }
}

fn target_from_device(
    device: &DeviceInner,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    target_from_opened_parts(device.info(), &device.kind, device.properties(), batch_m)
}

fn target_from_executor_with_opened(
    executor: &Executor,
    opened_props: Option<DeviceProperties>,
    cuda_cc: Option<(u16, u16)>,
    cuda_max_blocks_per_sm: Option<u32>,
    metal_caps: Option<&MetalDeviceCaps>,
    vulkan_caps: Option<&VulkanDeviceCaps>,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    let backend = executor.backend();
    // Prefer the opened device's properties (which include stored probe answers
    // such as Vulkan `matrix`, `registers_per_thread`, `registers_per_group`)
    // over discovery-time `executor.properties()`, which has empty probes.
    let props = opened_props.or_else(|| executor.properties());

    match backend {
        BackendName::Cuda => cuda_target_from_props_with_limits(
            props,
            cuda_cc,
            cuda_max_blocks_per_sm,
            executor.graph_replay_policy()
                == seismic_topology::GraphReplayPolicy::DirectBulkLaunch,
            batch_m,
        ),
        BackendName::Metal => metal_target_from_props_with_caps(
            props,
            executor.forms_tensor_operations(),
            metal_caps,
            batch_m,
        ),
        BackendName::Vulkan => vulkan_target_from_props(props, vulkan_caps, batch_m),
        BackendName::Cpu => cpu_target_from_props(props, batch_m),
    }
}

fn enrich_options_for_device(
    options: &ScheduleProgramOptions,
    device: &DeviceInner,
) -> ScheduleProgramOptions {
    let mut effective = options.clone();
    effective.physics = *device.target_physics();
    effective
}

fn collect_block_tensor_io(
    block: &Block,
    reads: &mut HashSet<TensorId>,
    writes: &mut HashSet<TensorId>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { tensor, .. } => {
                reads.insert(*tensor);
            }
            Stmt::Store { tensor, .. } => {
                writes.insert(*tensor);
            }
            Stmt::Repack { src, dst, .. } => {
                reads.insert(*src);
                writes.insert(*dst);
            }
            Stmt::Atomic { tensor, .. } => {
                reads.insert(*tensor);
                writes.insert(*tensor);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_block_tensor_io(then_block, reads, writes);
                collect_block_tensor_io(else_block, reads, writes);
            }
            Stmt::For { body, .. } => collect_block_tensor_io(body, reads, writes),
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_block_tensor_io(cond_block, reads, writes);
                collect_block_tensor_io(body, reads, writes);
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {}
        }
    }
}

/// Analytical roofline execution time estimate (in nanoseconds) derived from
/// the scheduled [`StepGraph`] + [`TargetPhysics`] + static dimension bindings.
///
/// Prices every scheduled launch independently using its OWN selected recipe
/// (never applying candidate-wide `admit_i8` to FP16 stages and never borrowing
/// float throughput when an S8 MMA stage has no measured `tc_tflops_s8`) and
/// bills each scheduled launch's actual tensor reads & writes per launch
/// boundary (`mwwpbu #4`): a materialized contraction output read by a
/// subsequent launch pays its write in launch 0 and its read in launch 1, and
/// independent kernels reading the same tensor each pay their own read.
fn index_source_stmts<'a>(
    block: &'a seismic_loop_ir::Block,
    out: &mut HashMap<seismic_loop_ir::StmtId, &'a seismic_loop_ir::Stmt>,
) {
    for (sid, stmt) in &block.stmts {
        out.insert(*sid, stmt);
        match stmt {
            seismic_loop_ir::Stmt::For { body, .. } => index_source_stmts(body, out),
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                index_source_stmts(cond_block, out);
                index_source_stmts(body, out);
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                index_source_stmts(then_block, out);
                index_source_stmts(else_block, out);
            }
            _ => {}
        }
    }
}

/// Resolve the scheduled logical reduction interval `k_logical = ceil((end - start) / step)`
/// directly from a `ScheduledNodeKind::Contract`'s reduction `Stmt::For` (`mz5tq3 #3`).
/// Never substitutes operand row extents (which overbill pitched or prefix contractions)
/// and returns `None` (`CandidateCost::Unknown`) if any bound is symbolically unresolved.
fn resolve_contract_logical_k(
    stmts: &[seismic_loop_ir::StmtId],
    stmt_map: &HashMap<seismic_loop_ir::StmtId, &seismic_loop_ir::Stmt>,
    entry_name: &str,
    extent_nat_exprs: &HashMap<(TensorId, usize), NativeNatExpr>,
    param_nat_exprs: &HashMap<ValId, NativeNatExpr>,
    statics: &BTreeMap<String, u64>,
) -> Option<u64> {
    for sid in stmts {
        let Some(seismic_loop_ir::Stmt::For {
            start,
            end,
            step,
            carries,
            ..
        }) = stmt_map.get(sid)
        else {
            continue;
        };
        if carries.is_empty() {
            continue;
        }
        let start_nat = sym_expr_to_native_nat_with(
            entry_name,
            &start.simplify(),
            extent_nat_exprs,
            param_nat_exprs,
        )
        .ok()?;
        let end_nat = sym_expr_to_native_nat_with(
            entry_name,
            &end.simplify(),
            extent_nat_exprs,
            param_nat_exprs,
        )
        .ok()?;
        let step_nat = sym_expr_to_native_nat_with(
            entry_name,
            &step.simplify(),
            extent_nat_exprs,
            param_nat_exprs,
        )
        .ok()?;
        let start_v = eval_native_nat_expr_for_workspace(&start_nat, statics)?;
        let end_v = eval_native_nat_expr_for_workspace(&end_nat, statics)?;
        let step_v = eval_native_nat_expr_for_workspace(&step_nat, statics)?;
        if step_v == 0 {
            return None;
        }
        return Some(end_v.saturating_sub(start_v).div_ceil(step_v));
    }
    None
}

/// Resolve `(effective_tile_m, effective_tile_n, stage_ctas)` for a
/// `ScheduledNodeKind::Contract` node using the kernel's final
/// `MultiRowWarpMapping` and logical grid-stride domains as the single layout
/// authority (`mvrdbs #4`, `mxx7by #1`):
/// - Never bills provisional `Contract.tile_n` (e.g. subgroup width 32) over an
///   MRW dispatch whose CTAs own `mrw.tile_n` (e.g. 16) columns.
/// - Never confuses a linearized physical `grid.x = m_tiles * n_tiles` with
///   N-only tiles, and resolves grid-strided dimensions to their logical tile
///   iteration counts.
#[allow(clippy::too_many_arguments)]
fn resolve_contract_roofline_coverage(
    kernel: &seismic_schedule::ScheduledKernel,
    contract_tile_m: u32,
    contract_tile_n: u32,
    contract_idx: usize,
    total_ctas: u64,
    dispatch_dims: [u64; 3],
    entry_name: &str,
    extent_nat_exprs: &HashMap<(TensorId, usize), NativeNatExpr>,
    param_nat_exprs: &HashMap<ValId, NativeNatExpr>,
    statics: &BTreeMap<String, u64>,
) -> (f64, f64, u64) {
    if dispatch_dims.contains(&0) {
        return (0.0, 0.0, 0);
    }
    let eval_sym = |expr: &seismic_loop_ir::SymExpr| -> Option<u64> {
        let nat = sym_expr_to_native_nat_with(
            entry_name,
            &expr.simplify(),
            extent_nat_exprs,
            param_nat_exprs,
        )
        .ok()?;
        eval_native_nat_expr_for_workspace(&nat, statics)
    };
    let mut logical_dims = dispatch_dims;
    let mut strided_dim = [false; 3];
    for domain in &kernel.coordinate_map().grid_stride_domains {
        if let Some(ext) = eval_sym(&domain.logical_extent) {
            let d = domain.dim as usize;
            logical_dims[d] = ext;
            strided_dim[d] = true;
        }
    }
    for (_, binding) in &kernel.coordinate_map().bindings {
        if let seismic_schedule::AxisBinding::CtaGridStrided { dim, extent, .. } = binding {
            let d = *dim as usize;
            if !strided_dim[d] {
                if let Some(ext) = eval_sym(extent) {
                    logical_dims[d] = ext;
                    strided_dim[d] = true;
                }
            }
        }
    }
    let has_grid_stride = strided_dim.iter().any(|&s| s);
    let logical_total_ctas = if has_grid_stride {
        logical_dims[0]
            .saturating_mul(logical_dims[1])
            .saturating_mul(logical_dims[2])
    } else {
        total_ctas
    };
    let Some(mrw) = kernel.multi_row_warp_mapping() else {
        return (
            f64::from(contract_tile_m.max(1)),
            f64::from(contract_tile_n.max(1)),
            logical_total_ctas,
        );
    };
    let tile_m_u64 = u64::from(mrw.tile_m.max(1));
    let tile_n_u64 = u64::from(mrw.tile_n.max(1));
    let seg = mrw.segments.get(contract_idx);
    let logical_n_expr = seg.map_or(&mrw.logical_n, |s| &s.logical_n);
    // Preserve `Some(0)` (known zero) distinct from `None` (unknown) so an
    // empty segmented MRW sibling bills 0 outputs rather than falling back to
    // the whole physical dispatch (`m7bh9q #4`).
    let logical_n = eval_sym(logical_n_expr);
    let logical_m = eval_sym(&mrw.logical_m);
    let z_ctas = logical_dims[2];

    let n_tiles_opt = seg
        .and_then(|s| eval_sym(&s.cta_count))
        .or_else(|| logical_n.map(|ln| ln.div_ceil(tile_n_u64)));
    let m_tiles_opt = logical_m.map(|lm| lm.div_ceil(tile_m_u64));

    if logical_n == Some(0)
        || logical_m == Some(0)
        || n_tiles_opt == Some(0)
        || m_tiles_opt == Some(0)
        || z_ctas == 0
    {
        return (0.0, 0.0, 0);
    }

    match (m_tiles_opt, n_tiles_opt) {
        (Some(m_tiles), Some(n_tiles)) => {
            let eff_tm = if let Some(lm) = logical_m {
                (lm as f64).min((m_tiles as f64) * (tile_m_u64 as f64)) / (m_tiles as f64)
            } else {
                tile_m_u64 as f64
            };
            let eff_tn = if let Some(ln) = logical_n {
                (ln as f64).min((n_tiles as f64) * (tile_n_u64 as f64)) / (n_tiles as f64)
            } else {
                tile_n_u64 as f64
            };
            let stage_ctas = n_tiles.saturating_mul(m_tiles).saturating_mul(z_ctas);
            (eff_tm, eff_tn, stage_ctas)
        }
        (None, Some(n_tiles)) => {
            let eff_tn = if let Some(ln) = logical_n {
                (ln as f64).min((n_tiles as f64) * (tile_n_u64 as f64)) / (n_tiles as f64)
            } else {
                tile_n_u64 as f64
            };
            let stage_ctas = if seg.is_some() {
                n_tiles
                    .saturating_mul(logical_dims[1].max(1))
                    .saturating_mul(z_ctas)
            } else {
                logical_total_ctas.max(n_tiles.saturating_mul(z_ctas))
            };
            (tile_m_u64 as f64, eff_tn, stage_ctas)
        }
        (Some(m_tiles), None) => {
            let eff_tm = if let Some(lm) = logical_m {
                (lm as f64).min((m_tiles as f64) * (tile_m_u64 as f64)) / (m_tiles as f64)
            } else {
                tile_m_u64 as f64
            };
            let stage_ctas = logical_total_ctas.max(m_tiles.saturating_mul(z_ctas));
            (eff_tm, tile_n_u64 as f64, stage_ctas)
        }
        (None, None) => (tile_m_u64 as f64, tile_n_u64 as f64, logical_total_ctas),
    }
}

fn estimate_roofline_ns(
    compiled: &CompiledLogicalEntry,
    physics: &TargetPhysics,
    tc_tflops_s8: Option<f64>,
    tensor_traffic: Option<&HashMap<TensorId, (u64, u64)>>,
    statics: &BTreeMap<String, u64>,
) -> Option<f64> {
    let target = compiled.artifact.target();
    let launch_overhead_ns = physics.launch_overhead_us * 1000.0;
    let stream_bw = physics.stream_bw_gb_s.max(1.0);
    let vec_tflops = physics.vec_fp32_tflops.max(1e-3);
    let fp_tc_tflops = physics.tc_tflops.max(vec_tflops);
    let mut source_stmt_map = HashMap::new();
    index_source_stmts(compiled.artifact.source_body(), &mut source_stmt_map);

    // Pre-scan each scheduled kernel launch independently so every launch bills
    // its OWN explicit tensor reads and writes (excluding only tensors already
    // billed by a `Contract` node inside that SAME launch). Global deduplication
    // is NEVER used to drop cross-launch reads of materialized intermediates or
    // repeated reads across independent kernels (`mwwpbu #4`).
    let mut ever_billed_reads: HashSet<TensorId> = HashSet::new();
    let mut ever_billed_writes: HashSet<TensorId> = HashSet::new();
    let mut per_kernel_non_contract_bytes: Vec<(bool, f64)> = Vec::new();
    let mut unattributed_non_contract_count = 0usize;

    for node in compiled.artifact.step_graph().nodes() {
        let StepNode::Kernel(kernel) = node else {
            continue;
        };
        let mut launch_contract_reads: HashSet<TensorId> = HashSet::new();
        let mut launch_contract_writes: HashSet<TensorId> = HashSet::new();
        let mut stage_reads: HashSet<TensorId> = HashSet::new();
        let mut stage_writes: HashSet<TensorId> = HashSet::new();
        let mut has_contract = false;

        for snode in &kernel.graph().nodes {
            match &snode.kind {
                ScheduledNodeKind::Contract { recipes, .. } => {
                    has_contract = true;
                    for (tid, _) in recipes {
                        launch_contract_reads.insert(*tid);
                        ever_billed_reads.insert(*tid);
                    }
                    for out in &snode.outputs {
                        if let ValueResidency::Global(tid) = out.residency {
                            launch_contract_writes.insert(tid);
                            ever_billed_writes.insert(tid);
                        }
                    }
                }
                ScheduledNodeKind::ControlOrScalar { block } => {
                    collect_block_tensor_io(block, &mut stage_reads, &mut stage_writes);
                    for out in &snode.outputs {
                        if let ValueResidency::Global(tid) = out.residency {
                            stage_writes.insert(tid);
                        }
                    }
                }
                ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                    stage_reads.insert(spec.src_tensor);
                    for out in &snode.outputs {
                        if let ValueResidency::Global(tid) = out.residency {
                            stage_writes.insert(tid);
                        }
                    }
                }
                ScheduledNodeKind::PartitionedReduce { .. }
                | ScheduledNodeKind::ExactOrderedParallelOut { .. }
                | ScheduledNodeKind::ChunkedWy { .. } => {
                    for out in &snode.outputs {
                        if let ValueResidency::Global(tid) = out.residency {
                            stage_writes.insert(tid);
                        }
                    }
                }
            }
        }

        // Exclude only tensors already accounted for by a `Contract` node in
        // this SAME launch; cross-launch reads of materialized contraction
        // outputs and repeated reads across independent kernels are billed per
        // scheduled transfer.
        let mut direct_bytes = 0u64;
        if let Some(traffic_map) = tensor_traffic {
            for tid in stage_reads {
                if !launch_contract_reads.contains(&tid) {
                    ever_billed_reads.insert(tid);
                    if let Some((r, w)) = traffic_map.get(&tid) {
                        let transfer_bytes = if *r > 0 { *r } else { *w };
                        direct_bytes = direct_bytes.saturating_add(transfer_bytes);
                    }
                }
            }
            for tid in stage_writes {
                if !launch_contract_writes.contains(&tid) {
                    ever_billed_writes.insert(tid);
                    if let Some((r, w)) = traffic_map.get(&tid) {
                        let transfer_bytes = if *w > 0 { *w } else { *r };
                        direct_bytes = direct_bytes.saturating_add(transfer_bytes);
                    }
                }
            }
        }
        if !has_contract && direct_bytes == 0 {
            unattributed_non_contract_count += 1;
        }
        per_kernel_non_contract_bytes.push((has_contract, direct_bytes as f64));
    }

    let remaining_non_contract_bytes: Option<u64> = tensor_traffic.map(|traffic_map| {
        traffic_map
            .iter()
            .map(|(tid, (r, w))| {
                let rem_r = if ever_billed_reads.contains(tid) { 0 } else { *r };
                let rem_w = if ever_billed_writes.contains(tid) { 0 } else { *w };
                rem_r.saturating_add(rem_w)
            })
            .sum()
    });

    let mut total_ns = 0.0;
    let mut had_nonempty_launch = false;
    let mut launch_idx = 0usize;

    for node in compiled.artifact.step_graph().nodes() {
        let StepNode::Kernel(kernel) = node else {
            continue;
        };

        let dispatch = compiled.launch_dispatches.get(launch_idx);
        let stage_non_contract = per_kernel_non_contract_bytes.get(launch_idx).copied();
        launch_idx += 1;

        let dispatch_dims: [u64; 3] = dispatch
            .map(|d| {
                let dims = match d {
                    NativeLaunchDispatch::Direct(g) => g,
                    NativeLaunchDispatch::Indirect { bound_groups, .. } => bound_groups,
                };
                [
                    eval_native_nat_expr_for_workspace(&dims[0], statics)
                        .unwrap_or(u64::from(physics.num_sms).max(1)),
                    eval_native_nat_expr_for_workspace(&dims[1], statics)
                        .unwrap_or(1),
                    eval_native_nat_expr_for_workspace(&dims[2], statics)
                        .unwrap_or(1),
                ]
            })
            .unwrap_or([u64::from(physics.num_sms).max(1), 1, 1]);
        let total_ctas: u64 = dispatch_dims
            .iter()
            .fold(1u64, |acc, &v| acc.saturating_mul(v));
        if total_ctas == 0 {
            continue;
        }
        had_nonempty_launch = true;

        let [bx, by, bz] = kernel.block();
        let threads_per_cta = u64::from(bx)
            .saturating_mul(u64::from(by))
            .saturating_mul(u64::from(bz))
            .max(1);

        let budget = kernel.budget();
        let smem_ctas = if budget.smem_bytes > 0 {
            target.max_smem_bytes_per_sm / budget.smem_bytes
        } else {
            target.max_ctas_per_sm
        };
        let reg_ctas = if budget.regs_per_thread > 0 {
            let regs_per_cta = (budget.regs_per_thread as u64)
                .saturating_mul(threads_per_cta)
                .max(1);
            (u64::from(target.max_regs_per_sm) / regs_per_cta).min(u64::from(u32::MAX)) as u32
        } else {
            target.max_ctas_per_sm
        };
        let ctas_per_sm = smem_ctas.min(reg_ctas).min(target.max_ctas_per_sm).max(1);
        let full_wave_ctas = (f64::from(physics.num_sms) * f64::from(ctas_per_sm)).max(1.0);
        let waves = ((total_ctas as f64) / full_wave_ctas).ceil().max(1.0);
        let wave_quant_factor = (waves * full_wave_ctas / (total_ctas.max(1) as f64)).max(1.0);

        let mut kernel_bytes = 0.0;
        let mut kernel_compute_ns = 0.0;

        let mut contract_idx = 0usize;
        for snode in &kernel.graph().nodes {
            match &snode.kind {
                ScheduledNodeKind::Contract {
                    stmts,
                    tile_m,
                    tile_n,
                    tile_k: _,
                    recipes,
                    ..
                } => {
                    let (tm, tn, stage_ctas) = resolve_contract_roofline_coverage(
                        kernel,
                        *tile_m,
                        *tile_n,
                        contract_idx,
                        total_ctas,
                        dispatch_dims,
                        &compiled.entry_name,
                        &compiled.extent_nat_exprs,
                        &compiled.param_nat_exprs,
                        statics,
                    );
                    contract_idx += 1;
                    // Split-K roofline billing (`ms9cv2 #4` + `mz5tq3 #3` + `mvrdbs #4`):
                    // - `SplitReduceRole::Merge` performs ONLY the partial-sum
                    //   read (`split_k` f32 partials per output) + scalar
                    //   reduction + final output write — never a full dot!
                    // - `SplitReduceRole::Partial` divides the scheduled logical
                    //   reduction interval `k_logical` (NOT pitched operand row
                    //   extent) by `split_k` per CTA and adds partial-sum writes.
                    if let Some(sr) = kernel.split_reduce() {
                        if sr.role == seismic_schedule::SplitReduceRole::Merge {
                            let split_k = f64::from(sr.partitions.max(1));
                            let cta_bytes = tm * tn * (split_k + 1.0) * 4.0;
                            let cta_flops = tm * tn * split_k;
                            kernel_bytes += (stage_ctas as f64) * cta_bytes;
                            kernel_compute_ns +=
                                ((stage_ctas as f64) * cta_flops) / (vec_tflops * 1e3);
                            continue;
                        }
                    }
                    let split_k = kernel
                        .split_reduce()
                        .filter(|sr| sr.role == seismic_schedule::SplitReduceRole::Partial)
                        .map_or(1.0, |sr| f64::from(sr.partitions.max(1)));
                    // Honor `mcxgwz #6` & `mz5tq3 #3`: use the scheduled logical
                    // reduction interval `k_logical` from the `Contract` node's
                    // reduction `Stmt::For`, never fabricating `K` from operand
                    // row extents or `tile_k` when symbolically unknown.
                    let k_logical = resolve_contract_logical_k(
                        stmts,
                        &source_stmt_map,
                        &compiled.entry_name,
                        &compiled.extent_nat_exprs,
                        &compiled.param_nat_exprs,
                        statics,
                    )?;
                    let eff_k = (k_logical as f64) / split_k;
                    let cta_flops = 2.0 * tm * tn * eff_k;
                    // Derive exact per-operand bytes from this stage's own recipes.
                    let mut cta_operand_bytes = 0.0;
                    for (idx, (_, recipe)) in recipes.iter().enumerate() {
                        let fmt = recipe.format();
                        let bpe = (fmt.bytes_per_block() as f64)
                            / (fmt.elems_per_block().max(1) as f64);
                        let elems = if idx == 0 { tm * eff_k } else { tn * eff_k };
                        cta_operand_bytes += elems * bpe;
                    }
                    let cta_bytes = cta_operand_bytes + tm * tn * 4.0;
                    kernel_bytes += (stage_ctas as f64) * cta_bytes;

                    // Price this stage using its OWN selected MMA recipe:
                    // - S8 MMA requires measured `tc_tflops_s8` (never borrows float throughput).
                    // - Non-S8 MMA uses measured float `tc_tflops`.
                    // - Non-MMA uses `vec_tflops`.
                    let stage_flops = (stage_ctas as f64) * cta_flops;
                    let stage_mma = recipes.iter().find_map(|(_, r)| r.mma());
                    let stage_rate_tflops = match stage_mma {
                        Some(mma) if !target.supported_mmas.is_empty() => {
                            let is_s8 =
                                matches!(mma.a, MmaElem::S8) || matches!(mma.b, MmaElem::S8);
                            if is_s8 {
                                tc_tflops_s8?.max(vec_tflops)
                            } else {
                                fp_tc_tflops
                            }
                        }
                        _ => vec_tflops,
                    };
                    kernel_compute_ns += stage_flops / (stage_rate_tflops * 1e3);
                }
                ScheduledNodeKind::PartitionedReduce { .. }
                | ScheduledNodeKind::ExactOrderedParallelOut { .. }
                | ScheduledNodeKind::ChunkedWy { .. }
                | ScheduledNodeKind::PreQuantizeActI8 { .. }
                | ScheduledNodeKind::ControlOrScalar { .. } => {}
            }
        }
        if let Some((stage_has_contract, direct)) = stage_non_contract {
            if direct > 0.0 {
                kernel_bytes += direct;
            } else if !stage_has_contract {
                let rem = remaining_non_contract_bytes?;
                kernel_bytes += (rem as f64) / (unattributed_non_contract_count.max(1) as f64);
            }
        }

        // Bytes / (GB/s) = ns; FLOPs / (TFLOP/s * 1e3) = ns.
        let mem_ns = kernel_bytes / stream_bw;
        let compute_ns = kernel_compute_ns * wave_quant_factor;

        total_ns += launch_overhead_ns + mem_ns.max(compute_ns);
    }

    if !had_nonempty_launch {
        return Some(0.0);
    }
    Some(total_ns.max(launch_overhead_ns.max(1.0)))
}

/// One 4-layer compilation request for [`compile_logical_entries_parallel`] or
/// [`compile_logical_entries_records_parallel`].
pub struct CompileEntryRequest<'a> {
    pub entry: &'a LogicalEntry,
    pub admit: AdmitContract,
    pub target: &'a TargetContext,
    pub caps: TargetCapabilities,
    pub options: &'a ScheduleProgramOptions,
    pub lowering_ctx: &'a LoweringContext,
    /// Optional volatile runtime timing/measurement evidence or live buffer
    /// generation. Explicitly ignored by [`FourLayerCacheKey`] so telemetry
    /// changes never invalidate compiled binaries.
    pub volatile_evidence: Option<VolatileCompileEvidence>,
}

/// One device-formation request for [`form_compiled_logical_entries_parallel`].
pub struct FormEntryRequest<'a> {
    pub entry: &'a LogicalEntry,
    pub admit: AdmitContract,
    pub batch_m: u32,
    pub options: &'a ScheduleProgramOptions,
    pub lowering_ctx: &'a LoweringContext,
}

/// Compile a checked [`LogicalEntry`] through the 4-layer pipeline with
/// process-wide assumption-keyed caching and single-flight deduplication:
///
/// `FourLayerCompileCache::global()` ->
/// `lift_entry` -> `schedule_program_with_options` -> `lower_scheduled_kernel` -> [`ProgramSource`].
///
/// Fails closed with [`CompileBridgeError`] on any admission mismatch,
/// scheduling rejection, empty step graph, or codegen failure.
pub fn compile_logical_entry(
    entry: &LogicalEntry,
    admit: AdmitContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
) -> Result<CompiledLogicalEntry, CompileBridgeError> {
    compile_logical_entry_with_statics(
        entry,
        admit,
        target,
        caps,
        options,
        lowering_ctx,
        &BTreeMap::new(),
    )
}

/// Compile a checked [`LogicalEntry`] with specialized static dimension
/// bindings (`NativeSpecialization::statics()`) through the 4-layer pipeline
/// with process-wide assumption-keyed caching and single-flight deduplication.
pub fn compile_logical_entry_with_statics(
    entry: &LogicalEntry,
    admit: AdmitContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
) -> Result<CompiledLogicalEntry, CompileBridgeError> {
    FourLayerCompileCache::global()
        .compile_logical_entry_with_statics(
            entry,
            admit,
            target,
            caps,
            options,
            lowering_ctx,
            statics,
        )
        .map(|arc| (*arc).clone())
}

/// Estimate the number of compiled kernel launches for a checked [`LogicalEntry`]
/// on `backend` at `statics` and `batch_m` using default/generic target
/// properties (`cuda_target_from_props(None, ...)`, `ScheduleProgramOptions::for_tests()`,
/// `LoweringContext::default()`).
///
/// NOTE: This is a **pre-formation symbolic launch estimate** for sizing and
/// cost assessment before a live device artifact is formed — NOT a formed-artifact
/// census from a concrete runtime device (which may differ due to device-specific
/// SM count, occupancy, or precision/lowering context).
pub fn estimate_logical_entry_launch_count(
    backend: BackendName,
    entry: &LogicalEntry,
    statics: &BTreeMap<String, u64>,
    batch_m: u32,
) -> Result<u64, CompileBridgeError> {
    let eff_m = batch_m.max(1);
    let (target, caps) = match backend {
        BackendName::Cuda => cuda_target_from_props(None, None, false, eff_m),
        BackendName::Metal => metal_target_from_props(None, false, eff_m),
        BackendName::Vulkan => vulkan_target_from_props(None, None, eff_m),
        BackendName::Cpu => cpu_target_from_props(None, eff_m),
    };
    let compiled = compile_logical_entry_with_statics(
        entry,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
        statics,
    )?;
    Ok(compiled.launch_dispatches.len() as u64)
}

/// Compile a checked [`LogicalEntry`] through an explicit [`FourLayerCompileCache`]
/// (useful for isolated tests or device-scoped stores).
pub fn compile_logical_entry_with_cache(
    cache: &FourLayerCompileCache,
    entry: &LogicalEntry,
    admit: AdmitContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
) -> Result<CompiledLogicalEntry, CompileBridgeError> {
    cache
        .compile_logical_entry(entry, admit, target, caps, options, lowering_ctx)
        .map(|arc| (*arc).clone())
}

/// Compile a checked [`LogicalEntry`] directly under a single-owner
/// [`PrecisionContract`] (flowing `precision` cleanly through `seismic-operand`,
/// `seismic-schedule`, and `seismic-codegen` while keeping `LoopIR` lossless).
pub fn compile_logical_entry_with_precision(
    entry: &LogicalEntry,
    precision: &PrecisionContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
) -> Result<CompiledLogicalEntry, CompileBridgeError> {
    let admit = AdmitContract::from(precision);
    let effective_options = options.clone().with_precision(precision.clone());
    let mut effective_ctx = lowering_ctx.clone();
    effective_ctx.policy = effective_ctx.policy.with_precision(precision.clone());
    compile_logical_entry_with_statics(
        entry,
        admit,
        target,
        caps,
        &effective_options,
        &effective_ctx,
        statics,
    )
}

/// Compile and form a checked [`LogicalEntry`] directly under a single-owner
/// [`PrecisionContract`].
#[allow(clippy::too_many_arguments)]
pub fn form_compiled_logical_entry_with_precision(
    device: &Arc<DeviceInner>,
    entry: &LogicalEntry,
    precision: &PrecisionContract,
    batch_m: u32,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
) -> Result<FormedCompiledLogicalEntry, CompileBridgeError> {
    let admit = AdmitContract::from(precision);
    let effective_options = options.clone().with_precision(precision.clone());
    let mut effective_ctx = lowering_ctx.clone();
    effective_ctx.policy = effective_ctx.policy.with_precision(precision.clone());
    form_compiled_logical_entry_with_statics(
        device,
        entry,
        admit,
        batch_m,
        &effective_options,
        &effective_ctx,
        statics,
    )
}

/// Derive observable targets and storage provenance from a checked [`LogicalEntry`].
pub fn derive_entry_provenance(entry: &LogicalEntry) -> DeclaredProvenance {
    let mut provenance = DeclaredProvenance::default();
    let schema = entry.schema();
    // Identify any result that shares a backing mutable parameter (conservative
    // alias grouping when both mutable params and tensor results exist with
    // matching representation & rank).
    let mut mutable_params: Vec<(u32, seismic_lang::ids::RepresentationId, usize)> = Vec::new();
    for (idx, param) in schema.parameters().iter().enumerate() {
        if let ParameterKind::Tensor {
            access: TensorAccess::Mutable,
            representation,
            axes,
        } = &param.kind
        {
            mutable_params.push((idx as u32, *representation, axes.len()));
        }
    }
    for (r_idx, result) in schema.results().iter().enumerate() {
        if let ResultKind::Tensor {
            representation,
            axes,
        } = &result.kind
        {
            let result_target = ObservableTarget::result(r_idx as u32);
            for &(p_idx, p_repr, p_rank) in &mutable_params {
                if *representation == p_repr && axes.len() == p_rank {
                    provenance.add_alias_group(vec![
                        result_target.clone(),
                        ObservableTarget::MutableParam(p_idx),
                    ]);
                }
            }
        }
    }
    provenance
}

fn entry_observable_targets(entry: &LogicalEntry) -> Vec<ObservableTarget> {
    let schema = entry.schema();
    let mut targets = Vec::new();
    for (idx, _) in schema.results().iter().enumerate() {
        targets.push(ObservableTarget::result(idx as u32));
    }
    for (idx, param) in schema.parameters().iter().enumerate() {
        if matches!(
            param.kind,
            ParameterKind::Tensor {
                access: TensorAccess::Mutable,
                ..
            }
        ) {
            targets.push(ObservableTarget::MutableParam(idx as u32));
        }
    }
    if targets.is_empty() {
        targets.push(ObservableTarget::result(0));
    }
    targets
}

/// Hash the complete execution semantics of a [`CompiledLogicalEntry`]:
/// compiled launch code, launch dispatch geometry (`DispatchGrid` / block /
/// dynamic SMEM / scratch buffers), `StepGraph` protocol steps (`in_dispatch_wait`
/// / host wait / publish / page protocol placement and edges), and bind
/// obligations (`BindRequirement`s, alignment/contiguity ordinals).
pub(crate) fn hash_compiled_execution_semantics(h: &mut Sha256, compiled: &CompiledLogicalEntry) {
    h.update(b"compiled-execution-semantics-v1\0");
    h.update((compiled.entry_name.len() as u64).to_le_bytes());
    h.update(compiled.entry_name.as_bytes());

    // 1. Compiled launch code (primary + extra GPU sources, SPIR-V words, CPU C sources).
    h.update((compiled.source.text.len() as u64).to_le_bytes());
    h.update(compiled.source.text.as_bytes());
    h.update((compiled.source.entries.len() as u64).to_le_bytes());
    for entry in &compiled.source.entries {
        h.update((entry.symbol.len() as u64).to_le_bytes());
        h.update(entry.symbol.as_bytes());
    }
    h.update((compiled.extra_sources.len() as u64).to_le_bytes());
    for extra in &compiled.extra_sources {
        h.update((extra.text.len() as u64).to_le_bytes());
        h.update(extra.text.as_bytes());
        h.update((extra.entries.len() as u64).to_le_bytes());
        for entry in &extra.entries {
            h.update((entry.symbol.len() as u64).to_le_bytes());
            h.update(entry.symbol.as_bytes());
        }
    }
    match &compiled.spirv_words {
        Some(words) => {
            h.update([1u8]);
            h.update((words.len() as u64).to_le_bytes());
            for w in words {
                h.update(w.to_le_bytes());
            }
        }
        None => h.update([0u8]),
    }
    h.update((compiled.cpu_c_sources.len() as u64).to_le_bytes());
    for cpu in &compiled.cpu_c_sources {
        h.update((cpu.c_entry_name.len() as u64).to_le_bytes());
        h.update(cpu.c_entry_name.as_bytes());
        h.update((cpu.c_source.len() as u64).to_le_bytes());
        h.update(cpu.c_source.as_bytes());
    }

    // 2. Launch dispatch geometry (resolved dispatches, dynamic SMEM, scratch buffers).
    h.update((compiled.launch_dispatches.len() as u64).to_le_bytes());
    for dispatch in &compiled.launch_dispatches {
        let repr = format!("{dispatch:?}");
        h.update((repr.len() as u64).to_le_bytes());
        h.update(repr.as_bytes());
    }
    h.update((compiled.launch_dynamic_smem_bytes.len() as u64).to_le_bytes());
    for &smem in &compiled.launch_dynamic_smem_bytes {
        h.update(smem.to_le_bytes());
    }
    h.update((compiled.scratch_buffers.len() as u64).to_le_bytes());
    for (name, expr) in &compiled.scratch_buffers {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        let expr_repr = format!("{expr:?}");
        h.update((expr_repr.len() as u64).to_le_bytes());
        h.update(expr_repr.as_bytes());
    }

    // 3. StepGraph geometry, protocol nodes (in_dispatch_wait / host wait / publish /
    //    page prefetch placement), edges, and per-kernel bind requirements.
    let graph = compiled.artifact.step_graph();
    h.update((graph.nodes().len() as u64).to_le_bytes());
    for node in graph.nodes() {
        match node {
            StepNode::Kernel(kernel) => {
                h.update([0u8]);
                let grid_repr = format!("{:?}", kernel.grid());
                h.update((grid_repr.len() as u64).to_le_bytes());
                h.update(grid_repr.as_bytes());
                for b in kernel.block() {
                    h.update(b.to_le_bytes());
                }
                h.update((kernel.budget().smem_bytes as u64).to_le_bytes());
                let wait_repr = format!("{:?}", kernel.in_dispatch_wait());
                h.update((wait_repr.len() as u64).to_le_bytes());
                h.update(wait_repr.as_bytes());
                let reqs_repr = format!("{:?}", kernel.bind_requirements());
                h.update((reqs_repr.len() as u64).to_le_bytes());
                h.update(reqs_repr.as_bytes());
            }
            StepNode::HostPublish(proto) => {
                h.update([1u8]);
                let repr = format!("{proto:?}");
                h.update((repr.len() as u64).to_le_bytes());
                h.update(repr.as_bytes());
            }
            StepNode::HostWait(proto) => {
                h.update([2u8]);
                let repr = format!("{proto:?}");
                h.update((repr.len() as u64).to_le_bytes());
                h.update(repr.as_bytes());
            }
            StepNode::RequestPages(page) => {
                h.update([3u8]);
                let repr = format!("{page:?}");
                h.update((repr.len() as u64).to_le_bytes());
                h.update(repr.as_bytes());
            }
            StepNode::AwaitPages(page) => {
                h.update([4u8]);
                let repr = format!("{page:?}");
                h.update((repr.len() as u64).to_le_bytes());
                h.update(repr.as_bytes());
            }
        }
    }
    h.update((graph.edges().len() as u64).to_le_bytes());
    for edge in graph.edges() {
        let repr = format!("{edge:?}");
        h.update((repr.len() as u64).to_le_bytes());
        h.update(repr.as_bytes());
    }
    h.update((compiled.protocol_steps.len() as u64).to_le_bytes());
    for step in &compiled.protocol_steps {
        let repr = format!("{step:?}");
        h.update((repr.len() as u64).to_le_bytes());
        h.update(repr.as_bytes());
    }

    // 4. Artifact-level bind obligations (BindRequirements + alignment/contiguity ordinals).
    let bind_reqs_repr = format!("{:?}", compiled.artifact.bind_requirements());
    h.update((bind_reqs_repr.len() as u64).to_le_bytes());
    h.update(bind_reqs_repr.as_bytes());
    h.update((compiled.origin_aligned_16b_ordinals.len() as u64).to_le_bytes());
    for &ord in &compiled.origin_aligned_16b_ordinals {
        h.update((ord as u64).to_le_bytes());
    }
    h.update((compiled.contiguous_layout_ordinals.len() as u64).to_le_bytes());
    for &ord in &compiled.contiguous_layout_ordinals {
        h.update((ord as u64).to_le_bytes());
    }
    h.update((compiled.ring_slot_layout_requirements.len() as u64).to_le_bytes());
    for req in &compiled.ring_slot_layout_requirements {
        h.update((req.ordinal as u64).to_le_bytes());
        h.update(req.align_bytes.to_le_bytes());
        h.update([u8::from(req.contiguous)]);
        h.update(req.min_bytes.to_le_bytes());
    }
    h.update((compiled.decoded_weight_fits_f16_ordinals.len() as u64).to_le_bytes());
    for &ord in &compiled.decoded_weight_fits_f16_ordinals {
        h.update((ord as u64).to_le_bytes());
    }
}

/// Hash a lowered [`CompiledStepProtocolPlan`] into a SHA-256 hasher.
pub(crate) fn hash_protocol_plan(h: &mut Sha256, plan: &CompiledStepProtocolPlan) {
    h.update(b"compiled-protocol-plan-v1\0");
    h.update((plan.launch_count as u64).to_le_bytes());
    h.update([u8::from(plan.has_in_dispatch_wait)]);
    h.update((plan.steps.len() as u64).to_le_bytes());
    for step in &plan.steps {
        let repr = format!("{step:?}");
        h.update((repr.len() as u64).to_le_bytes());
        h.update(repr.as_bytes());
    }
    h.update((plan.phases.len() as u64).to_le_bytes());
    for phase in &plan.phases {
        h.update((phase.launch_range.start as u64).to_le_bytes());
        h.update((phase.launch_range.end as u64).to_le_bytes());
    }
}

/// Canonical execution-identity digest for a compiled candidate covering:
/// compiled launch code + launch dispatch geometry (`DispatchGrid`/block/dynamic
/// SMEM) + protocol steps (`in_dispatch_wait` / host wait placement) + bind
/// obligations (`BindRequirement`s / record-port ABI).
pub fn digest_compiled_entry(compiled: &CompiledLogicalEntry, abi: &AbiLayout) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"compiled-candidate-execution-v2\0");
    hash_compiled_execution_semantics(&mut h, compiled);
    h.update(digest_candidate_abi(abi));
    h.finalize().into()
}

/// Deterministic SHA-256 digest of the record-port, awaited, and coherence ABI
/// declarations governing compilation and runtime binding.
pub fn digest_candidate_abi(abi: &AbiLayout) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"candidate-abi-domain-v1\0");

    let mut record_names: Vec<&String> = abi.record_param_names.iter().collect();
    record_names.sort();
    h.update((record_names.len() as u64).to_le_bytes());
    for name in record_names {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
    }

    let mut record_results: Vec<u32> = abi.record_result_ordinals.iter().copied().collect();
    record_results.sort_unstable();
    h.update((record_results.len() as u64).to_le_bytes());
    for ord in record_results {
        h.update(ord.to_le_bytes());
    }

    let mut record_port_tensors: Vec<u32> = abi.record_port_tensors.iter().map(|t| t.0).collect();
    record_port_tensors.sort_unstable();
    h.update((record_port_tensors.len() as u64).to_le_bytes());
    for tid in record_port_tensors {
        h.update(tid.to_le_bytes());
    }

    let mut awaited_tensors: Vec<u32> = abi.awaited_tensors.iter().map(|t| t.0).collect();
    awaited_tensors.sort_unstable();
    h.update((awaited_tensors.len() as u64).to_le_bytes());
    for tid in awaited_tensors {
        h.update(tid.to_le_bytes());
    }

    let mut coherence: Vec<(u32, u8)> = abi
        .tensor_coherence
        .iter()
        .map(|(t, c)| {
            let tag = match c {
                seismic_codegen::StorageCoherence::DeviceLocal => 0u8,
                seismic_codegen::StorageCoherence::HostVisible => 1u8,
                seismic_codegen::StorageCoherence::Awaited => 2u8,
            };
            (t.0, tag)
        })
        .collect();
    coherence.sort_unstable();
    h.update((coherence.len() as u64).to_le_bytes());
    for (tid, tag) in coherence {
        h.update(tid.to_le_bytes());
        h.update([tag]);
    }

    h.finalize().into()
}

/// Immutable domain identity binding a [`CompiledCandidateSet`] to the exact
/// `(entry, abi, statics, batch_m, target, device)` it was compiled for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateSetDomain {
    pub entry_digest: [u8; 32],
    pub abi_digest: [u8; 32],
    pub statics_digest: [u8; 32],
    pub batch_m: u32,
    pub target_digest: [u8; 32],
    pub device_id: Option<u64>,
}

fn digest_candidate_entry(entry: &LogicalEntry) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"candidate-entry-domain-v1");
    h.update(crate::compile_cache::hash_entry_source(entry));
    h.update(crate::compile_cache::hash_repr_signature(entry));
    h.finalize().into()
}

fn digest_candidate_statics(statics: &BTreeMap<String, u64>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"candidate-statics-domain-v1");
    h.update((statics.len() as u64).to_le_bytes());
    for (name, &val) in statics {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(val.to_le_bytes());
    }
    h.finalize().into()
}

/// Internal record for one candidate in a [`CompiledCandidateSet`], binding an
/// opaque [`CandidateToken`] to the exact compiler options/policy/artifact.
#[derive(Clone, Debug)]
pub struct CompiledCandidate {
    pub summary: CandidateSummary,
    pub precision: PrecisionContract,
    pub options: ScheduleProgramOptions,
    pub lowering_ctx: LoweringContext,
    pub compiled: Arc<CompiledLogicalEntry>,
}

/// Opaque candidate set returned by [`candidates_for_logical_entry`] /
/// [`candidates_for_device`], exposing only [`CandidateMenu`] to consumers
/// while retaining the token -> artifact mapping and bound domain for
/// [`form_selected_candidate`].
#[derive(Clone, Debug)]
pub struct CompiledCandidateSet {
    domain: CandidateSetDomain,
    menu: CandidateMenu,
    by_token: HashMap<CandidateToken, CompiledCandidate>,
}

impl CompiledCandidateSet {
    pub fn domain(&self) -> &CandidateSetDomain {
        &self.domain
    }

    pub fn menu(&self) -> &CandidateMenu {
        &self.menu
    }

    pub fn candidates(&self) -> &[CandidateSummary] {
        &self.menu.candidates
    }

    pub fn fastest_admitted(&self) -> Option<&CandidateSummary> {
        self.menu.fastest_admitted()
    }

    pub fn resolve(&self, token: &CandidateToken) -> Option<&CompiledCandidate> {
        self.by_token.get(token)
    }

    /// Attach empirically measured per-observable error observations (and optional
    /// measured latency) to the candidate identified by `token`, recomputing
    /// `satisfies_contract` under `self.menu.contract` and re-applying
    /// established-only dominance pruning.
    ///
    /// By construction, accepts only [`EmpiricalErrorObservation`] and constructs
    /// only [`MeasuredErrorSummary::Measured`] — callers can never mint
    /// [`MeasuredErrorSummary::Exact`].
    ///
    /// Returns the updated `satisfies_contract` verdict for `token`.
    pub fn record_measured_errors(
        &mut self,
        token: CandidateToken,
        errors: BTreeMap<ObservableTarget, EmpiricalErrorObservation>,
        measured_cost_ns: Option<f64>,
    ) -> Result<bool, CompileBridgeError> {
        let Some(cand) = self.by_token.get_mut(&token) else {
            return Err(CompileBridgeError::UnknownCandidateToken {
                entry_name: "<candidate-set>".to_string(),
                token_id: token.id(),
            });
        };
        for (target, obs) in errors {
            if cand.summary.errors.contains_key(&target) {
                cand.summary
                    .errors
                    .insert(target, obs.into_measured_summary());
            }
        }
        if let Some(ns) = measured_cost_ns {
            if ns.is_finite() && ns >= 0.0 {
                cand.summary.cost = CandidateCost::MeasuredNs(ns);
            }
        }
        let satisfies = !cand.summary.errors.is_empty()
            && cand.summary.errors.iter().all(|(target, err)| {
                self.menu
                    .contract
                    .satisfies_error(target, &self.menu.provenance, err)
            });
        cand.summary.satisfies_contract = satisfies;

        let raw_summaries: Vec<CandidateSummary> = self
            .by_token
            .values()
            .map(|c| c.summary.clone())
            .collect();
        self.menu.candidates = CandidateMenu::prune_established_dominated(raw_summaries);
        let kept: HashSet<CandidateToken> = self.menu.candidates.iter().map(|c| c.token).collect();
        self.by_token.retain(|tok, _| kept.contains(tok));
        Ok(satisfies)
    }

    /// Verify that the declared record-port / coherence ABI digest matches the
    /// bound domain of this [`CompiledCandidateSet`], failing closed on any
    /// mismatch.
    pub fn verify_abi_digest(
        &self,
        expected_abi_digest: [u8; 32],
        entry_name: &str,
    ) -> Result<(), CompileBridgeError> {
        if expected_abi_digest != self.domain.abi_digest {
            return Err(CompileBridgeError::CandidateDomainMismatch {
                entry_name: entry_name.to_string(),
                detail: "record-port / coherence ABI declarations do not match the candidate set's bound ABI"
                    .to_string(),
            });
        }
        Ok(())
    }

    /// Verify that `(device, entry, batch_m, statics)` matches the bound domain
    /// of this [`CompiledCandidateSet`], failing closed on any mismatch.
    pub fn verify_domain_for_device(
        &self,
        device: &Arc<DeviceInner>,
        entry: &LogicalEntry,
        batch_m: u32,
        statics: &BTreeMap<String, u64>,
    ) -> Result<(), CompileBridgeError> {
        let entry_name = sanitize_entry_symbol(entry.program().family(entry.program().root()).name());
        if let Some(bound_device_id) = self.domain.device_id {
            if bound_device_id != device.device_id() {
                return Err(CompileBridgeError::CandidateDomainMismatch {
                    entry_name,
                    detail: format!(
                        "candidate set was compiled for device_id={bound_device_id}, but selection targeted device_id={}",
                        device.device_id()
                    ),
                });
            }
        }
        let actual_entry = digest_candidate_entry(entry);
        if actual_entry != self.domain.entry_digest {
            return Err(CompileBridgeError::CandidateDomainMismatch {
                entry_name,
                detail: "entry identity/signature does not match the candidate set's bound entry"
                    .to_string(),
            });
        }
        let actual_statics = digest_candidate_statics(statics);
        if actual_statics != self.domain.statics_digest {
            return Err(CompileBridgeError::CandidateDomainMismatch {
                entry_name,
                detail: "static dimension bindings do not match the candidate set's bound statics"
                    .to_string(),
            });
        }
        if batch_m != self.domain.batch_m {
            return Err(CompileBridgeError::CandidateDomainMismatch {
                entry_name,
                detail: format!(
                    "batch_m={batch_m} does not match the candidate set's bound batch_m={}",
                    self.domain.batch_m
                ),
            });
        }
        let (target, caps) = target_from_device(device, batch_m);
        let actual_target = crate::compile_cache::hash_target_isa(&target, caps);
        if actual_target != self.domain.target_digest {
            return Err(CompileBridgeError::CandidateDomainMismatch {
                entry_name,
                detail: "device target ISA/capabilities do not match the candidate set's bound target"
                    .to_string(),
            });
        }
        Ok(())
    }
}

/// Enumerate artifact-bound precision candidates for a checked [`LogicalEntry`],
/// returning an opaque [`CompiledCandidateSet`] whose [`CandidateMenu`] has
/// **established-only dominance pruning** applied.
///
/// Only the semantically proven `Exact` candidate receives
/// [`MeasuredErrorSummary::Exact`]; all lossy candidates start as
/// [`MeasuredErrorSummary::Unmeasured`] until backed by empirical measurement
/// via [`CompiledCandidateSet::record_measured_errors`]. Unmeasured candidates
/// are NEVER pruned on heuristic estimates and NEVER satisfy finite precision
/// contracts; consumers inspect `set.menu()` and pass a qualified
/// [`CandidateToken`] back to [`form_selected_candidate`].
#[allow(clippy::too_many_arguments)]
pub fn candidates_for_logical_entry(
    entry: &LogicalEntry,
    contract: &PrecisionContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
) -> Result<CompiledCandidateSet, CompileBridgeError> {
    candidates_for_logical_entry_inner(
        entry,
        contract,
        target,
        caps,
        options,
        lowering_ctx,
        statics,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn candidates_for_logical_entry_inner(
    entry: &LogicalEntry,
    contract: &PrecisionContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
    tc_tflops_s8: Option<f64>,
    s8_coop_mat_saturating: bool,
) -> Result<CompiledCandidateSet, CompileBridgeError> {
    let provenance = derive_entry_provenance(entry);
    let targets = entry_observable_targets(entry);
    let tensor_traffic: Option<HashMap<TensorId, (u64, u64)>> =
        try_lift_entry_with_statics(entry, AdmitContract::from(contract), statics)
            .ok()
            .and_then(|prog| seismic_schedule::compute_tensor_traffic(&prog, &[], &[]).ok())
            .map(|traffic| {
                traffic
                    .into_iter()
                    .map(|t| (t.tensor, (t.read_bytes, t.write_bytes)))
                    .collect()
            });

    // Candidate specifications: Exact (semantically proven) plus unmeasured lossy forms.
    struct CandidateSpec {
        label: &'static str,
        precision: PrecisionContract,
        quant_accum: seismic_codegen::lower::QuantAccumulationAdmission,
        admit_i8: bool,
        error_kind: MeasuredErrorSummary,
    }

    let specs = [
        CandidateSpec {
            label: "exact",
            precision: PrecisionContract::Exact,
            quant_accum: seismic_codegen::lower::QuantAccumulationAdmission::WideF32,
            admit_i8: false,
            error_kind: MeasuredErrorSummary::Exact,
        },
        CandidateSpec {
            label: "standard-wide-f32",
            precision: PrecisionContract::default_fidelity_margin(),
            quant_accum: seismic_codegen::lower::QuantAccumulationAdmission::WideF32,
            admit_i8: false,
            error_kind: MeasuredErrorSummary::Unmeasured,
        },
        CandidateSpec {
            label: "standard-quant-act-i8",
            precision: PrecisionContract::default_fidelity_margin(),
            quant_accum: seismic_codegen::lower::QuantAccumulationAdmission::QuantizedActI8,
            admit_i8: true,
            error_kind: MeasuredErrorSummary::Unmeasured,
        },
    ];

    let effective_physics = options.physics;

    // Under `PrecisionContract::Exact`, only the semantically exact candidate
    // can ever satisfy the contract; skip compiling lossy profiles altogether.
    let active_specs: &[CandidateSpec] = if matches!(contract, PrecisionContract::Exact) {
        &specs[..1]
    } else {
        &specs[..]
    };

    let mut by_digest: HashMap<[u8; 32], CompiledCandidate> = HashMap::new();
    let mut order_digests: Vec<[u8; 32]> = Vec::new();
    let mut first_err: Option<CompileBridgeError> = None;

    for (idx, spec) in active_specs.iter().enumerate() {
        let cand_options = options
            .clone()
            .with_precision(spec.precision.clone())
            .with_admit_quantized_act_i8(spec.admit_i8);
        let mut cand_ctx = lowering_ctx.clone();
        cand_ctx.policy = cand_ctx
            .policy
            .with_precision(spec.precision.clone())
            .with_quant_accum_admission(spec.quant_accum);

        let compiled = match FourLayerCompileCache::global()
            .compile_logical_entry_with_statics_and_vk_sat(
                entry,
                AdmitContract::from(&spec.precision),
                target,
                caps,
                &cand_options,
                &cand_ctx,
                statics,
                s8_coop_mat_saturating,
            ) {
            Ok(c) => c,
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
                continue;
            }
        };

        let digest = digest_compiled_entry(&compiled, &cand_ctx.abi);
        if by_digest.contains_key(&digest) {
            // Identical compiled artifact already recorded (with stronger proof,
            // since `exact` is compiled first); deduplicate cleanly.
            continue;
        }

        let mut errors = BTreeMap::new();
        for t in &targets {
            errors.insert(t.clone(), spec.error_kind);
        }
        let satisfies_contract = !targets.is_empty()
            && targets
                .iter()
                .all(|t| contract.satisfies_error(t, &provenance, &spec.error_kind));

        let workspace_bytes = compiled.global_workspace_bytes(statics);
        let dynamic_smem_bytes = compiled.max_dynamic_smem_bytes();
        let cost = match estimate_roofline_ns(
            &compiled,
            &effective_physics,
            tc_tflops_s8,
            tensor_traffic.as_ref(),
            statics,
        ) {
            Some(ns) => CandidateCost::RooflineProxyNs(ns),
            None => CandidateCost::Unknown,
        };
        let token = CandidateToken::new(idx as u64, digest);
        let summary = CandidateSummary {
            token,
            label: spec.label.to_string(),
            errors,
            cost,
            workspace_bytes,
            dynamic_smem_bytes,
            satisfies_contract,
        };
        order_digests.push(digest);
        by_digest.insert(
            digest,
            CompiledCandidate {
                summary,
                precision: spec.precision.clone(),
                options: cand_options,
                lowering_ctx: cand_ctx,
                compiled,
            },
        );
    }

    if by_digest.is_empty() {
        return Err(first_err.unwrap_or_else(|| CompileBridgeError::EmptyStepGraph {
            entry_name: sanitize_entry_symbol(entry.program().family(entry.program().root()).name()),
        }));
    }

    let raw_summaries: Vec<CandidateSummary> = order_digests
        .iter()
        .filter_map(|d| by_digest.get(d).map(|c| c.summary.clone()))
        .collect();
    let menu = CandidateMenu::new(contract.clone(), provenance, raw_summaries);
    let kept_tokens: HashSet<CandidateToken> = menu.candidates.iter().map(|c| c.token).collect();
    let mut by_token = HashMap::with_capacity(kept_tokens.len());
    for (_, cand) in by_digest {
        if kept_tokens.contains(&cand.summary.token) {
            by_token.insert(cand.summary.token, cand);
        }
    }

    let domain = CandidateSetDomain {
        entry_digest: digest_candidate_entry(entry),
        abi_digest: digest_candidate_abi(&lowering_ctx.abi),
        statics_digest: digest_candidate_statics(statics),
        batch_m: caps.batch_m,
        target_digest: crate::compile_cache::hash_target_isa(target, caps),
        device_id: None,
    };

    Ok(CompiledCandidateSet {
        domain,
        menu,
        by_token,
    })
}

/// Device-scoped variant of [`candidates_for_logical_entry`].
#[allow(clippy::too_many_arguments)]
pub fn candidates_for_device(
    device: &Arc<DeviceInner>,
    entry: &LogicalEntry,
    contract: &PrecisionContract,
    batch_m: u32,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
) -> Result<CompiledCandidateSet, CompileBridgeError> {
    let (target, caps) = target_from_device(device, batch_m);
    let effective_options = enrich_options_for_device(options, device);
    let s8_coop_mat_saturating = vulkan_device_s8_coop_mat_saturating(device);
    let mut set = candidates_for_logical_entry_inner(
        entry,
        contract,
        &target,
        caps,
        &effective_options,
        lowering_ctx,
        statics,
        device.hardware_profile().tc_tflops_s8,
        s8_coop_mat_saturating,
    )?;
    set.domain.device_id = Some(device.device_id());
    Ok(set)
}

/// Form the exact retained executable artifact identified by an opaque
/// [`CandidateToken`] from a [`CompiledCandidateSet`] through `device`'s
/// [`ProgramFormer`] without recompiling.
///
/// Fails closed if:
/// - `token` does not belong to `candidates` ([`CompileBridgeError::UnknownCandidateToken`]),
/// - `(device, entry, batch_m, statics)` does not match `candidates`'s bound domain
///   ([`CompileBridgeError::CandidateDomainMismatch`]), or
/// - the selected candidate does not satisfy the precision contract
///   ([`CompileBridgeError::CandidateContractUnsatisfied`]).
pub fn form_selected_candidate(
    device: &Arc<DeviceInner>,
    entry: &LogicalEntry,
    candidates: &CompiledCandidateSet,
    token: CandidateToken,
    batch_m: u32,
    statics: &BTreeMap<String, u64>,
) -> Result<FormedCompiledLogicalEntry, CompileBridgeError> {
    let entry_name = sanitize_entry_symbol(entry.program().family(entry.program().root()).name());
    candidates.verify_domain_for_device(device, entry, batch_m, statics)?;
    let Some(selected) = candidates.resolve(&token) else {
        return Err(CompileBridgeError::UnknownCandidateToken {
            entry_name,
            token_id: token.id(),
        });
    };
    candidates.verify_abi_digest(digest_candidate_abi(&selected.lowering_ctx.abi), &entry_name)?;
    if !selected.summary.satisfies_contract {
        return Err(CompileBridgeError::CandidateContractUnsatisfied {
            entry_name,
            token_id: token.id(),
            label: selected.summary.label.clone(),
        });
    }
    form_retained_compiled_entry(device, selected.compiled.clone())
}

struct UniqueCompileTask<'a> {
    entry: &'a LogicalEntry,
    admit: AdmitContract,
    target: &'a TargetContext,
    caps: TargetCapabilities,
    options: &'a ScheduleProgramOptions,
    lowering_ctx: &'a LoweringContext,
}

fn dedup_compile_requests<'a>(
    requests: &[CompileEntryRequest<'a>],
) -> Result<(Vec<UniqueCompileTask<'a>>, Vec<usize>), CompileBridgeError> {
    let mut unique_indices: HashMap<FourLayerCacheKey, usize> = HashMap::new();
    let mut unique_tasks: Vec<UniqueCompileTask<'a>> = Vec::new();
    let mut request_to_unique: Vec<usize> = Vec::with_capacity(requests.len());

    for req in requests {
        let maybe_key = FourLayerCacheKey::try_from_inputs(
            req.entry,
            req.admit,
            req.target,
            req.caps,
            req.options,
            req.lowering_ctx,
        );
        if let Some(key) = maybe_key {
            if let Some(&u_idx) = unique_indices.get(&key) {
                request_to_unique.push(u_idx);
                continue;
            }
            let u_idx = unique_tasks.len();
            unique_indices.insert(key, u_idx);
            unique_tasks.push(UniqueCompileTask {
                entry: req.entry,
                admit: req.admit,
                target: req.target,
                caps: req.caps,
                options: req.options,
                lowering_ctx: req.lowering_ctx,
            });
            request_to_unique.push(u_idx);
        } else {
            let u_idx = unique_tasks.len();
            unique_tasks.push(UniqueCompileTask {
                entry: req.entry,
                admit: req.admit,
                target: req.target,
                caps: req.caps,
                options: req.options,
                lowering_ctx: req.lowering_ctx,
            });
            request_to_unique.push(u_idx);
        }
    }

    Ok((unique_tasks, request_to_unique))
}

/// Deduplicate and compile a batch of [`CompileEntryRequest`]s in parallel
/// across available CPU cores via `seismic-threads`, returning results in
/// exact input order with zero shared mutable state races.
///
/// Identical [`FourLayerCacheKey`]s within the batch compile **once** and share
/// the exact compiled artifact across all matching requests.
pub fn compile_logical_entries_parallel(
    cache: &FourLayerCompileCache,
    requests: &[CompileEntryRequest<'_>],
) -> Result<Vec<CompiledLogicalEntry>, CompileBridgeError> {
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    let (unique_tasks, request_to_unique) = dedup_compile_requests(requests)?;
    let compiled_unique: Vec<Arc<CompiledLogicalEntry>> =
        seismic_threads::pool::par_for_results(&unique_tasks, |task| {
            cache.compile_logical_entry(
                task.entry,
                task.admit,
                task.target,
                task.caps,
                task.options,
                task.lowering_ctx,
            )
        })?;
    Ok(request_to_unique
        .into_iter()
        .map(|u_idx| (*compiled_unique[u_idx]).clone())
        .collect())
}

/// Deduplicate and compile/load a batch of persistent
/// [`CompiledEntryCacheRecord`]s in parallel across available CPU cores via
/// `seismic-threads`, returning results in exact input order.
///
/// Warm hits in either Tier 1 (in-memory) or Tier 2 (persistent
/// [`ArtifactStore`](crate::artifacts::ArtifactStore)) skip 100% of Layers 1–4.
pub fn compile_logical_entries_records_parallel(
    cache: &FourLayerCompileCache,
    requests: &[CompileEntryRequest<'_>],
) -> Result<Vec<CompiledEntryCacheRecord>, CompileBridgeError> {
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    let (unique_tasks, request_to_unique) = dedup_compile_requests(requests)?;
    let compiled_unique: Vec<CompiledEntryCacheRecord> =
        seismic_threads::pool::par_for_results(&unique_tasks, |task| {
            cache.compile_logical_entry_record(
                task.entry,
                task.admit,
                task.target,
                task.caps,
                task.options,
                task.lowering_ctx,
            )
        })?;
    Ok(request_to_unique
        .into_iter()
        .map(|u_idx| compiled_unique[u_idx].clone())
        .collect())
}

/// Compile and form a batch of [`LogicalEntry`]s on `device` in parallel across
/// available CPU cores via `seismic-threads`, returning results in exact input
/// order.
pub fn form_compiled_logical_entries_parallel(
    device: &Arc<DeviceInner>,
    requests: &[FormEntryRequest<'_>],
) -> Result<Vec<FormedCompiledLogicalEntry>, CompileBridgeError> {
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    seismic_threads::pool::par_for_results(requests, |req| {
        form_compiled_logical_entry(
            device,
            req.entry,
            req.admit,
            req.batch_m,
            req.options,
            req.lowering_ctx,
        )
    })
}

/// Pure uncached 4-layer compilation pipeline:
///
/// `lift_entry` -> `schedule_program_with_options` -> `lower_scheduled_kernel` -> [`ProgramSource`].
///
/// Multi-kernel [`StepGraph`]s lower their independent kernels in parallel
/// across CPU cores via `seismic-threads` with deterministic output ordering.
pub fn compile_logical_entry_uncached(
    entry: &LogicalEntry,
    admit: AdmitContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
) -> Result<CompiledLogicalEntry, CompileBridgeError> {
    compile_logical_entry_uncached_with_statics(
        entry,
        admit,
        target,
        caps,
        options,
        lowering_ctx,
        &BTreeMap::new(),
    )
}

/// Pure uncached 4-layer compilation pipeline with specialized static dimension
/// bindings (`NativeSpecialization::statics()`).
pub fn compile_logical_entry_uncached_with_statics(
    entry: &LogicalEntry,
    admit: AdmitContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
) -> Result<CompiledLogicalEntry, CompileBridgeError> {
    compile_logical_entry_uncached_inner(
        entry,
        admit,
        target,
        caps,
        options,
        lowering_ctx,
        statics,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compile_logical_entry_uncached_with_statics_and_vk_sat(
    entry: &LogicalEntry,
    admit: AdmitContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
    s8_coop_mat_saturating: bool,
) -> Result<CompiledLogicalEntry, CompileBridgeError> {
    compile_logical_entry_uncached_inner(
        entry,
        admit,
        target,
        caps,
        options,
        lowering_ctx,
        statics,
        s8_coop_mat_saturating,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_logical_entry_uncached_inner(
    entry: &LogicalEntry,
    admit: AdmitContract,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    lowering_ctx: &LoweringContext,
    statics: &BTreeMap<String, u64>,
    s8_coop_mat_saturating: bool,
) -> Result<CompiledLogicalEntry, CompileBridgeError> {
    let effective_precision = if admit == AdmitContract::Exact
        || options.precision.is_exact()
        || lowering_ctx.policy.precision.is_exact()
    {
        PrecisionContract::Exact
    } else {
        options.precision.clone()
    };
    let effective_admit = AdmitContract::from(&effective_precision);
    let resolved_policy = lowering_ctx.policy.clone().resolve_for_precision(
        effective_precision.clone(),
        caps.backend,
        target.supports_in_dispatch_host_poll,
    );

    let raw_name = entry.program().family(entry.program().root()).name();
    let entry_name = sanitize_entry_symbol(raw_name);

    // Layer 1: Mechanical semantic lifting (`LogicalEntry` -> `LoopProgram`).
    let mut program = try_lift_entry_with_statics(entry, effective_admit, statics).map_err(|err| {
        CompileBridgeError::AbiMismatch {
            entry_name: entry_name.clone(),
            detail: err.to_string(),
        }
    })?;

    // Finalize memory coherence (record_param_names, record_result_ordinals,
    // caller-supplied record_port_tensors, explicit tensor_coherence,
    // awaited_tensors, and static system-scope sync tensors) onto the lifted
    // `LoopProgram` tensor views BEFORE Layer 3 scheduling so scheduler
    // (`TilePipelineSpec` SMEM budgeting) and codegen share ONE single
    // coherence authority (EP1–EP3).
    finalize_program_coherence_pre_schedule(entry, &mut program, lowering_ctx);

    // Layer 2 & 3: Operand recipe derivation + automatic schedule search.
    let mut effective_options = options.clone();
    effective_options.precision = resolved_policy.precision.clone();
    let entry_provenance = derive_entry_provenance(entry);
    let entry_targets = entry_observable_targets(entry);
    effective_options.admit_quantized_act_i8 = resolve_admit_quantized_act_i8(
        target,
        caps,
        &resolved_policy,
        effective_admit,
        &entry_targets,
        &entry_provenance,
    );
    let artifact = Arc::new(schedule_program_with_options(
        &program,
        target,
        caps,
        &effective_options,
    )?);

    // Preserve every non-kernel protocol node in exact StepGraph order.
    let protocol_steps = extract_protocol_steps(artifact.step_graph());

    // Collect every scheduled kernel launch and any indirect command tensors in
    // StepGraph order.
    let mut kernels: Vec<&ScheduledKernel> = Vec::new();
    let mut indirect_command_tensors: HashSet<TensorId> = HashSet::new();
    for node in artifact.step_graph().nodes() {
        if let StepNode::Kernel(kernel) = node {
            if let DispatchGrid::Indirect { command_tensor, .. } = kernel.grid() {
                indirect_command_tensors.insert(*command_tensor);
            }
            kernels.push(kernel);
        }
    }

    if kernels.is_empty() {
        return Err(CompileBridgeError::EmptyStepGraph { entry_name });
    }

    // Populate source statements, tensor metadata, and the exact
    // `seismic-runtime` ABI mapping (buffer ordinals, extent word offsets,
    // scalar parameter word offsets, and `DagScratchPlan`-owned workspace +
    // per-launch `LaunchScratchLayout`s) from `entry` + `program` + `artifact`,
    // while preserving any caller-supplied overrides in `lowering_ctx`.
    let mut effective_ctx = lowering_ctx.clone().with_program(&program);
    effective_ctx.policy = resolved_policy;
    let abi_layout = populate_abi_lowering_context(
        &entry_name,
        entry,
        &program,
        &artifact,
        &kernels,
        &indirect_command_tensors,
        &mut effective_ctx,
    )?;

    // Resolve every kernel launch's finalized DispatchGrid (owned by
    // `seismic-schedule`) into a typed NativeLaunchDispatch (preserving
    // DispatchGrid::Indirect cleanly).
    let mut launch_dispatches = Vec::with_capacity(kernels.len());
    for kernel in &kernels {
        launch_dispatches.push(resolve_dispatch_grid(
            &entry_name,
            kernel.grid(),
            &abi_layout.extent_nat_exprs,
            &abi_layout.param_nat_exprs,
            &abi_layout.tensor_param_names,
            &abi_layout.scratch_tensor_names,
        )?);
    }

    // Layer 4: Floor-ISA codegen for every kernel launch, binding each launch's
    // exact executable `LaunchScratchLayout` derived from `DagScratchPlan` and
    // `ProgramScratchWorkspacePlan`.
    // `LoweringContext` is `Sync`, so parallel workers share `&effective_ctx`
    // directly with zero context cloning and zero mutex wrapping.
    let codegen_floor = BackendCodegenFloor::from_target_and_caps(target, &caps, s8_coop_mat_saturating);
    let (lowered, launch_dynamic_smem_bytes, origin_aligned_16b_ordinals, cpu_c_sources) =
        if kernels.len() == 1 {
            let direct_abi = DirectLaunchAbi {
                buffer_count: abi_layout.bound_buffers,
                word_count: abi_layout.word_count,
            };
            let out = lower_kernel_to_source(
                caps.backend,
                codegen_floor,
                kernels[0],
                &effective_ctx,
                abi_layout.launch_scratch_layouts.first(),
                direct_abi,
                &entry_name,
                &entry_name,
                0,
            )?;
            let mut ordinals: Vec<usize> = out
                .used_origin_aligned_16b
                .iter()
                .filter_map(|tid| abi_layout.external_schema_buffer_ordinals.get(tid).copied())
                .collect();
            ordinals.sort_unstable();
            ordinals.dedup();
            let cpu_c_sources = out.cpu_c_source.into_iter().collect();
            (
                vec![(out.source, out.spirv_words)],
                vec![out.dynamic_smem_bytes],
                ordinals,
                cpu_c_sources,
            )
        } else {
            struct KernelLowerTask<'a> {
                kernel_index: usize,
                kernel: &'a ScheduledKernel,
                symbol: String,
            }
            let tasks: Vec<KernelLowerTask<'_>> = kernels
                .iter()
                .enumerate()
                .map(|(kernel_index, &kernel)| {
                    let symbol = if kernel_index == 0 {
                        entry_name.clone()
                    } else {
                        format!("{entry_name}_k{kernel_index}")
                    };
                    KernelLowerTask {
                        kernel_index,
                        kernel,
                        symbol,
                    }
                })
                .collect();

            let direct_abi = DirectLaunchAbi {
                buffer_count: abi_layout.bound_buffers,
                word_count: abi_layout.word_count,
            };
            let per_kernel: Vec<LoweredKernelSource> =
                seismic_threads::pool::par_for_results(&tasks, |task| {
                    lower_kernel_to_source(
                        caps.backend,
                        codegen_floor,
                        task.kernel,
                        &effective_ctx,
                        abi_layout.launch_scratch_layouts.get(task.kernel_index),
                        direct_abi,
                        &task.symbol,
                        &entry_name,
                        task.kernel_index,
                    )
                })?;

            let mut lowered = Vec::with_capacity(per_kernel.len());
            let mut dynamic_smem = Vec::with_capacity(per_kernel.len());
            let mut ordinals = Vec::new();
            let mut cpu_c_sources = Vec::new();
            for out in per_kernel {
                lowered.push((out.source, out.spirv_words));
                dynamic_smem.push(out.dynamic_smem_bytes);
                if let Some(cpu_c_source) = out.cpu_c_source {
                    cpu_c_sources.push(cpu_c_source);
                }
                for tid in out.used_origin_aligned_16b {
                    if let Some(&ord) = abi_layout.external_schema_buffer_ordinals.get(&tid) {
                        ordinals.push(ord);
                    }
                }
            }
            ordinals.sort_unstable();
            ordinals.dedup();
            (lowered, dynamic_smem, ordinals, cpu_c_sources)
        };

    let mut iter = lowered.into_iter();
    let (source, spirv_words) = iter
        .next()
        .expect("non-empty kernels verified above");
    let extra_sources = iter.map(|(src, _)| src).collect();

    let mut contiguous_layout_ordinals: Vec<usize> = artifact
        .bind_requirements()
        .iter()
        .filter(|r| r.requirement == seismic_operand::BindRequirement::ContiguousLayout)
        .filter_map(|r| abi_layout.external_schema_buffer_ordinals.get(&r.tensor).copied())
        .collect();
    contiguous_layout_ordinals.sort_unstable();
    contiguous_layout_ordinals.dedup();

    // Fail-closed invariant (EP3): on backends where the runtime skips boundary
    // `PendingPark` because waits live inside kernels (`supports_in_dispatch_host_poll`),
    // every non-empty `StorageAccess::Awaited` entry MUST lower at least one wait
    // (`ProtocolNode`, inline `AwaitSlot`, or explicit `HostWait`), AND every
    // `LoadAcquireU64` on an awaited slot tensor MUST be dominated by an earlier
    // wait targeting that exact tensor (respecting step order and structured `If`
    // branch intersection — never unioning waits across untaken branches or
    // post-dominating statements).
    if artifact.target().supports_in_dispatch_host_poll {
        let _protocol_plan = lower_step_graph_protocol_plan(&entry_name, &artifact)?;
        let nonempty_awaited: HashSet<TensorId> = program
            .tensors
            .iter()
            .filter(|t| {
                matches!(t.view.access, seismic_loop_ir::StorageAccess::Awaited)
                    && !t
                        .view
                        .extents
                        .iter()
                        .any(|ext| matches!(ext.simplify(), seismic_loop_ir::SymExpr::Const(0)))
            })
            .map(|t| t.id)
            .collect();
        if !nonempty_awaited.is_empty() {
            let has_any_wait = artifact.step_graph().nodes().iter().any(|node| match node {
                StepNode::HostWait(_) | StepNode::AwaitPages(_) => true,
                StepNode::Kernel(kernel) => {
                    kernel.in_dispatch_wait().is_some() || kernel.has_inline_await_slot()
                }
                StepNode::HostPublish(_) | StepNode::RequestPages(_) => false,
            });
            if !has_any_wait {
                return Err(CompileBridgeError::AbiMismatch {
                    entry_name,
                    detail: "entry has non-empty `&await` port on an in-dispatch polling target \
                             but lowered neither a ProtocolNode nor an inline `await_slot` wait"
                        .to_string(),
                });
            }
            if let Some(tid) = find_uncovered_awaited_load_acquire(
                &program,
                artifact.step_graph(),
                &nonempty_awaited,
            ) {
                return Err(CompileBridgeError::AbiMismatch {
                    entry_name,
                    detail: format!(
                        "entry acquires `&await` tensor {tid:?} via `load_acquire_u64` on an \
                         in-dispatch polling target without a dominating ProtocolNode, HostWait, \
                         or inline `await_slot` targeting that tensor"
                    ),
                });
            }
        }
    }

    let mut decoded_weight_fits_f16_ordinals: Vec<usize> = artifact
        .bind_requirements()
        .iter()
        .filter(|r| r.requirement == seismic_operand::BindRequirement::DecodedWeightFitsF16)
        .filter_map(|r| abi_layout.external_schema_buffer_ordinals.get(&r.tensor).copied())
        .collect();
    decoded_weight_fits_f16_ordinals.sort_unstable();
    decoded_weight_fits_f16_ordinals.dedup();

    // Owner 2 (Runtime Bind): emit mandatory `RingSlotLayout` requirements for
    // every `RingSlotRef` in `program`, every `BindRequirement::RingSlotLayout`
    // on `artifact`, and every `PortBinding::Awaited` external tensor parameter.
    let ring_slot_layout_requirements = collect_ring_slot_bind_requirements(
        entry,
        &program,
        &artifact,
        &abi_layout.external_schema_buffer_ordinals,
    );

    Ok(CompiledLogicalEntry {
        artifact,
        source,
        extra_sources,
        spirv_words,
        entry_name,
        launch_dispatches,
        protocol_steps,
        extent_nat_exprs: abi_layout.extent_nat_exprs,
        param_nat_exprs: abi_layout.param_nat_exprs,
        scratch_buffers: abi_layout.scratch_buffers,
        launch_scratch_layouts: abi_layout.launch_scratch_layouts,
        launch_dynamic_smem_bytes,
        origin_aligned_16b_ordinals,
        contiguous_layout_ordinals,
        decoded_weight_fits_f16_ordinals,
        ring_slot_layout_requirements,
        cpu_c_sources,
    })
}

fn collect_ring_slot_bind_requirements(
    entry: &LogicalEntry,
    program: &seismic_loop_ir::LoopProgram,
    artifact: &CompiledArtifact,
    external_schema_buffer_ordinals: &HashMap<TensorId, usize>,
) -> Vec<RingSlotBindRequirement> {
    fn merge(
        map: &mut std::collections::BTreeMap<usize, RingSlotBindRequirement>,
        ordinal: usize,
        align_bytes: u32,
        contiguous: bool,
        min_bytes: u64,
    ) {
        map.entry(ordinal)
            .and_modify(|cur| {
                cur.align_bytes = cur.align_bytes.max(align_bytes);
                cur.contiguous |= contiguous;
                cur.min_bytes = cur.min_bytes.max(min_bytes);
            })
            .or_insert(RingSlotBindRequirement {
                ordinal,
                align_bytes,
                contiguous,
                min_bytes,
            });
    }

    fn walk_block(
        block: &seismic_loop_ir::Block,
        external_schema_buffer_ordinals: &HashMap<TensorId, usize>,
        map: &mut std::collections::BTreeMap<usize, RingSlotBindRequirement>,
    ) {
        for (_, stmt) in &block.stmts {
            match stmt {
                seismic_loop_ir::Stmt::Atomic {
                    slot_view:
                        Some(seismic_loop_ir::SlotViewBound::Contiguous {
                            ring_slot: Some(r),
                            ..
                        }),
                    ..
                } => {
                    if let Some(&ord) = external_schema_buffer_ordinals.get(&r.tensor) {
                        merge(
                            map,
                            ord,
                            r.origin_align_bytes.max(8),
                            true,
                            r.min_bytes.max(u64::from(r.record_bytes)),
                        );
                    }
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk_block(then_block, external_schema_buffer_ordinals, map);
                    walk_block(else_block, external_schema_buffer_ordinals, map);
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    walk_block(body, external_schema_buffer_ordinals, map);
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    walk_block(cond_block, external_schema_buffer_ordinals, map);
                    walk_block(body, external_schema_buffer_ordinals, map);
                }
                _ => {}
            }
        }
    }

    let mut by_ord = std::collections::BTreeMap::new();
    for req in artifact.bind_requirements() {
        if let seismic_operand::BindRequirement::RingSlotLayout {
            align_bytes,
            contiguous,
            min_bytes,
        } = req.requirement
        {
            if let Some(&ord) = external_schema_buffer_ordinals.get(&req.tensor) {
                merge(&mut by_ord, ord, align_bytes.max(8), contiguous, min_bytes);
            }
        }
    }
    walk_block(&program.body, external_schema_buffer_ordinals, &mut by_ord);
    let mut schema_buf_ord = 0usize;
    for param in entry.schema().parameters() {
        if matches!(param.kind, seismic_lang::entry::ParameterKind::Tensor { .. }) {
            if param.binding == seismic_lang::entry::PortBinding::Awaited {
                merge(&mut by_ord, schema_buf_ord, 8, true, 0);
            }
            schema_buf_ord += 1;
        }
    }
    by_ord.into_values().collect()
}

/// Flow-sensitive dominance/order wait-coverage check for in-dispatch polling targets.
///
/// Walks `step_graph` in execution order and tracks the set of `&await` tensors
/// guaranteed to have been waited on along EVERY execution path reaching the
/// current point:
/// - `StepNode::HostWait` / `StepNode::AwaitPages` / `kernel.in_dispatch_wait()`
///   cover their `slot_tensor` for the kernel body (if any) and all subsequent steps.
/// - Inside a kernel, inline `AtomicOp::AwaitSlot` covers its `tensor` ONLY for
///   statements it dominates (later statements in the same block, and after an
///   `If` only when waited on in BOTH `then_block` and `else_block`).
/// - Any `AtomicOp::LoadAcquireU64` on a `nonempty_awaited` tensor not already
///   covered at that program point is returned as the lowest-id uncovered tensor.
fn find_uncovered_awaited_load_acquire(
    program: &seismic_loop_ir::LoopProgram,
    step_graph: &seismic_schedule::StepGraph,
    nonempty_awaited: &HashSet<TensorId>,
) -> Option<TensorId> {
    fn index_stmts<'a>(
        block: &'a seismic_loop_ir::Block,
        out: &mut HashMap<seismic_loop_ir::StmtId, &'a seismic_loop_ir::Stmt>,
    ) {
        for (sid, stmt) in &block.stmts {
            out.insert(*sid, stmt);
            match stmt {
                seismic_loop_ir::Stmt::For { body, .. } => index_stmts(body, out),
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    index_stmts(cond_block, out);
                    index_stmts(body, out);
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    index_stmts(then_block, out);
                    index_stmts(else_block, out);
                }
                _ => {}
            }
        }
    }

    fn collect_nested_sids(
        stmt: &seismic_loop_ir::Stmt,
        out: &mut HashSet<seismic_loop_ir::StmtId>,
    ) {
        fn walk_b(b: &seismic_loop_ir::Block, out: &mut HashSet<seismic_loop_ir::StmtId>) {
            for (sid, s) in &b.stmts {
                out.insert(*sid);
                collect_nested_sids(s, out);
            }
        }
        match stmt {
            seismic_loop_ir::Stmt::For { body, .. } => walk_b(body, out),
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                walk_b(cond_block, out);
                walk_b(body, out);
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                walk_b(then_block, out);
                walk_b(else_block, out);
            }
            _ => {}
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PhysicalAllocGroup {
        /// Private compiler-allocated scratch tensor (provably disjoint from
        /// all external tensors and all other scratch tensors).
        PrivateScratch(TensorId),
        /// External tensor parameter/result (distinct external `TensorId`s may
        /// alias overlapping physical ranges at runtime).
        External,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum WaitOutcome {
        /// Wait succeeded (`SLOT_ANSWER == q` / `on_success`).
        Success,
        /// Wait terminated via cancel or timeout (`on_failure` / `await_slot == false`).
        Settled,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct CoveredProtocolSlot {
        tensor: TensorId,
        stamp_expr: seismic_loop_ir::PureExpr,
        slot_layout: seismic_schedule::SlotRingLayout,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct CoveredProtocolFact {
        slot: CoveredProtocolSlot,
        issue_epoch: u64,
        outcome: WaitOutcome,
        origin_node: Option<usize>,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct CoveredInlineFact {
        tensor: TensorId,
        indices: Vec<seismic_loop_ir::PureExpr>,
        issue_epoch: u64,
        outcome: WaitOutcome,
        origin_node: Option<usize>,
    }

    #[derive(Clone, Debug)]
    enum PubTarget {
        Protocol {
            tensor: TensorId,
            stamp_expr: seismic_loop_ir::PureExpr,
            slot_layout: seismic_schedule::SlotRingLayout,
        },
        InlineStore {
            tensor: TensorId,
            indices: Vec<seismic_loop_ir::PureExpr>,
        },
    }

    struct WaitCheckCtx<'a> {
        tensor_elem_bytes: HashMap<TensorId, i64>,
        tensor_alloc_group: HashMap<TensorId, PhysicalAllocGroup>,
        val_defs: HashMap<ValId, &'a seismic_loop_ir::PureExpr>,
        rem_bindings: HashMap<
            ValId,
            (
                seismic_lang::types::DType,
                &'a seismic_loop_ir::PureExpr,
                &'a seismic_loop_ir::PureExpr,
            ),
        >,
    }

    impl<'a> WaitCheckCtx<'a> {
        fn alloc_group(&self, tensor: TensorId) -> PhysicalAllocGroup {
            self.tensor_alloc_group
                .get(&tensor)
                .copied()
                .unwrap_or(PhysicalAllocGroup::External)
        }
    }

    fn collect_val_defs<'a>(
        block: &'a seismic_loop_ir::Block,
        out: &mut HashMap<ValId, &'a seismic_loop_ir::PureExpr>,
    ) {
        for (_, stmt) in &block.stmts {
            match stmt {
                seismic_loop_ir::Stmt::Let { dst, expr, .. } => {
                    out.insert(*dst, expr);
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_val_defs(then_block, out);
                    collect_val_defs(else_block, out);
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    collect_val_defs(body, out);
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_val_defs(cond_block, out);
                    collect_val_defs(body, out);
                }
                _ => {}
            }
        }
    }

    fn resolve_pure_expr<'a>(
        mut expr: &'a seismic_loop_ir::PureExpr,
        val_defs: &HashMap<ValId, &'a seismic_loop_ir::PureExpr>,
    ) -> &'a seismic_loop_ir::PureExpr {
        for _ in 0..8 {
            if let seismic_loop_ir::PureExpr::Val(v) = expr {
                if let Some(&def) = val_defs.get(v) {
                    expr = def;
                    continue;
                }
            }
            break;
        }
        expr
    }

    fn pure_exprs_match(
        a: &seismic_loop_ir::PureExpr,
        b: &seismic_loop_ir::PureExpr,
        val_defs: &HashMap<ValId, &seismic_loop_ir::PureExpr>,
    ) -> bool {
        if a == b {
            return true;
        }
        let ra = resolve_pure_expr(a, val_defs);
        let rb = resolve_pure_expr(b, val_defs);
        if ra == rb {
            return true;
        }
        if let (Some(ca), Some(cb)) = (pure_expr_const_i64(ra), pure_expr_const_i64(rb)) {
            return ca == cb;
        }
        false
    }

    fn collect_rem_bindings<'a>(
        block: &'a seismic_loop_ir::Block,
        out: &mut HashMap<
            ValId,
            (
                seismic_lang::types::DType,
                &'a seismic_loop_ir::PureExpr,
                &'a seismic_loop_ir::PureExpr,
            ),
        >,
    ) {
        for (_, stmt) in &block.stmts {
            match stmt {
                seismic_loop_ir::Stmt::DivRem {
                    dst,
                    dtype,
                    is_rem: true,
                    lhs,
                    rhs,
                    ..
                } => {
                    out.insert(*dst, (*dtype, lhs, rhs));
                }
                seismic_loop_ir::Stmt::For { body, .. } => collect_rem_bindings(body, out),
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_rem_bindings(cond_block, out);
                    collect_rem_bindings(body, out);
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_rem_bindings(then_block, out);
                    collect_rem_bindings(else_block, out);
                }
                _ => {}
            }
        }
    }

    enum IntConst {
        I32(i32),
        U32(u32),
        U64(u64),
    }

    fn eval_pure_int_const(expr: &seismic_loop_ir::PureExpr) -> Option<IntConst> {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        match expr {
            seismic_loop_ir::PureExpr::Const(c) => match *c {
                ReferenceScalar::I32(v) => Some(IntConst::I32(v)),
                ReferenceScalar::U32(v) => Some(IntConst::U32(v)),
                ReferenceScalar::U64(v) => Some(IntConst::U64(v)),
                _ => None,
            },
            seismic_loop_ir::PureExpr::Cast { arg, from, to } => {
                let val = eval_pure_int_const(arg)?;
                match (val, from, to) {
                    (IntConst::I32(v), DType::I32, DType::I32) => Some(IntConst::I32(v)),
                    (IntConst::I32(v), DType::I32, DType::U32) => Some(IntConst::U32(v as u32)),
                    (IntConst::I32(v), DType::I32, DType::U64) => {
                        Some(IntConst::U64(i64::from(v) as u64))
                    }
                    (IntConst::U32(v), DType::U32, DType::I32) => Some(IntConst::I32(v as i32)),
                    (IntConst::U32(v), DType::U32, DType::U32) => Some(IntConst::U32(v)),
                    (IntConst::U32(v), DType::U32, DType::U64) => Some(IntConst::U64(u64::from(v))),
                    (IntConst::U64(v), DType::U64, DType::I32) => Some(IntConst::I32(v as i32)),
                    (IntConst::U64(v), DType::U64, DType::U32) => Some(IntConst::U32(v as u32)),
                    (IntConst::U64(v), DType::U64, DType::U64) => Some(IntConst::U64(v)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn pure_expr_const_i64(expr: &seismic_loop_ir::PureExpr) -> Option<i64> {
        match eval_pure_int_const(expr)? {
            IntConst::I32(v) => Some(i64::from(v)),
            IntConst::U32(v) => Some(i64::from(v)),
            IntConst::U64(v) => i64::try_from(v).ok(),
        }
    }

    fn pure_expr_const_u64(expr: &seismic_loop_ir::PureExpr) -> Option<u64> {
        match eval_pure_int_const(expr)? {
            IntConst::I32(v) if v >= 0 => Some(v as u64),
            IntConst::I32(_) => None,
            IntConst::U32(v) => Some(u64::from(v)),
            IntConst::U64(v) => Some(v),
        }
    }

    /// True iff `expr` computes `stamp % flight_slots` (via unsigned `DivRem`
    /// remainder or power-of-two `BitAnd` mask).
    fn expr_computes_flight_slot(
        expr: &seismic_loop_ir::PureExpr,
        stamp: &seismic_loop_ir::PureExpr,
        flight_slots: u32,
        rem_bindings: &HashMap<
            ValId,
            (
                seismic_lang::types::DType,
                &seismic_loop_ir::PureExpr,
                &seismic_loop_ir::PureExpr,
            ),
        >,
    ) -> bool {
        use seismic_lang::types::DType;
        let mut inner = expr;
        while let seismic_loop_ir::PureExpr::Cast { arg, to, .. } = inner {
            if matches!(to, DType::U64 | DType::U32)
                || (matches!(to, DType::I32) && flight_slots <= i32::MAX as u32)
            {
                inner = arg;
            } else {
                break;
            }
        }
        fn strip_op(
            mut e: &seismic_loop_ir::PureExpr,
            allow_u32: bool,
            allow_i32: bool,
        ) -> &seismic_loop_ir::PureExpr {
            use seismic_lang::types::DType;
            while let seismic_loop_ir::PureExpr::Cast { arg, from, to } = e {
                let ok = match (from, to) {
                    (DType::U64, DType::U64)
                    | (DType::U32, DType::U32)
                    | (DType::U32, DType::U64) => true,
                    (DType::U64, DType::U32) => allow_u32,
                    (DType::U64 | DType::U32, DType::I32) => allow_i32,
                    _ => false,
                };
                if ok {
                    e = arg;
                } else {
                    break;
                }
            }
            e
        }
        let pow2 = flight_slots.is_power_of_two();
        match inner {
            seismic_loop_ir::PureExpr::Val(v) => rem_bindings.get(v).is_some_and(|&(ty, lhs, rhs)| {
                if !matches!(ty, DType::U64 | DType::U32) {
                    return false;
                }
                if ty == DType::U32 && !pow2 {
                    return false;
                }
                pure_expr_const_u64(rhs) == Some(u64::from(flight_slots))
                    && strip_op(lhs, pow2, false) == strip_op(stamp, pow2, false)
            }),
            seismic_loop_ir::PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::BitAnd,
                lhs,
                rhs,
                ..
            } if pow2 => {
                let mask = u64::from(flight_slots - 1);
                let s = strip_op(stamp, true, true);
                (pure_expr_const_u64(rhs) == Some(mask) && strip_op(lhs, true, true) == s)
                    || (pure_expr_const_u64(lhs) == Some(mask) && strip_op(rhs, true, true) == s)
            }
            _ => false,
        }
    }

    impl CoveredProtocolSlot {
        fn matches(
            &self,
            tensor: TensorId,
            load_indices: &[seismic_loop_ir::PureExpr],
            ctx: &WaitCheckCtx<'_>,
        ) -> bool {
            if self.tensor != tensor {
                return false;
            }
            let eb = ctx.tensor_elem_bytes.get(&tensor).copied().unwrap_or(4).max(1);
            let stride_bytes = i64::from(self.slot_layout.slot_stride_bytes);
            let req_bytes = i64::from(self.slot_layout.req_offset_bytes);
            let ans_bytes = i64::from(self.slot_layout.ans_offset_bytes);
            if stride_bytes % eb != 0 || req_bytes % eb != 0 || ans_bytes % eb != 0 {
                return false;
            }
            let stride_elems = stride_bytes / eb;
            let req_word = req_bytes / eb;
            let ans_word = ans_bytes / eb;
            let flight_slots = self.slot_layout.flight_slots.max(1);
            let static_slot: Option<i64> = if flight_slots == 1 {
                Some(0)
            } else {
                pure_expr_const_u64(&self.stamp_expr)
                    .map(|q| (q % u64::from(flight_slots)) as i64)
            };
            match load_indices {
                [] => flight_slots == 1,
                [idx] => {
                    let Some(slot) = static_slot else {
                        return false;
                    };
                    let base = slot.saturating_mul(stride_elems);
                    matches!(
                        pure_expr_const_i64(idx),
                        Some(v) if v == base.saturating_add(req_word)
                            || v == base.saturating_add(ans_word)
                    )
                }
                [row, word] => {
                    let word_ok = matches!(
                        pure_expr_const_i64(word),
                        Some(w) if w == req_word || w == ans_word
                    );
                    if !word_ok {
                        return false;
                    }
                    if let Some(slot) = static_slot {
                        if pure_expr_const_i64(row) == Some(slot) {
                            return true;
                        }
                    }
                    expr_computes_flight_slot(row, &self.stamp_expr, flight_slots, &ctx.rem_bindings)
                }
                _ => false,
            }
        }
    }

    impl PubTarget {
        fn tensor(&self) -> TensorId {
            match self {
                Self::Protocol { tensor, .. } | Self::InlineStore { tensor, .. } => *tensor,
            }
        }

        /// True iff this publication may alias or overlap the physical range of
        /// `entry` (even with a repeated stamp). Distinct external `TensorId`s
        /// always conservatively alias.
        fn may_alias_protocol(
            &self,
            entry: &CoveredProtocolSlot,
            ctx: &WaitCheckCtx<'_>,
        ) -> bool {
            let pub_tensor = self.tensor();
            if ctx.alloc_group(pub_tensor) != ctx.alloc_group(entry.tensor) {
                return false;
            }
            if pub_tensor != entry.tensor {
                // Distinct external `TensorId`s may alias overlapping physical ranges.
                return true;
            }
            match self {
                Self::Protocol {
                    stamp_expr,
                    slot_layout,
                    ..
                } => {
                    let pub_flight = slot_layout.flight_slots.max(1);
                    if pub_flight == 1 || entry.slot_layout != *slot_layout {
                        return true;
                    }
                    let pub_slot =
                        pure_expr_const_u64(stamp_expr).map(|q| (q % u64::from(pub_flight)) as i64);
                    let entry_slot = pure_expr_const_u64(&entry.stamp_expr)
                        .map(|q| (q % u64::from(pub_flight)) as i64);
                    !matches!((pub_slot, entry_slot), (Some(ps), Some(es)) if ps != es)
                }
                Self::InlineStore { indices, .. } => {
                    let flight = entry.slot_layout.flight_slots.max(1);
                    if flight == 1 {
                        return true;
                    }
                    let Some(entry_slot) = pure_expr_const_u64(&entry.stamp_expr)
                        .map(|q| (q % u64::from(flight)) as i64)
                    else {
                        return true;
                    };
                    let eb = ctx
                        .tensor_elem_bytes
                        .get(&pub_tensor)
                        .copied()
                        .unwrap_or(4)
                        .max(1);
                    let stride_bytes = i64::from(entry.slot_layout.slot_stride_bytes);
                    let stride_elems = (stride_bytes % eb == 0)
                        .then_some(stride_bytes / eb)
                        .filter(|&s| s > 0);
                    let disjoint = match indices.as_slice() {
                        [row, _word] => {
                            pure_expr_const_i64(row).is_some_and(|r| r != entry_slot)
                        }
                        [flat] => match (pure_expr_const_i64(flat), stride_elems) {
                            (Some(v), Some(se)) if v >= 0 => (v / se) != entry_slot,
                            _ => false,
                        },
                        _ => false,
                    };
                    !disjoint
                }
            }
        }

        /// True iff this publication may alias or overlap the physical range of
        /// inline slot `(tensor, indices)`. Distinct external `TensorId`s always
        /// conservatively alias.
        fn may_alias_inline(
            &self,
            tensor: TensorId,
            indices: &[seismic_loop_ir::PureExpr],
            ctx: &WaitCheckCtx<'_>,
        ) -> bool {
            let pub_tensor = self.tensor();
            if ctx.alloc_group(pub_tensor) != ctx.alloc_group(tensor) {
                return false;
            }
            if pub_tensor != tensor {
                return true;
            }
            let eb = ctx.tensor_elem_bytes.get(&tensor).copied().unwrap_or(4).max(1);
            match self {
                Self::Protocol {
                    stamp_expr,
                    slot_layout,
                    ..
                } => {
                    let pub_flight = slot_layout.flight_slots.max(1);
                    if pub_flight == 1 {
                        return true;
                    }
                    let Some(ps) =
                        pure_expr_const_u64(stamp_expr).map(|q| (q % u64::from(pub_flight)) as i64)
                    else {
                        return true;
                    };
                    let stride_bytes = i64::from(slot_layout.slot_stride_bytes);
                    let stride_elems = (stride_bytes % eb == 0)
                        .then_some(stride_bytes / eb)
                        .filter(|&s| s > 0);
                    let disjoint = match indices {
                        [row, _word] => pure_expr_const_i64(row).is_some_and(|r| r != ps),
                        [flat] => match (pure_expr_const_i64(flat), stride_elems) {
                            (Some(v), Some(se)) if v >= 0 => (v / se) != ps,
                            _ => false,
                        },
                        _ => false,
                    };
                    !disjoint
                }
                Self::InlineStore {
                    indices: store_indices,
                    ..
                } => {
                    if indices.len() != store_indices.len() || indices.is_empty() {
                        return true;
                    }
                    let last = indices.len() - 1;
                    // Distinct static outer coordinate -> disjoint rows.
                    for (a, b) in indices[..last].iter().zip(store_indices[..last].iter()) {
                        if let (Some(ca), Some(cb)) =
                            (pure_expr_const_i64(a), pure_expr_const_i64(b))
                        {
                            if ca != cb {
                                return false;
                            }
                        }
                    }
                    // On innermost coordinate: 16B record spans 16/eb words; if
                    // store is >= 16/eb elements away (or strictly before slot),
                    // ranges are provably disjoint.
                    let rec_elems = (16 / eb).max(2);
                    let store_elems = (8 / eb).max(1);
                    if let (Some(slot_i), Some(store_i)) = (
                        pure_expr_const_i64(&indices[last]),
                        pure_expr_const_i64(&store_indices[last]),
                    ) {
                        if store_i + store_elems <= slot_i || store_i >= slot_i + rec_elems {
                            return false;
                        }
                    }
                    true
                }
            }
        }
    }

    #[derive(Clone, Default)]
    struct WaitCoverage {
        /// Monotonic publication epoch counter; advances on every publication so
        /// repeated stamps on overlapping physical ranges never reuse stale facts.
        issue_epoch: u64,
        /// Exact selected flight slots covered by a protocol-level wait
        /// (`HostWait`, `AwaitPages`, `in_dispatch_wait`), tagged with epoch,
        /// outcome (`Success` vs `Settled`), and `StepGraph` origin node.
        protocol_slots: Vec<CoveredProtocolFact>,
        /// Exact `(tensor, await_indices)` slots covered by an inline
        /// `AtomicOp::AwaitSlot`, tagged with epoch, outcome, and origin node.
        slots: Vec<CoveredInlineFact>,
    }

    fn split_base_plus_const(
        expr: &seismic_loop_ir::PureExpr,
    ) -> (Option<&seismic_loop_ir::PureExpr>, i64) {
        if let Some(c) = pure_expr_const_i64(expr) {
            return (None, c);
        }
        if let seismic_loop_ir::PureExpr::Binary {
            op: seismic_loop_ir::PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } = expr
        {
            if let Some(c) = pure_expr_const_i64(rhs) {
                return (Some(lhs.as_ref()), c);
            }
            if let Some(c) = pure_expr_const_i64(lhs) {
                return (Some(rhs.as_ref()), c);
            }
        }
        (Some(expr), 0)
    }

    /// True iff `load_indices` addresses the request word (`+0`) or answer word (`+2` i32 words)
    /// of the exact slot record starting at `await_indices`.
    fn load_indices_match_slot(
        load_indices: &[seismic_loop_ir::PureExpr],
        await_indices: &[seismic_loop_ir::PureExpr],
        val_defs: &HashMap<ValId, &seismic_loop_ir::PureExpr>,
    ) -> bool {
        if load_indices.len() != await_indices.len() {
            return false;
        }
        if load_indices.is_empty() {
            return true;
        }
        let last = load_indices.len() - 1;
        if !load_indices[..last]
            .iter()
            .zip(await_indices[..last].iter())
            .all(|(a, b)| pure_exprs_match(a, b, val_defs))
        {
            return false;
        }
        if pure_exprs_match(&load_indices[last], &await_indices[last], val_defs) {
            return true;
        }
        let (load_base, load_off) = split_base_plus_const(resolve_pure_expr(&load_indices[last], val_defs));
        let (await_base, await_off) = split_base_plus_const(resolve_pure_expr(&await_indices[last], val_defs));
        let bases_match = match (load_base, await_base) {
            (None, None) => true,
            (Some(a), Some(b)) => pure_exprs_match(a, b, val_defs),
            _ => false,
        };
        bases_match && (load_off == await_off || load_off == await_off.saturating_add(2))
    }

    impl WaitCoverage {
        /// Advance the issue epoch and kill every fact whose physical allocation
        /// and range may alias `pub_target` — including distinct external
        /// `TensorId`s and repeated stamps.
        fn invalidate_publication(&mut self, pub_target: &PubTarget, ctx: &WaitCheckCtx<'_>) {
            self.issue_epoch = self.issue_epoch.saturating_add(1);
            self.protocol_slots
                .retain(|fact| !pub_target.may_alias_protocol(&fact.slot, ctx));
            self.slots
                .retain(|fact| !pub_target.may_alias_inline(fact.tensor, &fact.indices, ctx));
        }

        fn insert_protocol_slot(
            &mut self,
            proto: &seismic_schedule::ProtocolNode,
            outcome: WaitOutcome,
            origin_node: Option<usize>,
        ) {
            let slot = CoveredProtocolSlot {
                tensor: proto.slot_tensor,
                stamp_expr: proto.stamp_expr.clone(),
                slot_layout: proto.slot_layout,
            };
            if let Some(existing) = self.protocol_slots.iter_mut().find(|f| f.slot == slot) {
                existing.issue_epoch = self.issue_epoch;
                existing.origin_node = origin_node;
                if outcome == WaitOutcome::Success {
                    existing.outcome = WaitOutcome::Success;
                }
            } else {
                self.protocol_slots.push(CoveredProtocolFact {
                    slot,
                    issue_epoch: self.issue_epoch,
                    outcome,
                    origin_node,
                });
            }
        }

        fn insert_slot(
            &mut self,
            tensor: TensorId,
            indices: &[seismic_loop_ir::PureExpr],
            outcome: WaitOutcome,
            origin_node: Option<usize>,
        ) {
            if let Some(existing) = self
                .slots
                .iter_mut()
                .find(|f| f.tensor == tensor && f.indices.as_slice() == indices)
            {
                existing.issue_epoch = self.issue_epoch;
                existing.origin_node = origin_node;
                if outcome == WaitOutcome::Success {
                    existing.outcome = WaitOutcome::Success;
                }
            } else {
                self.slots.push(CoveredInlineFact {
                    tensor,
                    indices: indices.to_vec(),
                    issue_epoch: self.issue_epoch,
                    outcome,
                    origin_node,
                });
            }
        }

        fn is_covered(
            &self,
            tensor: TensorId,
            load_indices: &[seismic_loop_ir::PureExpr],
            ctx: &WaitCheckCtx<'_>,
        ) -> bool {
            self.protocol_slots
                .iter()
                .any(|f| f.slot.matches(tensor, load_indices, ctx))
                || self.slots.iter().any(|f| {
                    f.tensor == tensor
                        && load_indices_match_slot(load_indices, &f.indices, &ctx.val_defs)
                })
        }

        fn union_filtered<F>(&mut self, other: &Self, mut keep_fact: F)
        where
            F: FnMut(Option<usize>, Option<&CoveredProtocolSlot>, Option<(TensorId, &[seismic_loop_ir::PureExpr])>) -> bool,
        {
            self.issue_epoch = self.issue_epoch.max(other.issue_epoch);
            for f in &other.protocol_slots {
                if !keep_fact(f.origin_node, Some(&f.slot), None) {
                    continue;
                }
                if !self.protocol_slots.iter().any(|e| e.slot == f.slot) {
                    self.protocol_slots.push(f.clone());
                }
            }
            for f in &other.slots {
                if !keep_fact(f.origin_node, None, Some((f.tensor, f.indices.as_slice()))) {
                    continue;
                }
                if !self
                    .slots
                    .iter()
                    .any(|e| e.tensor == f.tensor && e.indices == f.indices)
                {
                    self.slots.push(f.clone());
                }
            }
        }

        fn intersect(&self, other: &Self, ctx: &WaitCheckCtx<'_>) -> Self {
            let protocol_slots: Vec<CoveredProtocolFact> = self
                .protocol_slots
                .iter()
                .filter_map(|a| {
                    other.protocol_slots.iter().find(|b| b.slot == a.slot).map(|b| {
                        let outcome = if a.outcome == WaitOutcome::Success
                            && b.outcome == WaitOutcome::Success
                        {
                            WaitOutcome::Success
                        } else {
                            WaitOutcome::Settled
                        };
                        CoveredProtocolFact {
                            slot: a.slot.clone(),
                            issue_epoch: a.issue_epoch.max(b.issue_epoch),
                            outcome,
                            origin_node: a.origin_node.or(b.origin_node),
                        }
                    })
                })
                .collect();
            let mut out = Self {
                issue_epoch: self.issue_epoch.max(other.issue_epoch),
                protocol_slots,
                slots: Vec::new(),
            };
            for f in &self.slots {
                if other.is_covered(f.tensor, &f.indices, ctx) {
                    out.insert_slot(f.tensor, &f.indices, WaitOutcome::Settled, f.origin_node);
                }
            }
            for f in &other.slots {
                if self.is_covered(f.tensor, &f.indices, ctx) {
                    out.insert_slot(f.tensor, &f.indices, WaitOutcome::Settled, f.origin_node);
                }
            }
            out
        }
    }

    fn check_stmt(
        stmt: &seismic_loop_ir::Stmt,
        nonempty_awaited: &HashSet<TensorId>,
        ctx: &WaitCheckCtx<'_>,
        origin_node: Option<usize>,
        covered: &mut WaitCoverage,
        uncovered: &mut HashSet<TensorId>,
    ) {
        match stmt {
            seismic_loop_ir::Stmt::Atomic {
                op: seismic_lang::intrinsics::AtomicOp::AwaitSlot,
                tensor,
                indices,
                ..
            } => {
                covered.insert_slot(*tensor, indices, WaitOutcome::Settled, origin_node);
            }
            seismic_loop_ir::Stmt::Atomic {
                op: seismic_lang::intrinsics::AtomicOp::StoreReleaseU64,
                tensor,
                indices,
                ..
            } => {
                // Publication on any potentially aliasing tensor/range kills
                // overlapping wait coverage and advances the issue epoch.
                covered.invalidate_publication(
                    &PubTarget::InlineStore {
                        tensor: *tensor,
                        indices: indices.clone(),
                    },
                    ctx,
                );
            }
            seismic_loop_ir::Stmt::Atomic {
                op: seismic_lang::intrinsics::AtomicOp::LoadAcquireU64,
                tensor,
                indices,
                ..
            } => {
                if nonempty_awaited.contains(tensor) && !covered.is_covered(*tensor, indices, ctx) {
                    uncovered.insert(*tensor);
                }
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let mut then_cov = covered.clone();
                check_block(
                    then_block,
                    nonempty_awaited,
                    ctx,
                    origin_node,
                    &mut then_cov,
                    uncovered,
                );
                let mut else_cov = covered.clone();
                check_block(
                    else_block,
                    nonempty_awaited,
                    ctx,
                    origin_node,
                    &mut else_cov,
                    uncovered,
                );
                *covered = then_cov.intersect(&else_cov, ctx);
            }
            seismic_loop_ir::Stmt::For { body, .. } => {
                let mut body_cov = covered.clone();
                check_block(
                    body,
                    nonempty_awaited,
                    ctx,
                    origin_node,
                    &mut body_cov,
                    uncovered,
                );
            }
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                check_block(
                    cond_block,
                    nonempty_awaited,
                    ctx,
                    origin_node,
                    covered,
                    uncovered,
                );
                let mut body_cov = covered.clone();
                check_block(
                    body,
                    nonempty_awaited,
                    ctx,
                    origin_node,
                    &mut body_cov,
                    uncovered,
                );
            }
            _ => {}
        }
    }

    fn pure_expr_uses_any(expr: &seismic_loop_ir::PureExpr, vals: &HashSet<seismic_loop_ir::ValId>) -> bool {
        use seismic_loop_ir::PureExpr;
        match expr {
            PureExpr::Val(v) => vals.contains(v),
            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => pure_expr_uses_any(arg, vals),
            PureExpr::Math { args, .. } => args.iter().any(|a| pure_expr_uses_any(a, vals)),
            PureExpr::Binary { lhs, rhs, .. } => {
                pure_expr_uses_any(lhs, vals) || pure_expr_uses_any(rhs, vals)
            }
            PureExpr::Fma { a, b, c, .. } => {
                pure_expr_uses_any(a, vals)
                    || pure_expr_uses_any(b, vals)
                    || pure_expr_uses_any(c, vals)
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                pure_expr_uses_any(cond, vals)
                    || pure_expr_uses_any(then_val, vals)
                    || pure_expr_uses_any(else_val, vals)
            }
        }
    }

    fn region_value_uses_any(
        rv: &seismic_loop_ir::RegionValue,
        vals: &HashSet<seismic_loop_ir::ValId>,
    ) -> bool {
        match rv {
            seismic_loop_ir::RegionValue::Scalar(e, _) => pure_expr_uses_any(e, vals),
            seismic_loop_ir::RegionValue::Tensor(_) => false,
            seismic_loop_ir::RegionValue::Tuple(items) => {
                items.iter().any(|item| region_value_uses_any(item, vals))
            }
        }
    }

    fn block_uses_any(
        block: &seismic_loop_ir::Block,
        vals: &HashSet<seismic_loop_ir::ValId>,
    ) -> bool {
        block.stmts.iter().any(|(_, s)| stmt_uses_any(s, vals))
            || block.yields.iter().any(|y| region_value_uses_any(y, vals))
    }

    fn stmt_uses_any(
        stmt: &seismic_loop_ir::Stmt,
        vals: &HashSet<seismic_loop_ir::ValId>,
    ) -> bool {
        use seismic_loop_ir::Stmt;
        match stmt {
            Stmt::Let { expr, .. } => pure_expr_uses_any(expr, vals),
            Stmt::DivRem { lhs, rhs, .. } => {
                pure_expr_uses_any(lhs, vals) || pure_expr_uses_any(rhs, vals)
            }
            Stmt::Load { indices, .. } => indices.iter().any(|ix| pure_expr_uses_any(ix, vals)),
            Stmt::Store { indices, value, .. } => {
                indices.iter().any(|ix| pure_expr_uses_any(ix, vals))
                    || pure_expr_uses_any(value, vals)
            }
            Stmt::Repack {
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                src_batch_indices.iter().any(|ix| pure_expr_uses_any(ix, vals))
                    || src_byte_offset
                        .as_ref()
                        .is_some_and(|e| pure_expr_uses_any(e, vals))
                    || dst_batch_indices.iter().any(|ix| pure_expr_uses_any(ix, vals))
                    || row_unit.as_ref().is_some_and(|e| pure_expr_uses_any(e, vals))
                    || pure_expr_uses_any(k_unit, vals)
            }
            Stmt::Atomic {
                indices,
                args,
                slot_view,
                ..
            } => {
                indices.iter().any(|ix| pure_expr_uses_any(ix, vals))
                    || args.iter().any(|a| pure_expr_uses_any(a, vals))
                    || matches!(
                        slot_view,
                        Some(seismic_loop_ir::SlotViewBound::Contiguous { last_index, .. })
                            if pure_expr_uses_any(last_index, vals)
                    )
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                pure_expr_uses_any(cond, vals)
                    || block_uses_any(then_block, vals)
                    || block_uses_any(else_block, vals)
                    || joins.iter().any(|(_, t, e)| {
                        region_value_uses_any(t, vals) || region_value_uses_any(e, vals)
                    })
            }
            Stmt::For { carries, body, .. } => {
                carries.iter().any(|(_, _, init, next)| {
                    pure_expr_uses_any(init, vals) || pure_expr_uses_any(next, vals)
                }) || block_uses_any(body, vals)
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                block_uses_any(cond_block, vals)
                    || pure_expr_uses_any(cond, vals)
                    || carries.iter().any(|(_, _, init, next)| {
                        pure_expr_uses_any(init, vals) || pure_expr_uses_any(next, vals)
                    })
                    || block_uses_any(body, vals)
            }
            Stmt::Check { cond, .. } => pure_expr_uses_any(cond, vals),
            Stmt::Return { value } => region_value_uses_any(value, vals),
        }
    }

    /// Match an exact equality/inequality comparison between `target_val` and a
    /// generation expression `q` (allowing outer `UnaryOp::Not` negations).
    /// Returns `Some((await_on_then, q))` where `await_on_then` is `true` when the
    /// expression holds iff `target_val == q`, and `false` when it holds iff `target_val != q`.
    fn extract_eq_ne_guard(
        mut expr: &seismic_loop_ir::PureExpr,
        target_val: seismic_loop_ir::ValId,
    ) -> Option<(bool, seismic_loop_ir::PureExpr)> {
        let mut negated = false;
        while let seismic_loop_ir::PureExpr::Unary {
            op: seismic_lang::syntax::ast::UnaryOp::Not,
            arg,
            ..
        } = expr
        {
            negated = !negated;
            expr = arg;
        }
        let seismic_loop_ir::PureExpr::Binary { op, lhs, rhs, .. } = expr else {
            return None;
        };
        let is_eq = match op {
            seismic_loop_ir::PureBinaryOp::Eq => true,
            seismic_loop_ir::PureBinaryOp::Ne => false,
            _ => return None,
        };
        let mut target_set = HashSet::new();
        target_set.insert(target_val);
        let other = match (lhs.as_ref(), rhs.as_ref()) {
            (seismic_loop_ir::PureExpr::Val(v), other)
                if *v == target_val && !pure_expr_uses_any(other, &target_set) =>
            {
                other.clone()
            }
            (other, seismic_loop_ir::PureExpr::Val(v))
                if *v == target_val && !pure_expr_uses_any(other, &target_set) =>
            {
                other.clone()
            }
            _ => return None,
        };
        Some((is_eq ^ negated, other))
    }

    /// True iff `block` reaches an `AwaitSlot` targeting the exact
    /// `(tensor, indices, expected_gen)` through a strictly effect-free prefix
    /// (pure `Let` / `DivRem` bindings only — no stores, atomics, loads,
    /// repacks, or control flow before the wait).
    fn block_starts_with_matching_await_slot(
        block: &seismic_loop_ir::Block,
        tensor: TensorId,
        indices: &[seismic_loop_ir::PureExpr],
        expected_gen: &seismic_loop_ir::PureExpr,
        val_defs: &HashMap<ValId, &seismic_loop_ir::PureExpr>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                seismic_loop_ir::Stmt::Atomic {
                    op: seismic_lang::intrinsics::AtomicOp::AwaitSlot,
                    tensor: t,
                    indices: idx,
                    args,
                    ..
                } if *t == tensor
                    && idx.len() == indices.len()
                    && idx
                        .iter()
                        .zip(indices.iter())
                        .all(|(a, b)| pure_exprs_match(a, b, val_defs))
                    && args.len() == 1
                    && pure_exprs_match(&args[0], expected_gen, val_defs) =>
                {
                    return true;
                }
                seismic_loop_ir::Stmt::Let { .. }
                | seismic_loop_ir::Stmt::DivRem { .. }
                | seismic_loop_ir::Stmt::Check { .. } => {}
                _ => return false,
            }
        }
        false
    }

    /// True iff a `LoadAcquireU64` producing `dst_val` on `(tensor, indices)` in
    /// `block.stmts[idx]` is a strict pre-wait request-word guard:
    /// (a) `dst_val` (and any single intermediate `Let` binding its `Eq`/`Ne` guard)
    ///     has NO other uses anywhere in the remaining statements or yields of `block`,
    /// (b) the guard `If` compares `dst_val == q` (with `AwaitSlot` in `then_block`)
    ///     or `dst_val != q` (with `AwaitSlot` in `else_block`), and
    /// (c) the matching branch starts with `AwaitSlot` on the exact `(tensor, indices, q)`
    ///     before any `LoadAcquireU64` on `tensor`.
    fn is_request_guard_for_await_slot(
        block: &seismic_loop_ir::Block,
        idx: usize,
        dst_val: seismic_loop_ir::ValId,
        tensor: TensorId,
        indices: &[seismic_loop_ir::PureExpr],
        val_defs: &HashMap<ValId, &seismic_loop_ir::PureExpr>,
    ) -> bool {
        let mut tracked = HashSet::new();
        tracked.insert(dst_val);
        let mut guard_let: Option<(seismic_loop_ir::ValId, bool, seismic_loop_ir::PureExpr)> = None;
        let mut guard_matched = false;

        for (_, stmt) in &block.stmts[idx + 1..] {
            if !guard_matched {
                if guard_let.is_none() {
                    if let seismic_loop_ir::Stmt::Let { dst, expr, .. } = stmt {
                        if let Some((await_on_then, q)) = extract_eq_ne_guard(expr, dst_val) {
                            guard_let = Some((*dst, await_on_then, q));
                            tracked.insert(*dst);
                            continue;
                        }
                    }
                }
                if let seismic_loop_ir::Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } = stmt
                {
                    let cond_match = if let Some((c_val, let_await_on_then, ref q)) = guard_let {
                        let mut c_expr = cond;
                        let mut flip = false;
                        while let seismic_loop_ir::PureExpr::Unary {
                            op: seismic_lang::syntax::ast::UnaryOp::Not,
                            arg,
                            ..
                        } = c_expr
                        {
                            flip = !flip;
                            c_expr = arg;
                        }
                        if matches!(c_expr, seismic_loop_ir::PureExpr::Val(v) if *v == c_val) {
                            Some((let_await_on_then ^ flip, q.clone()))
                        } else {
                            None
                        }
                    } else {
                        extract_eq_ne_guard(cond, dst_val)
                    };
                    if let Some((await_on_then, q)) = cond_match {
                        // Guard value(s) must NOT escape into either branch or joins.
                        if block_uses_any(then_block, &tracked)
                            || block_uses_any(else_block, &tracked)
                            || joins.iter().any(|(_, t, e)| {
                                region_value_uses_any(t, &tracked)
                                    || region_value_uses_any(e, &tracked)
                            })
                        {
                            return false;
                        }
                        let matching_branch = if await_on_then {
                            then_block
                        } else {
                            else_block
                        };
                        if !block_starts_with_matching_await_slot(
                            matching_branch,
                            tensor,
                            indices,
                            &q,
                            val_defs,
                        ) {
                            return false;
                        }
                        guard_matched = true;
                        continue;
                    }
                }
                if matches!(
                    stmt,
                    seismic_loop_ir::Stmt::Atomic {
                        op: seismic_lang::intrinsics::AtomicOp::LoadAcquireU64,
                        tensor: t,
                        ..
                    } if *t == tensor
                ) {
                    return false;
                }
                if stmt_uses_any(stmt, &tracked) {
                    return false;
                }
            } else if stmt_uses_any(stmt, &tracked) {
                return false;
            }
        }
        if block
            .yields
            .iter()
            .any(|y| region_value_uses_any(y, &tracked))
        {
            return false;
        }
        guard_matched
    }

    fn check_block(
        block: &seismic_loop_ir::Block,
        nonempty_awaited: &HashSet<TensorId>,
        ctx: &WaitCheckCtx<'_>,
        origin_node: Option<usize>,
        covered: &mut WaitCoverage,
        uncovered: &mut HashSet<TensorId>,
    ) {
        for (idx, (_, stmt)) in block.stmts.iter().enumerate() {
            if let seismic_loop_ir::Stmt::Atomic {
                op: seismic_lang::intrinsics::AtomicOp::LoadAcquireU64,
                dst_val,
                tensor,
                indices,
                ..
            } = stmt
            {
                if nonempty_awaited.contains(tensor)
                    && !covered.is_covered(*tensor, indices, ctx)
                    && is_request_guard_for_await_slot(
                        block,
                        idx,
                        *dst_val,
                        *tensor,
                        indices,
                        &ctx.val_defs,
                    )
                {
                    continue;
                }
            }
            check_stmt(stmt, nonempty_awaited, ctx, origin_node, covered, uncovered);
        }
    }

    fn collect_block_store_pubs(block: &seismic_loop_ir::Block, out: &mut Vec<PubTarget>) {
        for (_, stmt) in &block.stmts {
            match stmt {
                seismic_loop_ir::Stmt::Atomic {
                    op: seismic_lang::intrinsics::AtomicOp::StoreReleaseU64,
                    tensor,
                    indices,
                    ..
                } => {
                    out.push(PubTarget::InlineStore {
                        tensor: *tensor,
                        indices: indices.clone(),
                    });
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_block_store_pubs(then_block, out);
                    collect_block_store_pubs(else_block, out);
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    collect_block_store_pubs(body, out);
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_block_store_pubs(cond_block, out);
                    collect_block_store_pubs(body, out);
                }
                _ => {}
            }
        }
    }

    let mut stmt_map = HashMap::new();
    index_stmts(&program.body, &mut stmt_map);

    let mut val_defs = HashMap::new();
    collect_val_defs(&program.body, &mut val_defs);

    let mut rem_bindings = HashMap::new();
    collect_rem_bindings(&program.body, &mut rem_bindings);
    let tensor_elem_bytes: HashMap<TensorId, i64> = program
        .tensors
        .iter()
        .map(|decl| {
            let eb = match decl.view.decoded_dtype {
                seismic_lang::types::DType::U64 => 8,
                seismic_lang::types::DType::I32
                | seismic_lang::types::DType::U32
                | seismic_lang::types::DType::F32 => 4,
                seismic_lang::types::DType::F16 | seismic_lang::types::DType::BF16 => 2,
                _ => 4,
            };
            (decl.id, eb)
        })
        .collect();
    let tensor_alloc_group: HashMap<TensorId, PhysicalAllocGroup> = program
        .tensors
        .iter()
        .map(|decl| {
            let grp = if matches!(decl.role, seismic_loop_ir::TensorRole::Scratch) {
                PhysicalAllocGroup::PrivateScratch(decl.id)
            } else {
                PhysicalAllocGroup::External
            };
            (decl.id, grp)
        })
        .collect();
    let check_ctx = WaitCheckCtx {
        tensor_elem_bytes,
        tensor_alloc_group,
        val_defs,
        rem_bindings,
    };

    let nodes = step_graph.nodes();
    let n = nodes.len();
    let mut node_pubs: Vec<Vec<PubTarget>> = vec![Vec::new(); n];
    for (idx, node) in nodes.iter().enumerate() {
        match node {
            StepNode::HostPublish(proto) => {
                node_pubs[idx].push(PubTarget::Protocol {
                    tensor: proto.slot_tensor,
                    stamp_expr: proto.stamp_expr.clone(),
                    slot_layout: proto.slot_layout,
                });
            }
            StepNode::RequestPages(page) => {
                node_pubs[idx].push(PubTarget::Protocol {
                    tensor: page.protocol.slot_tensor,
                    stamp_expr: page.protocol.stamp_expr.clone(),
                    slot_layout: page.protocol.slot_layout,
                });
            }
            StepNode::Kernel(kernel) => {
                if let Some(proto) = kernel.in_dispatch_wait() {
                    collect_block_store_pubs(&proto.on_failure, &mut node_pubs[idx]);
                    collect_block_store_pubs(&proto.on_success, &mut node_pubs[idx]);
                }
                for snode in &kernel.graph().nodes {
                    if let seismic_schedule::ScheduledNodeKind::ControlOrScalar { block } =
                        &snode.kind
                    {
                        collect_block_store_pubs(block, &mut node_pubs[idx]);
                    }
                }
            }
            StepNode::HostWait(_) | StepNode::AwaitPages(_) => {}
        }
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];
    for edge in step_graph.edges() {
        let u = edge.from.0;
        let v = edge.to.0;
        if u < n && v < n && u != v {
            preds[v].push(u);
            succs[u].push(v);
            indeg[v] += 1;
        }
    }

    // Topological traversal along `StepGraph` dependency edges only:
    // unordered sibling nodes have no edge between them and NEVER inherit
    // each other's wait coverage (Astra mcsgv5 #3).
    let mut queue: std::collections::VecDeque<usize> =
        (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut topo = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        topo.push(u);
        for &v in &succs[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if topo.len() < n {
        for i in 0..n {
            if indeg[i] > 0 {
                topo.push(i);
            }
        }
    }

    let mut ancestors: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    for &u in &topo {
        for &p in &preds[u] {
            ancestors[u].insert(p);
            let p_anc: Vec<usize> = ancestors[p].iter().copied().collect();
            ancestors[u].extend(p_anc);
        }
    }

    let mut out_cov: Vec<WaitCoverage> = vec![WaitCoverage::default(); n];
    let mut uncovered: HashSet<TensorId> = HashSet::new();

    for u in topo {
        // Every maximal predecessor `p -> u` must complete before `u` begins.
        // Drop any fact produced at `w` if an ancestor publication `pub_node` of
        // `u` that is NOT strictly before `w` may alias that fact (preventing
        // fork-join diamonds from resurrecting invalidated facts).
        let mut in_cov = WaitCoverage::default();
        for &p in &preds[u] {
            if preds[u]
                .iter()
                .any(|&other| other != p && ancestors[other].contains(&p))
            {
                continue;
            }
            in_cov.union_filtered(&out_cov[p], |origin_node, proto_slot, inline_slot| {
                for &anc in &ancestors[u] {
                    if node_pubs[anc].is_empty() {
                        continue;
                    }
                    let strictly_before_origin =
                        origin_node.is_some_and(|w| anc == w || ancestors[w].contains(&anc));
                    if strictly_before_origin {
                        continue;
                    }
                    for pub_target in &node_pubs[anc] {
                        if let Some(ps) = proto_slot {
                            if pub_target.may_alias_protocol(ps, &check_ctx) {
                                return false;
                            }
                        }
                        if let Some((t, idx)) = inline_slot {
                            if pub_target.may_alias_inline(t, idx, &check_ctx) {
                                return false;
                            }
                        }
                    }
                }
                true
            });
        }
        match &nodes[u] {
            StepNode::HostWait(proto) => {
                in_cov.insert_protocol_slot(proto, WaitOutcome::Success, Some(u));
                out_cov[u] = in_cov;
            }
            StepNode::AwaitPages(page) => {
                in_cov.insert_protocol_slot(&page.protocol, WaitOutcome::Success, Some(u));
                out_cov[u] = in_cov;
            }
            StepNode::Kernel(kernel) => {
                let mut covered = in_cov;
                let fail_cov_opt = if let Some(proto) = kernel.in_dispatch_wait() {
                    // Check executable `proto.on_failure` (cancel/timeout outcome)
                    // BEFORE certifying `WaitOutcome::Success` for `proto.on_success`.
                    let mut fail_cov = covered.clone();
                    check_block(
                        &proto.on_failure,
                        nonempty_awaited,
                        &check_ctx,
                        Some(u),
                        &mut fail_cov,
                        &mut uncovered,
                    );
                    covered.insert_protocol_slot(proto, WaitOutcome::Success, Some(u));
                    check_block(
                        &proto.on_success,
                        nonempty_awaited,
                        &check_ctx,
                        Some(u),
                        &mut covered,
                        &mut uncovered,
                    );
                    let can_fail = proto.cancel_supported || !proto.on_failure.stmts.is_empty();
                    can_fail.then_some(fail_cov)
                } else {
                    None
                };
                for snode in &kernel.graph().nodes {
                    match &snode.kind {
                        seismic_schedule::ScheduledNodeKind::ControlOrScalar { block } => {
                            check_block(
                                block,
                                nonempty_awaited,
                                &check_ctx,
                                Some(u),
                                &mut covered,
                                &mut uncovered,
                            );
                        }
                        seismic_schedule::ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts,
                            ..
                        }
                        | seismic_schedule::ScheduledNodeKind::PartitionedReduce {
                            stmts, ..
                        } => {
                            let mut nested = HashSet::new();
                            for sid in stmts {
                                if let Some(s) = stmt_map.get(sid) {
                                    collect_nested_sids(s, &mut nested);
                                }
                            }
                            for sid in stmts {
                                if !nested.contains(sid) {
                                    if let Some(s) = stmt_map.get(sid) {
                                        check_stmt(
                                            s,
                                            nonempty_awaited,
                                            &check_ctx,
                                            Some(u),
                                            &mut covered,
                                            &mut uncovered,
                                        );
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                out_cov[u] = match fail_cov_opt {
                    Some(fail_cov) => covered.intersect(&fail_cov, &check_ctx),
                    None => covered,
                };
            }
            StepNode::HostPublish(proto) => {
                in_cov.invalidate_publication(
                    &PubTarget::Protocol {
                        tensor: proto.slot_tensor,
                        stamp_expr: proto.stamp_expr.clone(),
                        slot_layout: proto.slot_layout,
                    },
                    &check_ctx,
                );
                out_cov[u] = in_cov;
            }
            StepNode::RequestPages(page) => {
                in_cov.invalidate_publication(
                    &PubTarget::Protocol {
                        tensor: page.protocol.slot_tensor,
                        stamp_expr: page.protocol.stamp_expr.clone(),
                        slot_layout: page.protocol.slot_layout,
                    },
                    &check_ctx,
                );
                out_cov[u] = in_cov;
            }
        }
    }

    uncovered.into_iter().min_by_key(|tid| tid.0)
}

struct CompiledAbiLayout {
    bound_buffers: usize,
    word_count: usize,
    extent_nat_exprs: HashMap<(TensorId, usize), NativeNatExpr>,
    param_nat_exprs: HashMap<ValId, NativeNatExpr>,
    tensor_param_names: HashMap<TensorId, String>,
    scratch_tensor_names: HashMap<TensorId, String>,
    scratch_buffers: Vec<(String, NativeNatExpr)>,
    launch_scratch_layouts: Vec<LaunchScratchLayout>,
    /// Maps each external device tensor parameter/result to its canonical
    /// schema-buffer ordinal (matching `abi::buffer_writes`, `native/mod.rs`
    /// `buffers`, and `native/graph.rs` `node.sites`, including preceding
    /// `TensorAccess::Host` ports).
    external_schema_buffer_ordinals: HashMap<TensorId, usize>,
}

/// Single-owner scratch workspace and per-launch placement result derived
/// directly from [`CompiledArtifact::dag_scratch_plans`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactScratchWorkspace {
    /// Whether a bound `scratch_workspace` buffer is required at
    /// `workspace_buffer_ordinal`.
    pub workspace_allocated: bool,
    /// ABI buffer ordinal assigned to `scratch_workspace`, if allocated.
    pub workspace_buffer_ordinal: Option<usize>,
    /// Exact total byte size of `scratch_workspace` (`Const(0)` when not allocated).
    pub workspace_total_bytes: SymExpr,
    /// Executable per-launch [`LaunchScratchLayout`]s aligned 1:1 with `kernels`.
    pub launch_scratch_layouts: Vec<LaunchScratchLayout>,
}

fn collect_all_kernel_refs(
    kernels: &[&ScheduledKernel],
    ctx: &LoweringContext,
) -> Vec<(HashSet<ValId>, HashSet<TensorId>)> {
    kernels
        .iter()
        .map(|kernel| {
            let mut vals = HashSet::new();
            let mut tensors = HashSet::new();
            for node in &kernel.graph().nodes {
                for out in &node.outputs {
                    vals.insert(out.val);
                    if let seismic_schedule::ValueResidency::Global(tid) = out.residency {
                        tensors.insert(tid);
                    }
                }
                match &node.kind {
                    ScheduledNodeKind::ControlOrScalar { block } => {
                        collect_block_refs(block, &mut vals, &mut tensors);
                    }
                    ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
                    | ScheduledNodeKind::Contract { stmts, .. }
                    | ScheduledNodeKind::PartitionedReduce { stmts, .. }
                    | ScheduledNodeKind::ChunkedWy { stmts, .. } => {
                        for sid in stmts {
                            if let Some(stmt) = ctx.index.source_stmts().get(sid) {
                                collect_stmt_refs(stmt, &mut vals, &mut tensors);
                            }
                        }
                    }
                    ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                        tensors.insert(spec.src_tensor);
                        tensors.insert(spec.dst_scratch_tensor);
                    }
                }
            }
            // Transitively expand `ctx.index.val_defs()` because `LowerEnv::resolve_val`
            // may re-materialize a non-slot `ValId` whose definition references
            // an earlier `DagScratchPlan` global slot.
            let mut worklist: Vec<ValId> = vals.iter().copied().collect();
            let mut expanded: HashSet<ValId> = HashSet::new();
            while let Some(vid) = worklist.pop() {
                if !expanded.insert(vid) {
                    continue;
                }
                if let Some(def_stmt) = ctx.index.val_defs().get(&vid) {
                    let mut newly_found = HashSet::new();
                    collect_stmt_refs(def_stmt, &mut newly_found, &mut tensors);
                    for nv in newly_found {
                        if vals.insert(nv) {
                            worklist.push(nv);
                        }
                    }
                }
            }
            (vals, tensors)
        })
        .collect()
}

/// Derive `scratch_workspace` byte offsets, total workspace bytes, per-CTA
/// privatization, and per-launch [`LaunchScratchLayout`]s directly from
/// `seismic_schedule::plan_program_scratch_workspace` (100% single owner — zero
/// independent scratch offset arithmetic or `ScopeTree` discovery in runtime).
pub fn plan_scratch_workspace_from_artifact(
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    kernels: &[&ScheduledKernel],
    packed_scratch_decls: &[&TensorDecl],
    indirect_command_tensors: &HashSet<TensorId>,
    workspace_ord: usize,
    ctx: &mut LoweringContext,
) -> Result<ArtifactScratchWorkspace, CompileBridgeError> {
    let kernel_refs = collect_all_kernel_refs(kernels, ctx);
    plan_scratch_workspace_from_artifact_with_refs(
        program,
        artifact,
        kernels,
        packed_scratch_decls,
        indirect_command_tensors,
        &kernel_refs,
        workspace_ord,
        ctx,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_scratch_workspace_from_artifact_with_refs(
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    kernels: &[&ScheduledKernel],
    packed_scratch_decls: &[&TensorDecl],
    indirect_command_tensors: &HashSet<TensorId>,
    kernel_refs: &[(HashSet<ValId>, HashSet<TensorId>)],
    workspace_ord: usize,
    ctx: &mut LoweringContext,
) -> Result<ArtifactScratchWorkspace, CompileBridgeError> {
    let plans = artifact.dag_scratch_plans();
    let target = artifact.target();
    let smem_cap_per_cta = target
        .max_smem_bytes_per_cta
        .min(target.max_smem_bytes_per_sm);
    let ws_plan = plan_program_scratch_workspace_with_smem_cap(
        program,
        plans,
        kernels,
        packed_scratch_decls,
        indirect_command_tensors,
        kernel_refs,
        smem_cap_per_cta,
        target.supports_shared_u16,
    )
    .map_err(|err| match err {
        ProgramScratchWorkspaceError::UnboundedIndirectCtaScratch {
            command_tensor,
            producer_step,
            detail,
            ..
        } => CompileBridgeError::UnsupportedIndirectGrid {
            entry_name: String::new(),
            command_tensor,
            producer_step,
            detail,
        },
        ProgramScratchWorkspaceError::MissingScheduledKernel { launch_idx, detail } => {
            CompileBridgeError::Codegen {
                entry_name: String::new(),
                kernel_index: launch_idx,
                detail,
            }
        }
        ProgramScratchWorkspaceError::InvalidParallelAxis { detail, .. } => {
            CompileBridgeError::Codegen {
                entry_name: String::new(),
                kernel_index: 0,
                detail,
            }
        }
    })?;

    let workspace_buffer_ordinal = ws_plan.workspace_allocated.then_some(workspace_ord);

    for &tid in &ws_plan.dag_global_tensors {
        ctx.abi.tensor_ordinals.insert(tid, workspace_ord);
        ctx.abi.tensor_origin_aligned_16b.insert(tid);
    }

    for alloc in &ws_plan.intra_stage_allocations {
        ctx.abi.tensor_ordinals.insert(alloc.tensor, workspace_ord);
        ctx.abi.tensor_origin_aligned_16b.insert(alloc.tensor);
    }

    let has_any_intra_stage =
        !ws_plan.intra_stage_allocations.is_empty() || !ws_plan.intra_stage_shared_allocations.is_empty();
    let mut launch_scratch_layouts: Vec<LaunchScratchLayout> = if !ws_plan.launch_specs.is_empty() {
        let mut layouts = Vec::with_capacity(ws_plan.launch_specs.len());
        for (k_idx, spec) in ws_plan.launch_specs.iter().enumerate() {
            let layout = LaunchScratchLayout::from_workspace_spec(
                &plans[spec.plan_index],
                spec,
                workspace_buffer_ordinal,
            )
            .map_err(|detail| CompileBridgeError::Codegen {
                entry_name: String::new(),
                kernel_index: k_idx,
                detail,
            })?
            .with_intra_stage_allocations(&ws_plan.intra_stage_allocations)
            .with_intra_stage_shared_allocations(k_idx, &ws_plan.intra_stage_shared_allocations);
            layouts.push(layout);
        }
        layouts
    } else if has_any_intra_stage {
        (0..kernels.len())
            .map(|k_idx| {
                LaunchScratchLayout::for_intra_stage_only(
                    k_idx,
                    workspace_buffer_ordinal,
                    &ws_plan.intra_stage_allocations,
                )
                .with_intra_stage_shared_allocations(
                    k_idx,
                    &ws_plan.intra_stage_shared_allocations,
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    if has_any_intra_stage && launch_scratch_layouts.len() < kernels.len() {
        for k_idx in launch_scratch_layouts.len()..kernels.len() {
            launch_scratch_layouts.push(
                LaunchScratchLayout::for_intra_stage_only(
                    k_idx,
                    workspace_buffer_ordinal,
                    &ws_plan.intra_stage_allocations,
                )
                .with_intra_stage_shared_allocations(
                    k_idx,
                    &ws_plan.intra_stage_shared_allocations,
                ),
            );
        }
    }

    Ok(ArtifactScratchWorkspace {
        workspace_allocated: ws_plan.workspace_allocated,
        workspace_buffer_ordinal,
        workspace_total_bytes: ws_plan.total_workspace_bytes,
        launch_scratch_layouts,
    })
}

fn collect_expr_vals(expr: &seismic_loop_ir::PureExpr, vals: &mut HashSet<ValId>) {
    use seismic_loop_ir::PureExpr;
    match expr {
        PureExpr::Val(v) => {
            vals.insert(*v);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_expr_vals(arg, vals),
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_expr_vals(a, vals);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_expr_vals(lhs, vals);
            collect_expr_vals(rhs, vals);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_expr_vals(a, vals);
            collect_expr_vals(b, vals);
            collect_expr_vals(c, vals);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_expr_vals(cond, vals);
            collect_expr_vals(then_val, vals);
            collect_expr_vals(else_val, vals);
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
    }
}

fn collect_sym_vals(sym: &SymExpr, vals: &mut HashSet<ValId>) {
    match sym {
        SymExpr::Param(v) => {
            vals.insert(*v);
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            collect_sym_vals(a, vals);
            collect_sym_vals(b, vals);
        }
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
    }
}

fn collect_region_value_refs(
    rv: &seismic_loop_ir::RegionValue,
    vals: &mut HashSet<ValId>,
    tensors: &mut HashSet<TensorId>,
) {
    use seismic_loop_ir::RegionValue;
    match rv {
        RegionValue::Scalar(e, _) => collect_expr_vals(e, vals),
        RegionValue::Tensor(t) => {
            tensors.insert(*t);
        }
        RegionValue::Tuple(items) => {
            for item in items {
                collect_region_value_refs(item, vals, tensors);
            }
        }
    }
}

fn collect_stmt_refs(stmt: &Stmt, vals: &mut HashSet<ValId>, tensors: &mut HashSet<TensorId>) {
    match stmt {
        Stmt::Let { dst, expr, .. } => {
            vals.insert(*dst);
            collect_expr_vals(expr, vals);
        }
        Stmt::DivRem { dst, lhs, rhs, .. } => {
            vals.insert(*dst);
            collect_expr_vals(lhs, vals);
            collect_expr_vals(rhs, vals);
        }
        Stmt::Load {
            dst,
            tensor,
            indices,
            ..
        } => {
            vals.insert(*dst);
            tensors.insert(*tensor);
            for idx in indices {
                collect_expr_vals(idx, vals);
            }
        }
        Stmt::Store {
            tensor,
            indices,
            value,
            ..
        } => {
            tensors.insert(*tensor);
            for idx in indices {
                collect_expr_vals(idx, vals);
            }
            collect_expr_vals(value, vals);
        }
        Stmt::Atomic {
            dst_val,
            tensor,
            indices,
            args,
            ..
        } => {
            vals.insert(*dst_val);
            tensors.insert(*tensor);
            for idx in indices {
                collect_expr_vals(idx, vals);
            }
            for a in args {
                collect_expr_vals(a, vals);
            }
        }
        Stmt::Repack {
            src,
            dst,
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            tensors.insert(*src);
            tensors.insert(*dst);
            for idx in src_batch_indices {
                collect_expr_vals(idx, vals);
            }
            if let Some(off) = src_byte_offset {
                collect_expr_vals(off, vals);
            }
            for idx in dst_batch_indices {
                collect_expr_vals(idx, vals);
            }
            if let Some(ru) = row_unit {
                collect_expr_vals(ru, vals);
            }
            collect_expr_vals(k_unit, vals);
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            collect_sym_vals(start, vals);
            collect_sym_vals(end, vals);
            collect_sym_vals(step, vals);
            for (v, _, init, next) in carries {
                vals.insert(*v);
                collect_expr_vals(init, vals);
                collect_expr_vals(next, vals);
            }
            collect_block_refs(body, vals, tensors);
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            for (v, _, init, next) in carries {
                vals.insert(*v);
                collect_expr_vals(init, vals);
                collect_expr_vals(next, vals);
            }
            collect_block_refs(cond_block, vals, tensors);
            collect_expr_vals(cond, vals);
            collect_block_refs(body, vals, tensors);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            collect_expr_vals(cond, vals);
            collect_block_refs(then_block, vals, tensors);
            collect_block_refs(else_block, vals, tensors);
            for (param, t_val, e_val) in joins {
                if let RegionParam::Scalar(v, _) = param {
                    vals.insert(*v);
                }
                collect_region_value_refs(t_val, vals, tensors);
                collect_region_value_refs(e_val, vals, tensors);
            }
        }
        Stmt::Check { cond, .. } => collect_expr_vals(cond, vals),
        Stmt::Return { value } => collect_region_value_refs(value, vals, tensors),
    }
}

fn collect_block_refs(block: &Block, vals: &mut HashSet<ValId>, tensors: &mut HashSet<TensorId>) {
    for (_, stmt) in &block.stmts {
        collect_stmt_refs(stmt, vals, tensors);
    }
    for y in &block.yields {
        collect_region_value_refs(y, vals, tensors);
    }
}

/// Populate `ctx` (`tensor_ordinals`, `extent_params`, `param_words`) to match
/// `seismic-runtime`'s exact `native::abi` buffer and argument-word layout:
///
/// - Bound buffer ordinals: every non-host tensor parameter in schema order,
///   then every tensor result in schema order, then any dedicated indirect
///   command scratch buffers, then `scratch_workspace` (sized and offset
///   directly from [`CompiledArtifact::dag_scratch_plans`]).
/// - Argument words (`abi::encode_words`): every `schema.dimensions()` word,
///   then each parameter (tensor extents followed by strides; 1 word per
///   scalar/index; 2 words per range), then each tensor result's extents and
///   strides.
/// Number of lifted `LoopProgram::params` slots consumed by a schema parameter.
///
/// Single authority shared by [`finalize_program_coherence_pre_schedule`] and
/// [`populate_abi_lowering_context`] so `param_cursor` can never desync across
/// `Tensor`, `Scalar`, `Index` (+1), and `Range` (+2) parameters.
fn schema_param_lifted_slot_count(kind: &ParameterKind) -> usize {
    match kind {
        ParameterKind::Tensor { .. }
        | ParameterKind::Scalar { .. }
        | ParameterKind::Index { .. } => 1,
        ParameterKind::Range { .. } => 2,
    }
}

/// Propagate all caller/ABI coherence declarations (`record_param_names`,
/// `record_result_ordinals`, `record_port_tensors`, `tensor_coherence`,
/// `awaited_tensors`) plus static system-scope sync tensor discovery onto
/// `program.tensors` BEFORE Layer 3 scheduling.
fn finalize_program_coherence_pre_schedule(
    entry: &LogicalEntry,
    program: &mut LoopProgram,
    lowering_ctx: &LoweringContext,
) {
    let mut external_promotions: Vec<(TensorId, seismic_loop_ir::StorageAccess)> = Vec::new();
    let schema = entry.schema();

    let mut param_cursor = 0usize;
    for param in schema.parameters() {
        if matches!(param.kind, ParameterKind::Tensor { .. }) {
            if let Some(&RegionParam::Tensor(tid)) = program.params.get(param_cursor) {
                if lowering_ctx.abi.record_param_names.contains(&param.name) {
                    external_promotions.push((tid, seismic_loop_ir::StorageAccess::HostRead));
                }
            }
        }
        param_cursor += schema_param_lifted_slot_count(&param.kind);
    }

    if !lowering_ctx.abi.record_result_ordinals.is_empty() {
        let mut result_tensors = Vec::new();
        collect_result_tensors(&program.result, &mut result_tensors);
        let mut result_tensor_idx = 0usize;
        for (result_ordinal, result) in schema.results().iter().enumerate() {
            if matches!(result.kind, ResultKind::Tensor { .. }) {
                if let Some(&tid) = result_tensors.get(result_tensor_idx) {
                    if lowering_ctx
                        .abi
                        .record_result_ordinals
                        .contains(&(result_ordinal as u32))
                    {
                        external_promotions
                            .push((tid, seismic_loop_ir::StorageAccess::HostWrite));
                    }
                }
                result_tensor_idx += 1;
            }
        }
    }

    for &tid in &lowering_ctx.abi.record_port_tensors {
        external_promotions.push((tid, seismic_loop_ir::StorageAccess::HostRead));
    }
    for (&tid, &coh) in &lowering_ctx.abi.tensor_coherence {
        match coh {
            seismic_codegen::StorageCoherence::HostVisible => {
                external_promotions.push((tid, seismic_loop_ir::StorageAccess::HostRead));
            }
            seismic_codegen::StorageCoherence::Awaited => {
                external_promotions.push((tid, seismic_loop_ir::StorageAccess::Awaited));
            }
            seismic_codegen::StorageCoherence::DeviceLocal => {}
        }
    }
    for &tid in &lowering_ctx.abi.awaited_tensors {
        external_promotions.push((tid, seismic_loop_ir::StorageAccess::Awaited));
    }

    program.finalize_coherence(external_promotions);
}

fn populate_abi_lowering_context(
    entry_name: &str,
    entry: &LogicalEntry,
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    kernels: &[&ScheduledKernel],
    indirect_command_tensors: &HashSet<TensorId>,
    ctx: &mut LoweringContext,
) -> Result<CompiledAbiLayout, CompileBridgeError> {
    let schema = entry.schema();
    let arena = entry.arena();

    let dim_names: HashMap<SymbolId, String> = schema
        .dimensions()
        .iter()
        .map(|d| (d.symbol, d.name.clone()))
        .collect();
    let mut param_symbol_names: HashMap<SymbolId, String> = HashMap::new();
    for param in schema.parameters() {
        match &param.kind {
            ParameterKind::Scalar { symbol, .. } | ParameterKind::Index { symbol, .. } => {
                param_symbol_names.insert(*symbol, param.name.clone());
            }
            _ => {}
        }
    }

    let mut extent_nat_exprs = HashMap::new();
    let mut param_nat_exprs = HashMap::new();
    let mut tensor_param_names = HashMap::new();
    let mut scratch_tensor_names = HashMap::new();
    let mut slab_tensor_params: Vec<(TensorId, String, Option<seismic_lang::ids::ParameterId>)> =
        Vec::new();
    let mut scalar_param_words: HashMap<seismic_lang::ids::ParameterId, usize> = HashMap::new();
    let mut external_schema_buffer_ordinals: HashMap<TensorId, usize> = HashMap::new();
    let mut next_schema_buf_ord = 0usize;
    let mut next_buf_ord = 0usize;
    let mut next_word = schema.dimensions().len();
    let mut param_cursor = 0usize;

    for param in schema.parameters() {
        match &param.kind {
            ParameterKind::Tensor { access, axes, .. } => {
                let Some(&RegionParam::Tensor(tid)) = program.params.get(param_cursor) else {
                    return Err(CompileBridgeError::AbiMismatch {
                        entry_name: entry_name.to_string(),
                        detail: format!(
                            "schema tensor parameter `{}` at cursor {param_cursor} does not match lifted program.params (len={}, got={:?})",
                            param.name,
                            program.params.len(),
                            program.params.get(param_cursor)
                        ),
                    });
                };
                param_cursor += schema_param_lifted_slot_count(&param.kind);
                let schema_ord = next_schema_buf_ord;
                next_schema_buf_ord += 1;
                if !matches!(access, TensorAccess::Host { .. }) {
                    ctx.abi.tensor_ordinals.entry(tid).or_insert(next_buf_ord);
                    ctx.abi.tensor_origin_aligned_16b.insert(tid);
                    external_schema_buffer_ordinals.insert(tid, schema_ord);
                    tensor_param_names.insert(tid, param.name.clone());
                    next_buf_ord += 1;
                }
                if let PortBinding::Slab { rows_per_slab } = param.binding {
                    slab_tensor_params.push((tid, param.name.clone(), rows_per_slab));
                }
                if ctx.abi.record_param_names.contains(&param.name) {
                    ctx.abi.record_port_tensors.insert(tid);
                }
                for (axis_idx, &nat_expr) in axes.iter().enumerate() {
                    ctx.abi.extent_params
                        .entry((tid, axis_idx))
                        .or_insert(next_word + axis_idx);
                    ctx.abi.stride_params
                        .entry((tid, axis_idx))
                        .or_insert(next_word + axes.len() + axis_idx);
                    if let Some(native_nat) =
                        nat_expr_to_native_nat(arena, nat_expr, &dim_names, &param_symbol_names)
                    {
                        extent_nat_exprs.insert((tid, axis_idx), native_nat);
                    }
                }
                next_word += axes.len() * 2;
            }
            ParameterKind::Scalar { .. } => {
                let Some(&RegionParam::Scalar(vid, _)) = program.params.get(param_cursor) else {
                    return Err(CompileBridgeError::AbiMismatch {
                        entry_name: entry_name.to_string(),
                        detail: format!(
                            "schema scalar parameter `{}` at cursor {param_cursor} does not match lifted program.params (len={}, got={:?})",
                            param.name,
                            program.params.len(),
                            program.params.get(param_cursor)
                        ),
                    });
                };
                param_cursor += schema_param_lifted_slot_count(&param.kind);
                let word_idx = *ctx.abi.param_words.entry(vid).or_insert(next_word);
                scalar_param_words.insert(param.id, word_idx);
                param_nat_exprs.insert(vid, NativeNatExpr::Parameter(param.name.clone()));
                next_word += 1;
            }
            ParameterKind::Index { .. } => {
                let Some(&RegionParam::Scalar(vid, _)) = program.params.get(param_cursor) else {
                    return Err(CompileBridgeError::AbiMismatch {
                        entry_name: entry_name.to_string(),
                        detail: format!(
                            "schema index parameter `{}` at cursor {param_cursor} does not match lifted program.params (len={}, got={:?})",
                            param.name,
                            program.params.len(),
                            program.params.get(param_cursor)
                        ),
                    });
                };
                param_cursor += schema_param_lifted_slot_count(&param.kind);
                ctx.abi.param_words.entry(vid).or_insert(next_word);
                param_nat_exprs.insert(vid, NativeNatExpr::Parameter(param.name.clone()));
                next_word += 1;
            }
            ParameterKind::Range { .. } => {
                let Some(&RegionParam::Scalar(sv, _)) = program.params.get(param_cursor) else {
                    return Err(CompileBridgeError::AbiMismatch {
                        entry_name: entry_name.to_string(),
                        detail: format!(
                            "schema range start parameter `{}` at cursor {param_cursor} does not match lifted program.params (len={}, got={:?})",
                            param.name,
                            program.params.len(),
                            program.params.get(param_cursor)
                        ),
                    });
                };
                let Some(&RegionParam::Scalar(ev, _)) = program.params.get(param_cursor + 1) else {
                    return Err(CompileBridgeError::AbiMismatch {
                        entry_name: entry_name.to_string(),
                        detail: format!(
                            "schema range end parameter `{}` at cursor {} does not match lifted program.params (len={}, got={:?})",
                            param.name,
                            param_cursor + 1,
                            program.params.len(),
                            program.params.get(param_cursor + 1)
                        ),
                    });
                };
                param_cursor += schema_param_lifted_slot_count(&param.kind);
                ctx.abi.param_words.entry(sv).or_insert(next_word);
                ctx.abi.param_words.entry(ev).or_insert(next_word + 1);
                next_word += 2;
            }
        }
    }
    if param_cursor != program.params.len() {
        return Err(CompileBridgeError::AbiMismatch {
            entry_name: entry_name.to_string(),
            detail: format!(
                "lifted program has {} params but schema consumed {param_cursor}",
                program.params.len()
            ),
        });
    }

    // Single-owner `PortBinding::Slab { rows_per_slab }` -> physical param word
    // resolution. Schema-declared `rows_per_slab: Some(param_id)` (authored via
    // `&slab(rows_param)`) is the sole authority; caller-supplied
    // `LoweringContext::slab_rows_words` may never override or bypass it, may
    // never target a non-slab tensor, and is only consulted for synthetic
    // unlinked `rows_per_slab: None` ports.
    let mut resolved_slab_rows_words: HashMap<TensorId, usize> =
        HashMap::with_capacity(slab_tensor_params.len());
    for &(tid, _, _) in &slab_tensor_params {
        ctx.abi.slab_tensors.insert(tid);
    }
    for (&caller_tid, &caller_word) in &ctx.abi.slab_rows_words {
        if !ctx.abi.slab_tensors.contains(&caller_tid) {
            return Err(CompileBridgeError::AbiMismatch {
                entry_name: entry_name.to_string(),
                detail: format!(
                    "LoweringContext::slab_rows_words specifies word {caller_word} for non-slab tensor {caller_tid:?}"
                ),
            });
        }
    }
    let mut body_tensors: Option<HashSet<TensorId>> = None;
    for (tid, param_name, rows_per_slab) in slab_tensor_params {
        if let Some(rows_param_id) = rows_per_slab {
            let Some(&word_idx) = scalar_param_words.get(&rows_param_id) else {
                return Err(CompileBridgeError::AbiMismatch {
                    entry_name: entry_name.to_string(),
                    detail: format!(
                        "PortBinding::Slab for `{param_name}` ({tid:?}) references unmapped rows_per_slab parameter {rows_param_id:?}"
                    ),
                });
            };
            if let Some(&existing) = ctx.abi.slab_rows_words.get(&tid) {
                if existing != word_idx {
                    return Err(CompileBridgeError::AbiMismatch {
                        entry_name: entry_name.to_string(),
                        detail: format!(
                            "conflicting rows_per_slab binding for `{param_name}` ({tid:?}): schema PortBinding::Slab specifies word {word_idx}, LoweringContext::slab_rows_words specifies word {existing}"
                        ),
                    });
                }
            }
            resolved_slab_rows_words.insert(tid, word_idx);
        } else if let Some(&caller_word) = ctx.abi.slab_rows_words.get(&tid) {
            resolved_slab_rows_words.insert(tid, caller_word);
        } else {
            let referenced = body_tensors.get_or_insert_with(|| {
                let mut vals = HashSet::new();
                let mut tensors = HashSet::new();
                collect_block_refs(&program.body, &mut vals, &mut tensors);
                collect_region_value_refs(&program.result, &mut vals, &mut tensors);
                tensors
            });
            if referenced.contains(&tid) {
                return Err(CompileBridgeError::AbiMismatch {
                    entry_name: entry_name.to_string(),
                    detail: format!(
                        "unlinked PortBinding::Slab parameter `{param_name}` ({tid:?}) has no explicit `rows_per_slab` binding in schema (`&slab(rows_param)`) or LoweringContext::slab_rows_words"
                    ),
                });
            }
        }
    }
    ctx.abi.slab_rows_words = resolved_slab_rows_words;

    let mut result_tensors = Vec::new();
    collect_result_tensors(&program.result, &mut result_tensors);
    let mut result_tensor_idx = 0usize;
    for (result_ordinal, result) in schema.results().iter().enumerate() {
        if let ResultKind::Tensor { axes, .. } = &result.kind {
            let schema_ord = next_schema_buf_ord;
            next_schema_buf_ord += 1;
            if let Some(&tid) = result_tensors.get(result_tensor_idx) {
                ctx.abi.tensor_ordinals.entry(tid).or_insert(next_buf_ord);
                ctx.abi.tensor_origin_aligned_16b.insert(tid);
                external_schema_buffer_ordinals.insert(tid, schema_ord);
                if ctx.abi.record_result_ordinals.contains(&(result_ordinal as u32)) {
                    ctx.abi.record_port_tensors.insert(tid);
                }
                for (axis_idx, &nat_expr) in axes.iter().enumerate() {
                    ctx.abi.extent_params
                        .entry((tid, axis_idx))
                        .or_insert(next_word + axis_idx);
                    ctx.abi.stride_params
                        .entry((tid, axis_idx))
                        .or_insert(next_word + axes.len() + axis_idx);
                    if let Some(native_nat) =
                        nat_expr_to_native_nat(arena, nat_expr, &dim_names, &param_symbol_names)
                    {
                        extent_nat_exprs.insert((tid, axis_idx), native_nat);
                    }
                }
            }
            result_tensor_idx += 1;
            next_buf_ord += 1;
            next_word += axes.len() * 2;
        }
    }

    // Derive GPU scratch membership positively from owned internal intermediate
    // allocations actually referenced by the scheduled launches or indirect
    // dispatch grids — never via a negative filter over `program.tensors`, so
    // unbound host-only / metadata / elided declarations can never be swept
    // into GPU workspace.
    let kernel_refs = collect_all_kernel_refs(kernels, ctx);
    let mut gpu_referenced_tensors: HashSet<TensorId> = indirect_command_tensors.clone();
    for (_, tensors) in &kernel_refs {
        gpu_referenced_tensors.extend(tensors.iter().copied());
    }
    let param_tids: HashSet<TensorId> = program
        .params
        .iter()
        .filter_map(|p| match p {
            RegionParam::Tensor(tid) => Some(*tid),
            RegionParam::Scalar(..) => None,
        })
        .collect();
    let result_tids: HashSet<TensorId> = result_tensors.iter().copied().collect();
    let scratch_decls: Vec<&seismic_loop_ir::TensorDecl> = program
        .tensors
        .iter()
        .filter(|decl| {
            decl.role == seismic_loop_ir::TensorRole::Scratch
                && gpu_referenced_tensors.contains(&decl.id)
                && !ctx.abi.tensor_ordinals.contains_key(&decl.id)
                && !param_tids.contains(&decl.id)
                && !result_tids.contains(&decl.id)
        })
        .collect();

    let mut scratch_buffers = Vec::new();
    let is_system_coherent_scratch = |decl: &seismic_loop_ir::TensorDecl| {
        decl.view.access.is_host_visible()
            || ctx
                .abi
                .tensor_coherence
                .get(&decl.id)
                .is_some_and(|c| c.is_system_coherent())
            || ctx.abi.awaited_tensors.contains(&decl.id)
            || ctx.abi.record_port_tensors.contains(&decl.id)
    };
    let (dedicated_scratch_decls, packed_scratch_decls): (Vec<_>, Vec<_>) = scratch_decls
        .into_iter()
        .partition(|decl| {
            indirect_command_tensors.contains(&decl.id) || is_system_coherent_scratch(decl)
        });

    let mut excluded_workspace_tensors = indirect_command_tensors.clone();
    // Give each scratch tensor referenced by `DispatchGrid::Indirect` or
    // requiring system coherence (`HostRead`/`HostWrite`/`Awaited`) its own
    // dedicated scratch buffer at byte offset 0 so indirect grids have zero
    // workspace offset ambiguity and system-coherent scratch can never
    // contaminate `DeviceLocal` packed scratch on the shared `workspace_ord`.
    for decl in dedicated_scratch_decls {
        let is_indirect = indirect_command_tensors.contains(&decl.id);
        excluded_workspace_tensors.insert(decl.id);
        let scratch_ord = next_buf_ord;
        next_buf_ord += 1;
        ctx.abi.tensor_ordinals.insert(decl.id, scratch_ord);
        ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        ctx.abi.tensor_byte_offsets
            .insert(decl.id, seismic_loop_ir::SymExpr::Const(0));

        for (axis_idx, ext) in decl.view.extents.iter().enumerate() {
            if is_indirect {
                let ext_nat = sym_expr_to_native_nat_with(
                    entry_name,
                    ext,
                    &extent_nat_exprs,
                    &param_nat_exprs,
                )?;
                extent_nat_exprs.insert((decl.id, axis_idx), ext_nat);
            } else if let Ok(ext_nat) = sym_expr_to_native_nat_with(
                entry_name,
                ext,
                &extent_nat_exprs,
                &param_nat_exprs,
            ) {
                extent_nat_exprs.insert((decl.id, axis_idx), ext_nat);
            }
        }

        let aligned_size = scratch_slice_bytes(program, decl).map_err(|detail| {
            CompileBridgeError::Codegen {
                entry_name: entry_name.to_string(),
                kernel_index: 0,
                detail,
            }
        })?;
        let total_bytes = sym_expr_to_native_nat_with(
            entry_name,
            &aligned_size,
            &extent_nat_exprs,
            &param_nat_exprs,
        )?;
        let name = if is_indirect {
            format!("indirect_grid_t{}", decl.id.0)
        } else {
            format!("coherent_scratch_t{}", decl.id.0)
        };
        scratch_tensor_names.insert(decl.id, name.clone());
        scratch_buffers.push((name, total_bytes));
    }

    for decl in &packed_scratch_decls {
        for (axis_idx, ext) in decl.view.extents.iter().enumerate() {
            // Loop-local dynamic scratch extents (e.g., `hi - lo` inside `attention_update`)
            // are bounded by `scratch_slice_bytes` during workspace planning; skip inserting
            // non-host-resolvable extents here while keeping dispatch-grid and workspace-total
            // lowering strictly fail-closed.
            if let Ok(ext_nat) = sym_expr_to_native_nat_with(
                entry_name,
                ext,
                &extent_nat_exprs,
                &param_nat_exprs,
            ) {
                extent_nat_exprs.insert((decl.id, axis_idx), ext_nat);
            }
        }
    }

    let workspace = plan_scratch_workspace_from_artifact_with_refs(
        program,
        artifact,
        kernels,
        &packed_scratch_decls,
        &excluded_workspace_tensors,
        &kernel_refs,
        next_buf_ord,
        ctx,
    )
    .map_err(|err| match err {
        CompileBridgeError::UnsupportedIndirectGrid {
            command_tensor,
            producer_step,
            detail,
            ..
        } => CompileBridgeError::UnsupportedIndirectGrid {
            entry_name: entry_name.to_string(),
            command_tensor,
            producer_step,
            detail,
        },
        CompileBridgeError::Codegen {
            kernel_index,
            detail,
            ..
        } => CompileBridgeError::Codegen {
            entry_name: entry_name.to_string(),
            kernel_index,
            detail,
        },
        other => other,
    })?;
    if workspace.workspace_allocated {
        next_buf_ord += 1;
        let total_bytes = sym_expr_to_native_nat_with(
            entry_name,
            &workspace.workspace_total_bytes,
            &extent_nat_exprs,
            &param_nat_exprs,
        )?;
        scratch_buffers.push(("scratch_workspace".to_string(), total_bytes));
    }

    debug_assert_eq!(next_word, crate::native::abi::word_count(schema));

    Ok(CompiledAbiLayout {
        bound_buffers: next_buf_ord,
        word_count: next_word,
        extent_nat_exprs,
        param_nat_exprs,
        tensor_param_names,
        scratch_tensor_names,
        scratch_buffers,
        launch_scratch_layouts: workspace.launch_scratch_layouts,
        external_schema_buffer_ordinals,
    })
}

pub(crate) fn sym_expr_to_native_nat_with(
    entry_name: &str,
    expr: &seismic_loop_ir::SymExpr,
    extent_nat_exprs: &HashMap<(TensorId, usize), NativeNatExpr>,
    param_nat_exprs: &HashMap<ValId, NativeNatExpr>,
) -> Result<NativeNatExpr, CompileBridgeError> {
    use seismic_loop_ir::SymExpr;
    match expr {
        SymExpr::Const(v) => Ok(NativeNatExpr::Constant((*v).max(0) as u64)),
        SymExpr::Add(a, b) => Ok(NativeNatExpr::Add(
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                a,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                b,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
        )),
        SymExpr::Sub(a, b) => Ok(NativeNatExpr::Sub(
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                a,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                b,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
        )),
        SymExpr::Mul(a, b) => Ok(NativeNatExpr::Mul(
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                a,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                b,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
        )),
        SymExpr::FloorDiv(a, b) => Ok(NativeNatExpr::Div(
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                a,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                b,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
        )),
        SymExpr::CeilDiv(a, b) => Ok(NativeNatExpr::CeilDiv(
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                a,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                b,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
        )),
        SymExpr::Max(a, b) => Ok(NativeNatExpr::Max(
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                a,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                b,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
        )),
        SymExpr::Min(a, b) => Ok(NativeNatExpr::Min(
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                a,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
            Box::new(sym_expr_to_native_nat_with(
                entry_name,
                b,
                extent_nat_exprs,
                param_nat_exprs,
            )?),
        )),
        SymExpr::Extent { tensor, axis } => extent_nat_exprs
            .get(&(*tensor, *axis))
            .cloned()
            .ok_or_else(|| CompileBridgeError::AbiMismatch {
                entry_name: entry_name.to_string(),
                detail: format!(
                    "unresolved symbolic extent for {tensor:?} axis {axis} in host NativeNatExpr lowering"
                ),
            }),
        SymExpr::Param(vid) => param_nat_exprs
            .get(vid)
            .cloned()
            .ok_or_else(|| CompileBridgeError::AbiMismatch {
                entry_name: entry_name.to_string(),
                detail: format!(
                    "unresolved symbolic parameter {vid:?} in host NativeNatExpr lowering"
                ),
            }),
        SymExpr::Axis(aid) => Err(CompileBridgeError::AbiMismatch {
            entry_name: entry_name.to_string(),
            detail: format!(
                "loop axis {aid:?} cannot appear in host-side NativeNatExpr (dispatch grid or scratch allocation)"
            ),
        }),
    }
}

fn collect_result_tensors(val: &RegionValue, out: &mut Vec<TensorId>) {
    match val {
        RegionValue::Tensor(tid) => out.push(*tid),
        RegionValue::Tuple(items) => {
            for item in items {
                collect_result_tensors(item, out);
            }
        }
        RegionValue::Scalar(_, _) => {}
    }
}

fn nat_expr_to_native_nat(
    arena: &ExprArena,
    nat: NatExpr,
    dim_names: &HashMap<SymbolId, String>,
    param_symbol_names: &HashMap<SymbolId, String>,
) -> Option<NativeNatExpr> {
    any_expr_to_native_nat(arena, AnyExpr::Nat(nat), dim_names, param_symbol_names)
}

fn any_expr_to_native_nat(
    arena: &ExprArena,
    expr: AnyExpr,
    dim_names: &HashMap<SymbolId, String>,
    param_symbol_names: &HashMap<SymbolId, String>,
) -> Option<NativeNatExpr> {
    match arena.view(expr) {
        NodeView::NatConst(v) => Some(NativeNatExpr::Constant(v)),
        NodeView::IntConst(v) if v >= 0 => Some(NativeNatExpr::Constant(v as u64)),
        NodeView::Symbol(sym) => {
            if let Some(name) = dim_names.get(&sym) {
                Some(NativeNatExpr::Dimension(name.clone()))
            } else {
                param_symbol_names
                    .get(&sym)
                    .map(|name| NativeNatExpr::Parameter(name.clone()))
            }
        }
        NodeView::Unary {
            op: UnaryOp::NatFromInt | UnaryOp::IntFromNat | UnaryOp::IntFromScalar,
            operand,
        } => any_expr_to_native_nat(arena, operand, dim_names, param_symbol_names),
        NodeView::Binary { op, lhs, rhs } => {
            let l = any_expr_to_native_nat(arena, lhs, dim_names, param_symbol_names)?;
            let r = any_expr_to_native_nat(arena, rhs, dim_names, param_symbol_names)?;
            match op {
                BinaryOp::Add => Some(NativeNatExpr::Add(Box::new(l), Box::new(r))),
                BinaryOp::Sub => Some(NativeNatExpr::Sub(Box::new(l), Box::new(r))),
                BinaryOp::Mul => Some(NativeNatExpr::Mul(Box::new(l), Box::new(r))),
                BinaryOp::Div => Some(NativeNatExpr::Div(Box::new(l), Box::new(r))),
                BinaryOp::CeilDiv => Some(NativeNatExpr::CeilDiv(Box::new(l), Box::new(r))),
                BinaryOp::Rem => Some(NativeNatExpr::Rem(Box::new(l), Box::new(r))),
                BinaryOp::Min => Some(NativeNatExpr::Min(Box::new(l), Box::new(r))),
                BinaryOp::Max => Some(NativeNatExpr::Max(Box::new(l), Box::new(r))),
                BinaryOp::AlignUp => Some(NativeNatExpr::Mul(
                    Box::new(NativeNatExpr::CeilDiv(Box::new(l), Box::new(r.clone()))),
                    Box::new(r),
                )),
                _ => None,
            }
        }
        NodeView::Nary {
            op: NaryOp::Product,
            operands,
        } => {
            let mut acc: Option<NativeNatExpr> = None;
            for &op in operands {
                let term = any_expr_to_native_nat(arena, op, dim_names, param_symbol_names)?;
                acc = Some(match acc {
                    None => term,
                    Some(prev) => NativeNatExpr::Mul(Box::new(prev), Box::new(term)),
                });
            }
            Some(acc.unwrap_or(NativeNatExpr::Constant(1)))
        }
        _ => None,
    }
}

/// Typed lowered kernel payload distinguishing source-text backends (CUDA PTX,
/// Metal MSL, CPU SIMD) from binary SPIR-V word streams (zero hex-text wire format).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramPayload {
    Text(String),
    SpirvWords(Vec<u32>),
}

impl ProgramPayload {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::SpirvWords(_) => None,
        }
    }

    pub fn as_spirv_words(&self) -> Option<&[u32]> {
        match self {
            Self::SpirvWords(w) => Some(w.as_slice()),
            Self::Text(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoweredKernelSource {
    pub payload: ProgramPayload,
    pub source: ProgramSource,
    pub spirv_words: Option<Vec<u32>>,
    pub cpu_c_source: Option<CpuKernelCSource>,
    pub dynamic_smem_bytes: u32,
    pub used_origin_aligned_16b: HashSet<TensorId>,
}

fn resolve_admit_quantized_act_i8(
    target: &TargetContext,
    caps: TargetCapabilities,
    resolved_policy: &seismic_codegen::lower::LoweringPolicy,
    effective_admit: AdmitContract,
    entry_targets: &[seismic_lang::precision::ObservableTarget],
    entry_provenance: &DeclaredProvenance,
) -> bool {
    let target_supports_s8_mma = target
        .supported_mmas
        .iter()
        .any(|m| m.a == MmaElem::S8 && m.b == MmaElem::S8 && m.acc == MmaElem::S32);
    let backend_supports_i8_quant_act =
        matches!(caps.backend, BackendTarget::Cpu { .. }) || target_supports_s8_mma;
    backend_supports_i8_quant_act
        && resolved_policy
            .quant_accum_admission
            .admits_i8_activation_quant(effective_admit)
        && resolved_policy
            .precision
            .allows_i8_activation_quant_for(entry_targets, entry_provenance)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_kernel_to_source(
    backend: BackendTarget,
    codegen_floor: BackendCodegenFloor,
    kernel: &ScheduledKernel,
    ctx: &LoweringContext,
    launch_scratch: Option<&LaunchScratchLayout>,
    direct_abi: DirectLaunchAbi,
    symbol: &str,
    entry_name: &str,
    kernel_index: usize,
) -> Result<LoweredKernelSource, CompileBridgeError> {
    let entry = ProgramEntry {
        symbol: symbol.to_string(),
        group_size: Some(kernel.block()),
        constants: Vec::new(),
    };

    match backend {
        BackendTarget::Cuda { sm_arch, .. } => {
            let ptx_target = codegen_floor.resolve_ptx_target(sm_arch);
            let emitter = PtxEmitter::new(ptx_target, symbol, direct_abi);
            let report = lower_scheduled_kernel_with_scratch(&emitter, kernel, ctx, launch_scratch)
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            let module = emitter
                .try_finish_module()
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            Ok(LoweredKernelSource {
                payload: ProgramPayload::Text(module.ptx.clone()),
                source: ProgramSource {
                    text: module.ptx,
                    entries: vec![entry],
                },
                spirv_words: None,
                cpu_c_source: None,
                dynamic_smem_bytes: module.signature.dynamic_smem_bytes,
                used_origin_aligned_16b: report.used_origin_aligned_16b,
            })
        }
        BackendTarget::Metal { gpu_family, .. } => {
            let version = codegen_floor.resolve_msl_version(gpu_family);
            let emitter = MslEmitter::new(version, symbol, direct_abi);
            let report = lower_scheduled_kernel_with_scratch(&emitter, kernel, ctx, launch_scratch)
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            let text = emitter
                .try_finish()
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            // MslEmitter always declares a static `threadgroup uint8_t smem_arena[N];`
            // inside the kernel body; passing nonzero `threadgroup_bytes` at launch
            // would double-allocate threadgroup memory.
            Ok(LoweredKernelSource {
                payload: ProgramPayload::Text(text.clone()),
                source: ProgramSource {
                    text,
                    entries: vec![entry],
                },
                spirv_words: None,
                cpu_c_source: None,
                dynamic_smem_bytes: 0,
                used_origin_aligned_16b: report.used_origin_aligned_16b,
            })
        }
        BackendTarget::Vulkan {
            subgroup_size,
            has_coop_mat,
            has_int_dot,
            has_bf16,
            ..
        } => {
            let spirv_target = codegen_floor.resolve_spirv_target(
                subgroup_size,
                has_coop_mat,
                has_int_dot,
                has_bf16,
            );
            // `seismic_vulkan::formation::DirectModule` binds SPIR-V entry point `c"main"`.
            let emitter = SpirvEmitter::new(spirv_target, "main", direct_abi)
                .with_s8_coop_mat_saturating(codegen_floor.vulkan_s8_coop_mat_saturating);
            let report = lower_scheduled_kernel_with_scratch(&emitter, kernel, ctx, launch_scratch)
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            let module = emitter.try_finish().map_err(|detail| CompileBridgeError::Codegen {
                entry_name: entry_name.to_string(),
                kernel_index,
                detail,
            })?;
            // Register raw binary SPIR-V words under their SHA-256 content key so
            // `ProgramFormer<VulkanSpirvToolchain>` keys artifacts deterministically
            // without ever hex-encoding or hex-decoding SPIR-V words.
            let content_key = register_spirv_words(&module.words);
            // SpirvEmitter always declares static `Workgroup` storage arrays.
            Ok(LoweredKernelSource {
                payload: ProgramPayload::SpirvWords(module.words.clone()),
                source: ProgramSource {
                    text: content_key,
                    entries: vec![entry],
                },
                spirv_words: Some(module.words),
                cpu_c_source: None,
                dynamic_smem_bytes: 0,
                used_origin_aligned_16b: report.used_origin_aligned_16b,
            })
        }
        BackendTarget::Cpu { .. } => {
            let isa = cpu_isa_from_backend(backend)?;
            let emitter = CpuSimdEmitter::new(isa, symbol);
            let report = lower_scheduled_kernel_with_scratch(&emitter, kernel, ctx, launch_scratch)
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            let text = emitter
                .try_finish()
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            let c_source = emitter
                .try_finish_c_source()
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            let cpu_c_source = Some(CpuKernelCSource {
                c_entry_name: emitter.c_entry_name(),
                c_source,
            });
            Ok(LoweredKernelSource {
                payload: ProgramPayload::Text(text.clone()),
                source: ProgramSource {
                    text,
                    entries: vec![entry],
                },
                spirv_words: None,
                cpu_c_source,
                dynamic_smem_bytes: 0,
                used_origin_aligned_16b: report.used_origin_aligned_16b,
            })
        }
    }
}

/// Process-scoped content-addressed registry of raw binary SPIR-V modules keyed
/// by `"spirv-sha256:<hex>"`. Eliminates hex-encoding/decoding of SPIR-V words
/// in [`ProgramSource::text`] while preserving deterministic cross-process cache
/// keys for [`ProgramFormer`].
static SPIRV_WORD_REGISTRY: LazyLock<RwLock<HashMap<String, Arc<[u32]>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

pub(crate) fn spirv_words_content_key(words: &[u32]) -> String {
    let mut digest = Sha256::new();
    digest.update(b"seismic-spirv-binary-v1\0");
    for &w in words {
        digest.update(w.to_le_bytes());
    }
    format!("spirv-sha256:{}", crate::telemetry::hex(&digest.finalize()))
}

pub(crate) fn register_spirv_words(words: &[u32]) -> String {
    let key = spirv_words_content_key(words);
    if let Ok(guard) = SPIRV_WORD_REGISTRY.read() {
        if guard.contains_key(&key) {
            return key;
        }
    }
    if let Ok(mut guard) = SPIRV_WORD_REGISTRY.write() {
        guard.entry(key.clone()).or_insert_with(|| Arc::from(words));
    }
    key
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn lookup_spirv_words(content_key: &str) -> Result<Arc<[u32]>, String> {
    if !content_key.starts_with("spirv-sha256:") {
        return Err(format!(
            "expected binary SPIR-V content key `spirv-sha256:<hex>`, got `{}`",
            &content_key[..content_key.len().min(32)]
        ));
    }
    let guard = SPIRV_WORD_REGISTRY
        .read()
        .map_err(|_| "SPIR-V binary registry lock poisoned".to_string())?;
    guard
        .get(content_key)
        .cloned()
        .ok_or_else(|| format!("binary SPIR-V module not registered for content key `{content_key}`"))
}

fn sanitize_entry_symbol(name: &str) -> String {
    let mut out = String::with_capacity(name.len().max(1));
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

fn clamp_u32(val: u64, min: u32) -> u32 {
    u32::try_from(val).unwrap_or(u32::MAX).max(min)
}

pub fn cuda_target_from_props(
    props: Option<DeviceProperties>,
    compute_capability: Option<(u16, u16)>,
    direct_bulk_launch: bool,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    cuda_target_from_props_with_limits(props, compute_capability, None, direct_bulk_launch, batch_m)
}

fn cuda_target_from_props_with_limits(
    props: Option<DeviceProperties>,
    compute_capability: Option<(u16, u16)>,
    max_blocks_per_multiprocessor: Option<u32>,
    _direct_bulk_launch: bool,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    let floor = BackendFloor(BackendName::Cuda);
    let values: &dyn DeviceValues = match &props {
        Some(p @ DeviceProperties::Cuda(_)) => p,
        _ => &floor,
    };

    let max_threads_per_cta = clamp_u32(values.value("max_group_threads"), 32);
    let threads_per_unit = clamp_u32(values.value("threads_per_unit"), max_threads_per_cta);
    let subgroup_width = clamp_u32(values.value("subgroup_width"), 32);
    let max_ctas_per_sm = max_blocks_per_multiprocessor
        .filter(|&v| v > 0)
        .unwrap_or_else(|| (threads_per_unit / 64).clamp(1, 32));
    let max_smem_bytes_per_cta = clamp_u32(values.value("shared_bytes_per_group"), 4096);
    let max_smem_bytes_per_sm =
        clamp_u32(values.value("shared_bytes_per_unit"), max_smem_bytes_per_cta);
    let max_regs_per_thread = clamp_u32(values.value("registers_per_thread"), 32);
    let max_regs_per_sm = clamp_u32(values.value("registers_per_group"), 16384);
    let reported_fp4_mma = values.value("fp4_mma") != 0;
    // When compute_capability is absent, fall back to conservative SM80 baseline
    // with fp4_mma disabled rather than synthesizing SM120/SM121 from preference flags.
    let (sm_arch, has_nvfp4_mma): (u16, bool) = match compute_capability {
        Some((major, minor)) => {
            let sm = major.saturating_mul(10).saturating_add(minor);
            (sm, sm >= 120 && reported_fp4_mma)
        }
        None => (80, false),
    };
    let has_bf16 = sm_arch >= 80;
    let has_dp4a = sm_arch >= 61;

    let mut supported_mmas = Vec::new();
    if sm_arch >= 70 {
        supported_mmas.push(MmaSpec {
            m: 16,
            n: 8,
            k: if sm_arch >= 80 { 16 } else { 8 },
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        });
    }
    if sm_arch >= 80 {
        supported_mmas.push(MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        });
        supported_mmas.push(MmaSpec {
            m: 16,
            n: 8,
            k: 8,
            a: MmaElem::TF32,
            b: MmaElem::TF32,
            acc: MmaElem::F32,
            block_scaled: false,
        });
        supported_mmas.push(MmaSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        });
    }
    if has_nvfp4_mma {
        supported_mmas.push(SM120_NVFP4_MMA);
    }

    let max_grid_dim = Some([
        clamp_u32(values.value("max_grid_x"), 1),
        clamp_u32(values.value("max_grid_y"), 1),
        clamp_u32(values.value("max_grid_z"), 1),
    ]);
    let target = TargetContext {
        name: format!("cuda-sm{sm_arch}"),
        max_threads_per_cta,
        max_ctas_per_sm,
        max_smem_bytes_per_cta,
        max_smem_bytes_per_sm,
        max_regs_per_thread,
        max_regs_per_sm,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [subgroup_width, subgroup_width],
        supported_mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch,
            has_nvfp4_mma,
            has_dp4a,
            has_bf16,
        },
        batch_m,
    };
    (target, caps)
}

pub fn metal_target_from_props(
    props: Option<DeviceProperties>,
    forms_tensor_operations: bool,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    metal_target_from_props_with_caps(props, forms_tensor_operations, None, batch_m)
}

pub fn metal_target_from_props_with_caps(
    props: Option<DeviceProperties>,
    forms_tensor_operations: bool,
    metal_caps: Option<&MetalDeviceCaps>,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    let floor = BackendFloor(BackendName::Metal);
    let values: &dyn DeviceValues = match &props {
        Some(p @ DeviceProperties::Metal(_)) => p,
        _ => &floor,
    };

    let max_threads_per_cta = clamp_u32(values.value("max_group_threads"), 32);
    let subgroup_width = clamp_u32(values.value("subgroup_width"), 32);
    let max_smem_bytes_per_cta = clamp_u32(values.value("shared_bytes_per_group"), 4096);
    let max_smem_bytes_per_sm =
        clamp_u32(values.value("shared_bytes_per_unit"), max_smem_bytes_per_cta);
    let has_tensor_ops = match metal_caps {
        Some(caps) => caps.forms_tensor_ops,
        None => values.value("tensor_ops") != 0 || forms_tensor_operations,
    };
    let has_bf16 = metal_caps.map_or(true, |caps| caps.has_bf16);
    let gpu_family = if has_tensor_ops { 10 } else { 9 };

    let mut supported_mmas = Vec::new();
    if let Some(caps) = metal_caps {
        // Honor Astra `mr278n #2` / `mb2d5m #3`: only advertise the exact
        // tensor_ops and simdgroup MMA tuples that were probe-qualified on the
        // opened device (never extrapolate unprobed tuples).
        for &spec in &caps.tensor_ops_mmas {
            if !supported_mmas.contains(&spec) {
                supported_mmas.push(spec);
            }
        }
        for &spec in &caps.simdgroup_mmas {
            if !supported_mmas.contains(&spec) {
                supported_mmas.push(spec);
            }
        }
    } else {
        if has_tensor_ops {
            supported_mmas.push(MmaSpec {
                m: 32,
                n: 32,
                k: 32,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            });
            if has_bf16 {
                supported_mmas.push(MmaSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                });
            }
            supported_mmas.push(MmaSpec {
                m: 8,
                n: 8,
                k: 32,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            });
        }
        supported_mmas.push(MmaSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        });
        if has_bf16 {
            supported_mmas.push(MmaSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MmaElem::BF16,
                b: MmaElem::BF16,
                acc: MmaElem::F32,
                block_scaled: false,
            });
        }
    }

    let max_grid_dim = Some([
        clamp_u32(values.value("max_grid_x"), 1),
        clamp_u32(values.value("max_grid_y"), 1),
        clamp_u32(values.value("max_grid_z"), 1),
    ]);
    let target = TargetContext {
        name: if has_tensor_ops {
            "metal-nax".to_string()
        } else {
            "metal".to_string()
        },
        max_threads_per_cta,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta,
        max_smem_bytes_per_sm,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 4,
        supported_subgroup_sizes: [subgroup_width, subgroup_width],
        supported_mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim,
    };
    let has_simdgroup_matrix = match metal_caps {
        Some(caps) => !caps.simdgroup_mmas.is_empty(),
        None => true,
    };
    let has_nax_int8 = match metal_caps {
        Some(caps) => caps.tensor_ops_mmas.iter().any(|m| {
            m.a == MmaElem::S8 && m.b == MmaElem::S8 && m.acc == MmaElem::S32
        }),
        None => has_tensor_ops,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family,
            has_simdgroup_matrix,
            has_nax_int8,
            has_bf16,
        },
        batch_m,
    };
    (target, caps)
}

pub fn vulkan_target_from_props(
    props: Option<DeviceProperties>,
    device_caps: Option<&VulkanDeviceCaps>,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    let floor = BackendFloor(BackendName::Vulkan);
    let values: &dyn DeviceValues = match &props {
        Some(p @ DeviceProperties::Vulkan(_)) => p,
        _ => &floor,
    };

    let max_threads_per_cta = clamp_u32(values.value("max_group_threads"), 32);
    let subgroup_width = clamp_u32(values.value("subgroup_width"), 32);
    let supported_subgroup_sizes = match device_caps {
        Some(caps) if caps.supports_dual_wave => [32, 64],
        Some(_) => [subgroup_width, subgroup_width],
        None => {
            // Without an opened Vulkan device handle, `DeviceProperties::Vulkan`
            // reports `subgroup_width = 32` for both fixed-32 and dual-wave
            // (32/64) Vulkan 1.3 GPUs, and `64` for fixed-64 GPUs.
            if subgroup_width == 32 {
                [32, 64]
            } else {
                [subgroup_width, subgroup_width]
            }
        }
    };
    let max_smem_bytes_per_cta = clamp_u32(values.value("shared_bytes_per_group"), 4096);
    let max_smem_bytes_per_sm =
        clamp_u32(values.value("shared_bytes_per_unit"), max_smem_bytes_per_cta);
    let max_regs_per_thread = clamp_u32(values.measured("registers_per_thread").unwrap_or(128), 32);
    let max_regs_per_sm = clamp_u32(values.measured("registers_per_group").unwrap_or(32768), 8192);
    let props_has_coop_mat = values.value("matrix") != 0;
    let has_int_dot = values.value("mixed_dot") != 0;
    // Propagate scalar `VK_KHR_shader_bfloat16` support truthfully from the
    // typed device capability query; conservatively default to `false` when
    // no live capability query is available so `SPV_KHR_bfloat16` is never
    // emitted without verified support.
    let has_bf16 = device_caps.is_some_and(|caps| caps.has_bf16);

    let supported_mmas: Vec<MmaSpec> = if !props_has_coop_mat {
        Vec::new()
    } else if let Some(caps) = device_caps {
        // Use the actual queried `VkCooperativeMatrixPropertiesKHR` tuples
        // rather than inferring BF16 or S8 coopmat from scalar features or
        // F16 coopmat support. Any BF16 tuple also requires scalar `has_bf16`
        // (`BFloat16TypeKHR`).
        caps.coop_mat_tuples
            .iter()
            .copied()
            .filter(|spec| {
                let uses_bf16 =
                    spec.a == MmaElem::BF16 || spec.b == MmaElem::BF16 || spec.acc == MmaElem::BF16;
                !uses_bf16 || has_bf16
            })
            .collect()
    } else {
        // Topology-only fallback without an opened device: `DeviceProperties::Vulkan`'s
        // `matrix` property only establishes the probed F16 16x16x16 -> F32 tuple.
        vec![MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        }]
    };
    let has_coop_mat = !supported_mmas.is_empty();
    let has_int8_coop_mat = supported_mmas
        .iter()
        .any(|m| m.a == MmaElem::S8 && m.b == MmaElem::S8 && m.acc == MmaElem::S32);

    let max_grid_dim = Some([
        clamp_u32(values.value("max_grid_x"), 1),
        clamp_u32(values.value("max_grid_y"), 1),
        clamp_u32(values.value("max_grid_z"), 1),
    ]);
    let target = TargetContext {
        name: "vulkan".to_string(),
        max_threads_per_cta,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta,
        max_smem_bytes_per_sm,
        max_regs_per_thread,
        max_regs_per_sm,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes,
        supported_mmas,
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: subgroup_width,
            has_coop_mat,
            has_int8_coop_mat,
            has_int_dot,
            has_bf16,
        },
        batch_m,
    };
    (target, caps)
}

fn host_has_sme2() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let mut val: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: `val` and `len` are valid stack locals for `sysctlbyname`.
        let rc = unsafe {
            libc::sysctlbyname(
                c"hw.optional.arm.FEAT_SME2".as_ptr(),
                (&mut val as *mut i32).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        rc == 0 && val != 0
    }
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        // Linux AArch64 `AT_HWCAP2` bit 37 (`HWCAP2_SME2`).
        const HWCAP2_SME2: libc::c_ulong = 1 << 37;
        // SAFETY: `getauxval` reads the immutable process auxiliary vector.
        let hwcap2 = unsafe { libc::getauxval(libc::AT_HWCAP2) };
        (hwcap2 & HWCAP2_SME2) != 0
    }
    #[cfg(not(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))))]
    {
        false
    }
}

/// Host CPU ISA features probed from actual architecture capabilities.
/// Never derived from `bf16_tiles` (which probes x86-64 AVX-512 BF16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuHostFeatures {
    pub is_aarch64: bool,
    pub has_sme2: bool,
    pub has_neon_sdot: bool,
    pub has_avx512_vnni: bool,
    pub simd_f32_lanes: u32,
}

impl CpuHostFeatures {
    pub fn probe() -> Self {
        let info = seismic_codegen::cpu::CpuDeviceInfo::probe();
        #[cfg(target_arch = "aarch64")]
        {
            let has_sme2 = host_has_sme2();
            let has_neon_sdot = has_sme2 || (info.has_neon && info.has_neon_dotprod);
            Self {
                is_aarch64: true,
                has_sme2,
                has_neon_sdot,
                has_avx512_vnni: false,
                simd_f32_lanes: if has_sme2 { 16 } else { 4 },
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            let has_avx512_vnni = info.has_avx512vnni && info.has_avx512f;
            let simd_f32_lanes = if info.has_avx512f {
                16
            } else if info.has_avx2 {
                8
            } else {
                4
            };
            Self {
                is_aarch64: false,
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni,
                simd_f32_lanes,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = info;
            Self {
                is_aarch64: false,
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: false,
                simd_f32_lanes: 1,
            }
        }
    }
}

pub fn cpu_target_from_props(
    props: Option<DeviceProperties>,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    cpu_target_from_props_with_features(props, CpuHostFeatures::probe(), batch_m)
}

pub fn cpu_target_from_props_with_features(
    props: Option<DeviceProperties>,
    features: CpuHostFeatures,
    batch_m: u32,
) -> (TargetContext, TargetCapabilities) {
    let floor = BackendFloor(BackendName::Cpu);
    let values: &dyn DeviceValues = match &props {
        Some(p @ DeviceProperties::Cpu(_)) => p,
        _ => &floor,
    };

    let units = clamp_u32(values.value("units"), 1);
    // SME2 is strictly AArch64-only; never equate x86-64 `bf16_tiles` (AVX-512 BF16) with SME2.
    let has_sme2 = features.is_aarch64 && features.has_sme2;
    let has_neon_sdot = features.is_aarch64 && (has_sme2 || features.has_neon_sdot);
    let has_avx512_vnni = !features.is_aarch64 && features.has_avx512_vnni;
    let simd_lanes = if has_sme2 {
        16
    } else {
        features.simd_f32_lanes.max(1)
    };
    let supported_mmas = if has_sme2 {
        vec![
            MmaSpec {
                m: 16,
                n: 16,
                k: 1,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            },
            MmaSpec {
                m: 16,
                n: 16,
                k: 1,
                a: MmaElem::BF16,
                b: MmaElem::BF16,
                acc: MmaElem::F32,
                block_scaled: false,
            },
            MmaSpec {
                m: 16,
                n: 16,
                k: 1,
                a: MmaElem::F32,
                b: MmaElem::F32,
                acc: MmaElem::F32,
                block_scaled: false,
            },
            MmaSpec {
                m: 16,
                n: 16,
                k: 4,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            },
        ]
    } else {
        Vec::new()
    };

    let target = TargetContext {
        name: if has_sme2 {
            "cpu-sme2".to_string()
        } else {
            "cpu".to_string()
        },
        max_threads_per_cta: units.max(simd_lanes).clamp(1, 1024),
        max_ctas_per_sm: 8,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 16384,
        reg_alloc_granularity: 1,
        supported_subgroup_sizes: [simd_lanes, simd_lanes],
        supported_mmas,
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Cpu {
            has_sme2,
            has_neon_sdot,
            has_avx512_vnni,
        },
        batch_m,
    };
    (target, caps)
}

/// Derive physics-accurate, schedule-coalesced runtime row regimes for a
/// checked [`LogicalEntry`] on `device` over `served`.
///
/// Lifts `entry` with `statics`, constructs `(TargetContext, TargetCapabilities)`
/// from `device`, and delegates to [`seismic_schedule::derive_regime_ranges`].
/// Row-invariant entries (non-contraction / non-recurrence ops whose `served`
/// range fits within `max_grid_dim[1]`) take the O(1) single-range fast path
/// without running the scheduler.
pub fn derive_entry_row_ranges(
    device: &Arc<DeviceInner>,
    entry: &LogicalEntry,
    admit: AdmitContract,
    options: &ScheduleProgramOptions,
    statics: &BTreeMap<String, u64>,
    served: seismic_schedule::ServedRowRange,
) -> Result<Vec<seismic_schedule::ServedRowRange>, CompileBridgeError> {
    let program = try_lift_entry_with_statics(entry, admit, statics).map_err(|err| {
        CompileBridgeError::AbiMismatch {
            entry_name: entry
                .program()
                .family(entry.program().root())
                .name()
                .to_string(),
            detail: err.to_string(),
        }
    })?;
    let (target, caps) = target_from_device(device, served.representative_batch_m());
    let effective_options = enrich_options_for_device(options, device);
    seismic_schedule::derive_regime_ranges(&program, &target, caps, &effective_options, served)
        .map_err(CompileBridgeError::Schedule)
}

#[cfg(all(test, unix))]
mod cpu_disk_cache_tests {
    use super::*;
    use seismic_native_target::MemoryStore;

    #[test]
    fn cpu_binary_disk_cache_hydrates_without_invoking_cc() {
        let store = MemoryStore::default();
        let isa = if cfg!(target_arch = "aarch64") {
            CpuIsa::ArmNeonSdot
        } else {
            CpuIsa::X86Avx512Vnni
        };
        let entry = "warm_load_floor_test_add1";
        let c_source = format!(
            "#include <stdint.h>\n\
             void {entry}(const uint64_t* bufs, const uint64_t* words, uint32_t cx, uint32_t cy, uint32_t cz, uint32_t bx) {{\n\
                 (void)words; (void)cx; (void)cy; (void)cz; (void)bx;\n\
                 uint32_t* out = (uint32_t*)(uintptr_t)bufs[0];\n\
                 out[0] = 42u;\n\
             }}\n\
             void {entry}__grid(const uint64_t* bufs, const uint64_t* words, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t wid, uint32_t nw, uint64_t* next_tile) {{\n\
                 (void)gx; (void)gy; (void)gz; (void)wid; (void)nw; (void)next_tile;\n\
                 {entry}(bufs, words, 0, 0, 0, bx);\n\
             }}\n"
        );
        let sources = vec![CpuKernelCSource {
            c_entry_name: entry.to_string(),
            c_source,
        }];

        // Cold load: invokes `cc` once and persists `.dylib`/`.so` bytes to `store`.
        let (cold_kernels, cold_metrics) =
            form_cpu_kernels_with_store(&store, isa, &sources, entry).expect("cold compile succeeds");
        assert_eq!(cold_metrics.cc_compiles, 1);
        assert_eq!(cold_metrics.disk_binary_hits, 0);
        assert_eq!(cold_metrics.in_memory_hits, 0);

        // In-process warm load while Arc is alive: hits weak cache (zero disk, zero `cc`).
        let (_mem_kernels, mem_metrics) =
            form_cpu_kernels_with_store(&store, isa, &sources, entry).expect("in-memory hit");
        assert_eq!(mem_metrics.in_memory_hits, 1);
        assert_eq!(mem_metrics.disk_binary_hits, 0);
        assert_eq!(mem_metrics.cc_compiles, 0);

        // Drop all live Arcs so weak cache evicts, simulating a fresh process warm start.
        drop(cold_kernels);
        drop(_mem_kernels);

        // Warm load from persistent ArtifactStore: `dlopen`s cached binary with ZERO `cc` invocations!
        let (warm_kernels, warm_metrics) =
            form_cpu_kernels_with_store(&store, isa, &sources, entry).expect("disk binary hit");
        assert_eq!(warm_metrics.in_memory_hits, 0);
        assert_eq!(warm_metrics.disk_binary_hits, 1);
        assert_eq!(warm_metrics.cc_compiles, 0);

        // Execute the hydrated native binary to verify symbols and machine code are live.
        let mut out_val = 0u32;
        let bufs = [(&mut out_val as *mut u32) as u64];
        unsafe {
            warm_kernels[0].call(&bufs, &[], [0, 0, 0], 1);
        }
        assert_eq!(out_val, 42);
    }

    #[test]
    fn pre_schedule_coherence_tracks_index_range_param_cursor_and_record_result_ordinals() {
        let src = "\
fn cursor_and_result_coherence[N](idx: index[N], span: range[N], rec_in: &tensor[N] f32) -> tensor[N] f32:
    let mut acc = 0.0
    for i in span:
        acc = acc + rec_in[i]
    return rec_in + rec_in[idx] + acc
";
        let module = seismic_lang::checked::check_source(seismic_lang::checked::SourceSet::new(
            vec![seismic_lang::checked::SourceFile {
                path: "cursor_test.seismic".into(),
                text: src.into(),
            }],
        ))
        .expect("check test seismic source");
        let info = &module.entries()[0];
        let entry = module
            .entry(info.id, &seismic_lang::entry::ElementBindings::default())
            .expect("instantiate entry");
        let mut program = try_lift_entry_with_statics(
            &entry,
            AdmitContract::Standard,
            &Default::default(),
        )
        .expect("lift entry");

        // Sanity check: Index (+1) + Range (+2) precede `rec_in` at param_cursor = 3.
        assert_eq!(entry.schema().parameters().len(), 3);
        assert_eq!(
            schema_param_lifted_slot_count(&entry.schema().parameters()[0].kind),
            1
        );
        assert_eq!(
            schema_param_lifted_slot_count(&entry.schema().parameters()[1].kind),
            2
        );
        assert_eq!(
            schema_param_lifted_slot_count(&entry.schema().parameters()[2].kind),
            1
        );
        let RegionParam::Tensor(rec_in_tid) = program.params[3] else {
            panic!("expected Tensor param at lifted cursor 3, got {:?}", program.params);
        };
        let mut result_tensors = Vec::new();
        collect_result_tensors(&program.result, &mut result_tensors);
        assert_eq!(result_tensors.len(), 1);
        let res_tid = result_tensors[0];

        let mut lowering_ctx = LoweringContext::default();
        lowering_ctx.abi.record_param_names.insert("rec_in".to_string());
        lowering_ctx.abi.record_result_ordinals.insert(0);

        finalize_program_coherence_pre_schedule(&entry, &mut program, &lowering_ctx);

        let rec_in_access = program
            .tensors
            .iter()
            .find(|d| d.id == rec_in_tid)
            .expect("rec_in decl")
            .view
            .access;
        let res_access = program
            .tensors
            .iter()
            .find(|d| d.id == res_tid)
            .expect("result decl")
            .view
            .access;
        assert_eq!(
            rec_in_access,
            seismic_loop_ir::StorageAccess::HostRead,
            "rec_in after Index + Range params must be promoted to HostRead pre-schedule"
        );
        assert_eq!(
            res_access,
            seismic_loop_ir::StorageAccess::HostWrite,
            "record_result_ordinals[0] must be promoted to HostWrite pre-schedule"
        );
    }

    #[test]
    fn wait_coverage_respects_branch_dominance_and_order() {
        use seismic_lang::intrinsics::AtomicOp;
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            Block, ControlScopeId, LoopProgram, MemoryOrdering, PhysicalView, PureExpr,
            RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, SyncScope, TensorDecl,
            TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
            WorkDomainStatus,
        };

        let slot = TensorId(0);
        let u64_repr = seismic_lang::registry::representation("u64").expect("u64 repr");
        let (target, caps) = cuda_target_from_props(None, None, false, 1);
        let make_program_and_step_graph = |stmts: Vec<(StmtId, Stmt)>| {
            let block = Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts,
                yields: vec![],
                local_scratches: vec![],
            };
            let prog = LoopProgram {
                source_hash: 0x1319,
                params: vec![],
                tensors: vec![TensorDecl {
                    id: slot,
                    role: TensorRole::InOut,
                    view: PhysicalView {
                        storage: StorageId(0),
                        repr: u64_repr,
                        decoded_dtype: DType::U64,
                        extents: vec![SymExpr::Const(4)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        access: StorageAccess::Awaited,
                        generation: 1,
                        slab: None,
                    },
                }],
                body: block,
                result: RegionValue::Tuple(vec![]),
                use_edges: vec![],
                work_domains: vec![
                    WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::StraightLine,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(1),
                        kind: WorkDomainKind::StraightLine,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(2),
                        kind: WorkDomainKind::StraightLine,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                ],
                admit: seismic_loop_ir::AdmitContract::Standard,
            };
            let art = seismic_schedule::schedule_program(&prog, &target, caps)
                .expect("schedule synthetic wait-coverage program");
            (prog, art.step_graph().clone())
        };

        let mk_await = |sid: u32| {
            (
                StmtId(sid),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(sid),
                    op: AtomicOp::AwaitSlot,
                    tensor: slot,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(1))],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: None,
                },
            )
        };
        let mk_acq = |sid: u32| {
            (
                StmtId(sid),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(sid),
                    op: AtomicOp::LoadAcquireU64,
                    tensor: slot,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    args: vec![],
                    ordering: MemoryOrdering::Acquire,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            )
        };

        let mut awaited = HashSet::new();
        awaited.insert(slot);

        // 1. Untaken branch: `if flag { await_slot(slot) } else { load_acquire_u64(slot) }` -> UNCOVERED!
        let (p1, g1) = make_program_and_step_graph(vec![(
            StmtId(0),
            Stmt::If {
                cond: PureExpr::Val(ValId(99)),
                then_block: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![mk_await(1)],
                    yields: vec![],
                    local_scratches: vec![],
                },
                else_block: Block {
                    scope: ControlScopeId(2),
                    domain: WorkDomainId(2),
                    params: vec![],
                    stmts: vec![mk_acq(2)],
                    yields: vec![],
                    local_scratches: vec![],
                },
                joins: vec![],
            },
        )]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p1, &g1, &awaited),
            Some(slot),
            "mgxxdf #1: await_slot in then-branch must NOT cover load_acquire in else-branch"
        );

        // 2. Wrong order: `load_acquire_u64(slot); await_slot(slot)` -> UNCOVERED!
        let (p2, g2) = make_program_and_step_graph(vec![mk_acq(1), mk_await(2)]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p2, &g2, &awaited),
            Some(slot),
            "mgxxdf #1: post-dominating await_slot must NOT cover earlier load_acquire"
        );

        // 3. Dominating wait: `await_slot(slot); load_acquire_u64(slot)` -> COVERED!
        let (p3, g3) = make_program_and_step_graph(vec![mk_await(1), mk_acq(2)]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p3, &g3, &awaited),
            None,
            "dominating await_slot must cover subsequent load_acquire"
        );

        // 4. Astra mcsgv5 (3): Unordered StepGraph siblings (HostWait sibling with no edge to
        //    consumer kernel) must NOT transfer wait coverage!
        let (p4, g4_single) = make_program_and_step_graph(vec![mk_acq(1)]);
        let consumer_kernel = g4_single.nodes()[0].clone();
        let wait_proto = seismic_schedule::ProtocolNode {
            slot_tensor: slot,
            stamp_expr: PureExpr::Const(ReferenceScalar::U64(1)),
            generation: 1,
            slot_layout: seismic_schedule::SlotRingLayout {
                flight_slots: 1,
                slot_stride_bytes: 32,
                req_offset_bytes: 0,
                ans_offset_bytes: 8,
            },
            failure_tensor: None,
            cancel_supported: false,
            slot_reusable_while_issued: false,
            on_success: Block {
                scope: ControlScopeId(10),
                domain: WorkDomainId(10),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            on_failure: Block {
                scope: ControlScopeId(11),
                domain: WorkDomainId(11),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        let g4_unordered = StepGraph::from_parts(
            vec![StepNode::HostWait(wait_proto.clone()), consumer_kernel.clone()],
            vec![],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p4, &g4_unordered, &awaited),
            Some(slot),
            "mcsgv5 (3): unordered StepGraph sibling HostWait must NOT cover consumer kernel"
        );
        let g4_ordered = StepGraph::from_parts(
            vec![StepNode::HostWait(wait_proto), consumer_kernel],
            vec![seismic_schedule::StepEdge {
                from: StepNodeId(0),
                to: StepNodeId(1),
                kind: seismic_schedule::StepEdgeKind::Data,
            }],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p4, &g4_ordered, &awaited),
            None,
            "ordered StepGraph edge HostWait -> Kernel must cover consumer kernel"
        );

        // 5. Astra md548w #2: Pre-wait request-word guard must enforce:
        //    (a) no other uses of `r` outside the exact Eq/Ne guard condition,
        //    (b) exact operator/branch + exact (tensor, slot, generation q) match,
        //    (c) per-(tensor, slot) coverage (awaiting slot 0 does NOT cover slot 1).
        let out_tensor = TensorId(1);
        let q1 = PureExpr::Const(ReferenceScalar::U64(7));
        let q2 = PureExpr::Const(ReferenceScalar::U64(9));
        let mk_acq_at = |sid: u32, dst: u32, row: i32, word: i32| {
            (
                StmtId(sid),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(dst),
                    op: seismic_lang::intrinsics::AtomicOp::LoadAcquireU64,
                    tensor: slot,
                    indices: vec![
                        PureExpr::Const(ReferenceScalar::I32(row)),
                        PureExpr::Const(ReferenceScalar::I32(word)),
                    ],
                    args: vec![],
                    ordering: MemoryOrdering::Acquire,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            )
        };
        let mk_await_at = |sid: u32, dst: u32, row: i32, word: i32, gen_expr: PureExpr| {
            (
                StmtId(sid),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(dst),
                    op: seismic_lang::intrinsics::AtomicOp::AwaitSlot,
                    tensor: slot,
                    indices: vec![
                        PureExpr::Const(ReferenceScalar::I32(row)),
                        PureExpr::Const(ReferenceScalar::I32(word)),
                    ],
                    args: vec![gen_expr],
                    ordering: MemoryOrdering::AcqRel,
                    scope: SyncScope::System,
                    dtype: DType::Bool,
                    slot_view: None,
                },
            )
        };
        let empty_blk = |sc: u32| Block {
            scope: ControlScopeId(sc),
            domain: WorkDomainId(sc),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };

        // 5a. Negative: `r = acquire(slot.req); out[0] = r; if r != q { await_slot(slot, q2) }` -> REJECTED!
        let (p_bad, g_bad) = make_program_and_step_graph(vec![
            mk_acq_at(1, 10, 0, 0),
            (
                StmtId(2),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: out_tensor,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    value: PureExpr::Val(ValId(10)),
                },
            ),
            (
                StmtId(3),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: seismic_loop_ir::PureBinaryOp::Ne,
                        lhs: Box::new(PureExpr::Val(ValId(10))),
                        rhs: Box::new(q1.clone()),
                        dtype: DType::Bool,
                    },
                    then_block: Block {
                        stmts: vec![mk_await_at(4, 11, 0, 0, q2.clone())],
                        ..empty_blk(1)
                    },
                    else_block: empty_blk(2),
                    joins: vec![],
                },
            ),
        ]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_bad, &g_bad, &awaited),
            Some(slot),
            "md548w #2: leaked r + wrong operator (Ne) + wrong generation (q2) must be REJECTED"
        );

        // 5b. Negative: wrong generation alone (`if r == q1 { await_slot(slot, q2) }`) -> REJECTED!
        let (p_bad_gen, g_bad_gen) = make_program_and_step_graph(vec![
            mk_acq_at(1, 10, 0, 0),
            (
                StmtId(2),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: seismic_loop_ir::PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(10))),
                        rhs: Box::new(q1.clone()),
                        dtype: DType::Bool,
                    },
                    then_block: Block {
                        stmts: vec![mk_await_at(3, 11, 0, 0, q2.clone())],
                        ..empty_blk(1)
                    },
                    else_block: empty_blk(2),
                    joins: vec![],
                },
            ),
        ]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_bad_gen, &g_bad_gen, &awaited),
            Some(slot),
            "md548w #2: mismatched awaited generation q2 vs guarded q1 must be REJECTED"
        );

        // 5c. Negative: awaiting slot 0 must NOT cover load_acquire on slot 1!
        let (p_diff_slot, g_diff_slot) = make_program_and_step_graph(vec![
            mk_await_at(1, 10, 0, 0, q1.clone()),
            mk_acq_at(2, 11, 1, 0),
        ]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_diff_slot, &g_diff_slot, &awaited),
            Some(slot),
            "md548w #2: awaiting record slot 0 must NOT cover load_acquire on record slot 1"
        );

        // 5d. Positive (`routed_land` shape): `r = acquire(file[0, 0]); if r == q1 { await_slot(file[0, 0], q1); acquire(file[0, 2]) }` -> ADMITTED!
        let (p_routed_land, g_routed_land) = make_program_and_step_graph(vec![
            mk_acq_at(1, 10, 0, 0),
            (
                StmtId(2),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: seismic_loop_ir::PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(10))),
                        rhs: Box::new(q1.clone()),
                        dtype: DType::Bool,
                    },
                    then_block: Block {
                        stmts: vec![
                            mk_await_at(3, 11, 0, 0, q1.clone()),
                            mk_acq_at(4, 12, 0, 0),
                            mk_acq_at(5, 13, 0, 2),
                        ],
                        ..empty_blk(1)
                    },
                    else_block: empty_blk(2),
                    joins: vec![],
                },
            ),
        ]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_routed_land, &g_routed_land, &awaited),
            None,
            "md548w #2: routed_land pre-wait request-word guard + slot_succeeded must remain ADMITTED"
        );

        // 5e. Astra mk2vs4 #2: Side-effecting prefix before `AwaitSlot` in the guarded arm
        //     (`if request == q1 { publish(flag, q1); await_slot(record, q1) }`) MUST be REJECTED!
        let (p_effect_prefix, g_effect_prefix) = make_program_and_step_graph(vec![
            mk_acq_at(1, 10, 0, 0),
            (
                StmtId(2),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: seismic_loop_ir::PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(10))),
                        rhs: Box::new(q1.clone()),
                        dtype: DType::Bool,
                    },
                    then_block: Block {
                        stmts: vec![
                            (
                                StmtId(3),
                                Stmt::Atomic {
                                    scope_id: ControlScopeId(1),
                                    dst_val: ValId(11),
                                    op: seismic_lang::intrinsics::AtomicOp::StoreReleaseU64,
                                    tensor: out_tensor,
                                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                    args: vec![q1.clone()],
                                    ordering: MemoryOrdering::Release,
                                    scope: SyncScope::System,
                                    dtype: DType::U64,
                                    slot_view: None,
                                },
                            ),
                            mk_await_at(4, 12, 0, 0, q1.clone()),
                        ],
                        ..empty_blk(1)
                    },
                    else_block: empty_blk(2),
                    joins: vec![],
                },
            ),
        ]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_effect_prefix, &g_effect_prefix, &awaited),
            Some(slot),
            "mk2vs4 #2: side-effecting publish before AwaitSlot in guarded arm must be REJECTED"
        );

        // 5f. Astra mk2vs4 #2: Protocol-level wait (`HostWait`) on FLIGHT=2 slot 0
        //     must NOT certify `LoadAcquireU64` on slot 1 (only slot 0 is covered).
        let flight2_wait_slot0 = seismic_schedule::ProtocolNode {
            slot_tensor: slot,
            stamp_expr: PureExpr::Const(ReferenceScalar::U64(2)), // 2 % 2 == slot 0
            generation: 2,
            slot_layout: seismic_schedule::SlotRingLayout {
                flight_slots: 2,
                slot_stride_bytes: 32,
                req_offset_bytes: 0,
                ans_offset_bytes: 8,
            },
            failure_tensor: None,
            cancel_supported: false,
            slot_reusable_while_issued: false,
            on_success: empty_blk(10),
            on_failure: empty_blk(11),
        };
        let (p_slot1, g_slot1_only) = make_program_and_step_graph(vec![mk_acq_at(1, 10, 1, 1)]);
        let g_flight2_slot1 = StepGraph::from_parts(
            vec![
                StepNode::HostWait(flight2_wait_slot0.clone()),
                g_slot1_only.nodes()[0].clone(),
            ],
            vec![seismic_schedule::StepEdge {
                from: StepNodeId(0),
                to: StepNodeId(1),
                kind: seismic_schedule::StepEdgeKind::Data,
            }],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot1, &g_flight2_slot1, &awaited),
            Some(slot),
            "mk2vs4 #2: HostWait on FLIGHT=2 slot 0 must NOT cover LoadAcquireU64 on slot 1"
        );

        let (p_slot0, g_slot0_only) = make_program_and_step_graph(vec![mk_acq_at(1, 10, 0, 1)]);
        let g_flight2_slot0 = StepGraph::from_parts(
            vec![
                StepNode::HostWait(flight2_wait_slot0),
                g_slot0_only.nodes()[0].clone(),
            ],
            vec![seismic_schedule::StepEdge {
                from: StepNodeId(0),
                to: StepNodeId(1),
                kind: seismic_schedule::StepEdgeKind::Data,
            }],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot0, &g_flight2_slot0, &awaited),
            None,
            "mk2vs4 #2: HostWait on FLIGHT=2 slot 0 must still cover LoadAcquireU64 on slot 0"
        );

        // 5g. Astra mzvzjx #1a: Narrowing integer cast in `stamp_expr` must be
        //     evaluated truthfully before `stamp % flight_slots`.
        //     For FLIGHT=3 and `q = u64(u32(0x1_0000_0000))`: actual stamp is 0
        //     (`0 % 3 == 0`), NOT `0x1_0000_0000 % 3 == 1`.
        let narrowed_stamp = PureExpr::Cast {
            arg: Box::new(PureExpr::Cast {
                arg: Box::new(PureExpr::Const(ReferenceScalar::U64(0x1_0000_0000))),
                from: DType::U64,
                to: DType::U32,
            }),
            from: DType::U32,
            to: DType::U64,
        };
        let flight3_wait_narrowed = seismic_schedule::ProtocolNode {
            slot_tensor: slot,
            stamp_expr: narrowed_stamp,
            generation: 0,
            slot_layout: seismic_schedule::SlotRingLayout {
                flight_slots: 3,
                slot_stride_bytes: 32,
                req_offset_bytes: 0,
                ans_offset_bytes: 8,
            },
            failure_tensor: None,
            cancel_supported: false,
            slot_reusable_while_issued: false,
            on_success: empty_blk(10),
            on_failure: empty_blk(11),
        };
        let g_narrowed_slot1 = StepGraph::from_parts(
            vec![
                StepNode::HostWait(flight3_wait_narrowed.clone()),
                g_slot1_only.nodes()[0].clone(),
            ],
            vec![seismic_schedule::StepEdge {
                from: StepNodeId(0),
                to: StepNodeId(1),
                kind: seismic_schedule::StepEdgeKind::Data,
            }],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot1, &g_narrowed_slot1, &awaited),
            Some(slot),
            "mzvzjx #1: u64(u32(0x1_0000_0000)) % 3 == 0 must NOT cover slot 1"
        );
        let g_narrowed_slot0 = StepGraph::from_parts(
            vec![
                StepNode::HostWait(flight3_wait_narrowed),
                g_slot0_only.nodes()[0].clone(),
            ],
            vec![seismic_schedule::StepEdge {
                from: StepNodeId(0),
                to: StepNodeId(1),
                kind: seismic_schedule::StepEdgeKind::Data,
            }],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot0, &g_narrowed_slot0, &awaited),
            None,
            "mzvzjx #1: u64(u32(0x1_0000_0000)) % 3 == 0 must cover slot 0"
        );

        // 5h. Astra mzvzjx #1b: `HostPublish` / `RequestPages` reissuing a flight
        //     slot MUST invalidate prior wait coverage for that slot (`wait(q);
        //     publish(q + F); load` must be rejected), while publishing a disjoint
        //     flight slot preserves coverage.
        let mk_flight2_proto = |q: u64| seismic_schedule::ProtocolNode {
            slot_tensor: slot,
            stamp_expr: PureExpr::Const(ReferenceScalar::U64(q)),
            generation: q,
            slot_layout: seismic_schedule::SlotRingLayout {
                flight_slots: 2,
                slot_stride_bytes: 32,
                req_offset_bytes: 0,
                ans_offset_bytes: 8,
            },
            failure_tensor: None,
            cancel_supported: false,
            slot_reusable_while_issued: false,
            on_success: empty_blk(10),
            on_failure: empty_blk(11),
        };
        let g_reissue_publish = StepGraph::from_parts(
            vec![
                StepNode::HostWait(mk_flight2_proto(0)),
                StepNode::HostPublish(mk_flight2_proto(2)), // 2 % 2 == 0 (reissues slot 0)
                g_slot0_only.nodes()[0].clone(),
            ],
            vec![
                seismic_schedule::StepEdge {
                    from: StepNodeId(0),
                    to: StepNodeId(1),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
                seismic_schedule::StepEdge {
                    from: StepNodeId(1),
                    to: StepNodeId(2),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
                // Transitive shortcut edge from HostWait -> Kernel must not resurrect invalidated slot 0.
                seismic_schedule::StepEdge {
                    from: StepNodeId(0),
                    to: StepNodeId(2),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
            ],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot0, &g_reissue_publish, &awaited),
            Some(slot),
            "mzvzjx #1: wait(0) -> publish(2) on FLIGHT=2 must invalidate slot 0 readiness"
        );

        let g_disjoint_publish = StepGraph::from_parts(
            vec![
                StepNode::HostWait(mk_flight2_proto(0)),
                StepNode::HostPublish(mk_flight2_proto(1)), // 1 % 2 == 1 (disjoint from slot 0)
                g_slot0_only.nodes()[0].clone(),
            ],
            vec![
                seismic_schedule::StepEdge {
                    from: StepNodeId(0),
                    to: StepNodeId(1),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
                seismic_schedule::StepEdge {
                    from: StepNodeId(1),
                    to: StepNodeId(2),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
            ],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot0, &g_disjoint_publish, &awaited),
            None,
            "mzvzjx #1: wait(0) -> publish(1) on FLIGHT=2 must preserve disjoint slot 0 readiness"
        );

        let mk_page_proto = |q: u64| seismic_schedule::PageProtocolNode {
            protocol: mk_flight2_proto(q),
            lookahead_depth: 1,
        };
        let g_reissue_request_pages = StepGraph::from_parts(
            vec![
                StepNode::AwaitPages(mk_page_proto(0)),
                StepNode::RequestPages(mk_page_proto(2)),
                g_slot0_only.nodes()[0].clone(),
            ],
            vec![
                seismic_schedule::StepEdge {
                    from: StepNodeId(0),
                    to: StepNodeId(1),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
                seismic_schedule::StepEdge {
                    from: StepNodeId(1),
                    to: StepNodeId(2),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
            ],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot0, &g_reissue_request_pages, &awaited),
            Some(slot),
            "mzvzjx #1: AwaitPages(0) -> RequestPages(2) on FLIGHT=2 must invalidate slot 0 readiness"
        );

        // 5i. S1 Owner 3: Distinct external `TensorId`s may alias overlapping
        //     physical ranges — publishing on `alias_slot` (even with a REPEATED
        //     stamp `q = 0` or across a fork-join diamond!) MUST kill `slot`'s
        //     readiness coverage.
        let alias_slot = TensorId(1);
        let mut alias_pub_proto = mk_flight2_proto(0); // repeated stamp q=0!
        alias_pub_proto.slot_tensor = alias_slot;
        let g_aliased_publish = StepGraph::from_parts(
            vec![
                StepNode::HostWait(mk_flight2_proto(0)),
                StepNode::HostPublish(alias_pub_proto.clone()),
                g_slot0_only.nodes()[0].clone(),
            ],
            vec![
                seismic_schedule::StepEdge {
                    from: StepNodeId(0),
                    to: StepNodeId(1),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
                seismic_schedule::StepEdge {
                    from: StepNodeId(1),
                    to: StepNodeId(2),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
            ],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot0, &g_aliased_publish, &awaited),
            Some(slot),
            "S1: HostPublish on distinct external alias_slot with repeated stamp must invalidate slot readiness"
        );

        // Fork-join diamond: Wait(slot) -> { K_noop, HostPublish(alias_slot) } -> Kernel(load slot).
        // `K_noop` MUST NOT resurrect the fact killed by `HostPublish(alias_slot)`.
        let (_, g_noop) = make_program_and_step_graph(vec![(
            StmtId(99),
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: slot,
                indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                value: PureExpr::Const(ReferenceScalar::U64(0)),
            },
        )]);
        let g_diamond_alias_publish = StepGraph::from_parts(
            vec![
                StepNode::HostWait(mk_flight2_proto(0)),
                g_noop.nodes()[0].clone(),
                StepNode::HostPublish(alias_pub_proto),
                g_slot0_only.nodes()[0].clone(),
            ],
            vec![
                seismic_schedule::StepEdge {
                    from: StepNodeId(0),
                    to: StepNodeId(1),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
                seismic_schedule::StepEdge {
                    from: StepNodeId(0),
                    to: StepNodeId(2),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
                seismic_schedule::StepEdge {
                    from: StepNodeId(1),
                    to: StepNodeId(3),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
                seismic_schedule::StepEdge {
                    from: StepNodeId(2),
                    to: StepNodeId(3),
                    kind: seismic_schedule::StepEdgeKind::Data,
                },
            ],
        );
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_slot0, &g_diamond_alias_publish, &awaited),
            Some(slot),
            "S1: diamond fork-join must NOT resurrect slot readiness killed by concurrent aliased HostPublish"
        );

        // Inline `AwaitSlot(slot[0, 0], q)` -> `StoreReleaseU64(alias_slot[0, 0], q)` ->
        // `LoadAcquireU64(slot[0, 2])` MUST be rejected because `alias_slot` may alias `slot`.
        let mk_store_rel = |sid: u32, vid: u32, tid: TensorId| {
            (
                StmtId(sid),
                Stmt::Atomic {
                    scope_id: ControlScopeId(0),
                    dst_val: ValId(vid),
                    op: seismic_lang::intrinsics::AtomicOp::StoreReleaseU64,
                    tensor: tid,
                    indices: vec![
                        PureExpr::Const(ReferenceScalar::I32(0)),
                        PureExpr::Const(ReferenceScalar::I32(0)),
                    ],
                    args: vec![PureExpr::Const(ReferenceScalar::U64(7))],
                    ordering: MemoryOrdering::Release,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            )
        };
        let (p_inline_alias, g_inline_alias) = make_program_and_step_graph(vec![
            mk_await_at(1, 10, 0, 0, PureExpr::Const(ReferenceScalar::U64(7))),
            mk_store_rel(2, 11, alias_slot),
            mk_acq_at(3, 12, 0, 2),
        ]);
        assert_eq!(
            find_uncovered_awaited_load_acquire(&p_inline_alias, &g_inline_alias, &awaited),
            Some(slot),
            "S1: inline StoreReleaseU64 on distinct external alias_slot must invalidate inline AwaitSlot coverage"
        );
    }

    #[test]
    fn gpu_s8_mma_admit_quantized_act_i8_respects_hardware_and_precision_contract() {
        use seismic_codegen::lower::{LoweringPolicy, QuantAccumulationAdmission};
        use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};

        let s8_mma = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let f16_mma = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let mk_target = |mmas: Vec<MmaSpec>| TargetContext {
            name: "test-gpu".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65536,
            max_smem_bytes_per_sm: 65536,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: mmas,
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let backends = [
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
        ];
        let target_with_s8 = mk_target(vec![f16_mma, s8_mma]);
        let target_without_s8 = mk_target(vec![f16_mma]);
        let targets = [ObservableTarget::result(0)];
        let provenance = DeclaredProvenance::default();

        for backend in backends {
            let caps = TargetCapabilities {
                backend,
                batch_m: 128,
            };
            // 1. Default non-Exact policy on GPU with S8xS8->S32 MMA -> admits i8 activation quant.
            let std_policy = LoweringPolicy::default().resolve_for_precision(
                PrecisionContract::default_fidelity_margin(),
                backend,
                false,
            );
            assert!(
                resolve_admit_quantized_act_i8(
                    &target_with_s8,
                    caps,
                    &std_policy,
                    AdmitContract::Standard,
                    &targets,
                    &provenance,
                ),
                "expected admit_quantized_act_i8=true on {backend:?} with S8 MMA"
            );

            // 2. GPU without S8xS8->S32 MMA -> false.
            assert!(
                !resolve_admit_quantized_act_i8(
                    &target_without_s8,
                    caps,
                    &std_policy,
                    AdmitContract::Standard,
                    &targets,
                    &provenance,
                ),
                "expected admit_quantized_act_i8=false on {backend:?} without S8 MMA"
            );

            // 3. Exact contract -> strictly false even with S8 MMA.
            let exact_policy = LoweringPolicy::default().resolve_for_precision(
                PrecisionContract::Exact,
                backend,
                false,
            );
            assert!(
                !resolve_admit_quantized_act_i8(
                    &target_with_s8,
                    caps,
                    &exact_policy,
                    AdmitContract::Exact,
                    &targets,
                    &provenance,
                ),
                "expected admit_quantized_act_i8=false under Exact on {backend:?}"
            );

            // 4. Explicit WideF32 override -> strictly false.
            let wide_policy = LoweringPolicy::default()
                .with_quant_accum_admission(QuantAccumulationAdmission::WideF32)
                .resolve_for_precision(
                    PrecisionContract::default_fidelity_margin(),
                    backend,
                    false,
                );
            assert!(
                !resolve_admit_quantized_act_i8(
                    &target_with_s8,
                    caps,
                    &wide_policy,
                    AdmitContract::Standard,
                    &targets,
                    &provenance,
                ),
                "expected admit_quantized_act_i8=false under explicit WideF32 on {backend:?}"
            );
        }
    }

    /// `mz5tq3 #3`: roofline billing must resolve the scheduled logical
    /// reduction interval `k_logical` from the `Contract` node's reduction
    /// `Stmt::For`, never from the largest operand row extent (which overbills
    /// a `K = 32` prefix over a pitched `[N, 4096]` tensor as `4096`).
    #[test]
    fn mz5tq3_3_roofline_bills_logical_reduction_interval_not_pitched_row_extent() {
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AxisId, Block, ControlScopeId, PureExpr, Stmt, StmtId, SymExpr, ValId, WorkDomainId,
        };

        let empty_block = || Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };
        let sid_prefix = StmtId(10);
        let sid_strided = StmtId(11);
        let sid_unknown = StmtId(12);
        let body = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            yields: vec![],
            local_scratches: vec![],
            stmts: vec![
                (
                    sid_prefix,
                    Stmt::For {
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(32),
                        step: SymExpr::Const(1),
                        parallel: false,
                        domain: WorkDomainId(0),
                        carries: vec![(
                            ValId(1),
                            DType::F32,
                            PureExpr::Val(ValId(1)),
                            PureExpr::Val(ValId(1)),
                        )],
                        body: empty_block(),
                    },
                ),
                (
                    sid_strided,
                    Stmt::For {
                        axis: AxisId(1),
                        start: SymExpr::Const(8),
                        end: SymExpr::Const(40),
                        step: SymExpr::Const(2),
                        parallel: false,
                        domain: WorkDomainId(0),
                        carries: vec![(
                            ValId(2),
                            DType::F32,
                            PureExpr::Val(ValId(2)),
                            PureExpr::Val(ValId(2)),
                        )],
                        body: empty_block(),
                    },
                ),
                (
                    sid_unknown,
                    Stmt::For {
                        axis: AxisId(2),
                        start: SymExpr::Const(0),
                        end: SymExpr::Extent {
                            tensor: TensorId(0),
                            axis: 1,
                        },
                        step: SymExpr::Const(1),
                        parallel: false,
                        domain: WorkDomainId(0),
                        carries: vec![(
                            ValId(3),
                            DType::F32,
                            PureExpr::Val(ValId(3)),
                            PureExpr::Val(ValId(3)),
                        )],
                        body: empty_block(),
                    },
                ),
            ],
        };
        let mut stmt_map = HashMap::new();
        index_source_stmts(&body, &mut stmt_map);

        // Operand tensor has pitched row extent 4096, while the prefix loop only
        // reduces `0..32` -> must resolve `32`, never `4096`.
        let mut extent_nat_exprs = HashMap::new();
        extent_nat_exprs.insert((TensorId(0), 1), NativeNatExpr::Dimension("K_dyn".into()));
        extent_nat_exprs.insert((TensorId(1), 1), NativeNatExpr::Constant(4096));
        let param_nat_exprs = HashMap::new();
        let statics = BTreeMap::new();

        assert_eq!(
            resolve_contract_logical_k(
                &[sid_prefix],
                &stmt_map,
                "prefix_gemv",
                &extent_nat_exprs,
                &param_nat_exprs,
                &statics,
            ),
            Some(32)
        );
        assert_eq!(
            resolve_contract_logical_k(
                &[sid_strided],
                &stmt_map,
                "strided_gemv",
                &extent_nat_exprs,
                &param_nat_exprs,
                &statics,
            ),
            Some(16)
        );
        // Unbound symbolic K must return `None` (`CandidateCost::Unknown`).
        assert_eq!(
            resolve_contract_logical_k(
                &[sid_unknown],
                &stmt_map,
                "unknown_gemv",
                &extent_nat_exprs,
                &param_nat_exprs,
                &statics,
            ),
            None
        );
    }

    /// `mvrdbs #4`: Split-K and MRW roofline billing must use the kernel's
    /// final `MultiRowWarpMapping` coverage (`16` outputs/CTA for 2560 columns
    /// across 160 CTAs) rather than provisional `Contract.tile_n` (subgroup
    /// width `32`, which overbilled `5120` columns per partition and in merge).
    #[test]
    fn mvrdbs_4_split_k_mrw_coverage_bills_final_mrw_tile_not_subgroup_width() {
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, SymExpr, WorkDomainId,
        };
        use seismic_schedule::{
            AccessMode, CodeWordSchedule, DispatchGrid, MultiRowWarpMapping, PlanBuilder,
            PlanOptimality, ResourceBudget, ScheduledGraph, StepNode, TargetContext,
            WarpRowLayout,
        };

        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65_536,
            max_smem_bytes_per_sm: 65_536,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 65_535, 65_535]),
        };
        let empty_prog = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            tensors: vec![],
            params: vec![],
            work_domains: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            result: seismic_loop_ir::RegionValue::Tuple(vec![]),
            use_edges: vec![],
        };
        let mut builder = PlanBuilder::new(&empty_prog, target);
        let budget = ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        let mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(2560),
            tile_n: 16,
            rows_per_warp: 4,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: vec![],
        };
        let partial_id = builder
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph { nodes: vec![] },
                DispatchGrid::Direct([
                    SymExpr::Const(160),
                    SymExpr::Const(1),
                    SymExpr::Const(4),
                ]),
                [128, 1, 1],
                budget,
                Some(mrw.clone()),
            )
            .expect("push MRW partial kernel");
        let tail_mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(2500),
            ..mrw
        };
        let tail_id = builder
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph { nodes: vec![] },
                DispatchGrid::Direct([
                    SymExpr::Const(157),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [128, 1, 1],
                budget,
                Some(tail_mrw),
            )
            .expect("push MRW tail kernel");
        let plain_id = builder
            .push_kernel(
                ScheduledGraph { nodes: vec![] },
                DispatchGrid::Direct([
                    SymExpr::Const(80),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [128, 1, 1],
                budget,
            )
            .expect("push non-MRW kernel");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 0,
                states: 1,
            })
            .expect("finish artifact");
        let sg = artifact.step_graph();
        let StepNode::Kernel(mrw_kernel) = &sg.nodes()[partial_id.0] else {
            panic!("expected kernel");
        };
        let StepNode::Kernel(tail_kernel) = &sg.nodes()[tail_id.0] else {
            panic!("expected kernel");
        };
        let StepNode::Kernel(plain_kernel) = &sg.nodes()[plain_id.0] else {
            panic!("expected kernel");
        };

        let extents = HashMap::new();
        let params = HashMap::new();
        let statics = BTreeMap::new();

        // 2560 columns / 160 CTAs with provisional Contract.tile_n=32 vs final MRW tile_n=16:
        // Split-K Partial (split_k=4 -> 640 total CTAs): must bill 16 outputs/CTA (2560/partition).
        let (tm_p, tn_p, ctas_p) = resolve_contract_roofline_coverage(
            mrw_kernel,
            1,
            32,
            0,
            640,
            [160, 1, 4],
            "split_k_gemv",
            &extents,
            &params,
            &statics,
        );
        assert_eq!(tm_p, 1.0);
        assert_eq!(tn_p, 16.0);
        assert_eq!(ctas_p, 640);
        assert_eq!((ctas_p as f64 / 4.0) * tn_p, 2560.0);

        // Split-K Merge (160 CTAs): must bill 16 outputs/CTA (2560 total, never 5120).
        let (tm_m, tn_m, ctas_m) = resolve_contract_roofline_coverage(
            mrw_kernel,
            1,
            32,
            0,
            160,
            [160, 1, 1],
            "split_k_gemv",
            &extents,
            &params,
            &statics,
        );
        assert_eq!(tm_m, 1.0);
        assert_eq!(tn_m, 16.0);
        assert_eq!(ctas_m, 160);
        assert_eq!((ctas_m as f64) * tn_m, 2560.0);

        // Unaligned tail (2500 columns over 157 CTAs): total billed columns = 2500.
        let (_, tn_tail, ctas_tail) = resolve_contract_roofline_coverage(
            tail_kernel,
            1,
            32,
            0,
            157,
            [157, 1, 1],
            "tail_gemv",
            &extents,
            &params,
            &statics,
        );
        assert!(((ctas_tail as f64) * tn_tail - 2500.0).abs() < 1e-6);

        // Non-MRW kernel keeps Contract.tile_n.
        let (tm_plain, tn_plain, ctas_plain) = resolve_contract_roofline_coverage(
            plain_kernel,
            1,
            32,
            0,
            80,
            [80, 1, 1],
            "plain_gemv",
            &extents,
            &params,
            &statics,
        );
        assert_eq!((tm_plain, tn_plain, ctas_plain), (1.0, 32.0, 80));
    }

    /// `mxx7by #1`: Linearized MRW (`M = 4, N = 32, tile = (1, 16), maxY = 1`
    /// -> physical `grid = [8, 1, 1]`) and grid-strided kernels must bill their
    /// logical `(M, N)` tile iteration counts (`128` outputs, never `32`),
    /// never confusing linearized physical `grid.x` with N-only tiles.
    #[test]
    fn mxx7by_1_linearized_and_strided_mrw_roofline_coverage_bills_logical_mn_outputs() {
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, SymExpr, WorkDomainId,
        };
        use seismic_schedule::{
            AccessMode, CodeWordSchedule, CtaGridStrideDomain, DispatchGrid, GpuAxisDim,
            KernelSyncProtocol, MultiRowWarpMapping, PlanBuilder, PlanOptimality, ResourceBudget,
            RootExecutionMode, ScheduledCoordinateMap, ScheduledGraph, StepNode, TargetContext,
            WarpRowLayout,
        };

        let target = TargetContext {
            name: "test-sm120-mxx7by".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65_536,
            max_smem_bytes_per_sm: 65_536,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 1, 65_535]),
        };
        let empty_prog = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            tensors: vec![],
            params: vec![],
            work_domains: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            result: seismic_loop_ir::RegionValue::Tuple(vec![]),
            use_edges: vec![],
        };
        let mut builder = PlanBuilder::new(&empty_prog, target);
        let budget = ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };

        // 1. Linearized MRW: M = 4, N = 32, tile = (1, 16), maxY = 1 -> grid = [8, 1, 1].
        let lin_mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(32),
            tile_n: 16,
            rows_per_warp: 4,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(4),
            segments: vec![],
        };
        let lin_id = builder
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph { nodes: vec![] },
                DispatchGrid::Direct([SymExpr::Const(8), SymExpr::Const(1), SymExpr::Const(1)]),
                [128, 1, 1],
                budget,
                Some(lin_mrw.clone()),
            )
            .expect("push linearized MRW kernel");

        // 2. Unaligned linearized MRW: M = 5, N = 20, tile = (4, 16) -> 2 * 2 = 4 tiles.
        let unaligned_mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(20),
            tile_n: 16,
            tile_m: 4,
            logical_m: SymExpr::Const(5),
            ..lin_mrw.clone()
        };
        let unaligned_id = builder
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph { nodes: vec![] },
                DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)]),
                [128, 1, 1],
                budget,
                Some(unaligned_mrw),
            )
            .expect("push unaligned linearized MRW kernel");

        // 3. Strided linearized MRW: M = 4, N = 32, tile = (1, 16), physical grid.x capped at 4,
        //    logical grid-stride domain X = 8.
        let strided_mrw_cmap = ScheduledCoordinateMap {
            root_mode: RootExecutionMode::ParallelGrid,
            subgroup_size: 32,
            bindings: vec![],
            grid_stride_domains: vec![CtaGridStrideDomain {
                dim: GpuAxisDim::X,
                logical_extent: SymExpr::Const(8),
                physical_cap: 4,
            }],
        };
        let strided_mrw_id = builder
            .push_kernel_with_coordinate_map(
                ScheduledGraph { nodes: vec![] },
                DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)]),
                [128, 1, 1],
                budget,
                None,
                KernelSyncProtocol::default(),
                Some(lin_mrw),
                strided_mrw_cmap,
            )
            .expect("push strided linearized MRW kernel");

        // 4. Strided non-MRW contract: tile = (16, 16), physical grid = [4, 1, 1],
        //    logical grid-stride domain X = 10 -> must bill 10 logical tiles (2560 outputs).
        let strided_plain_cmap = ScheduledCoordinateMap {
            root_mode: RootExecutionMode::ParallelGrid,
            subgroup_size: 32,
            bindings: vec![],
            grid_stride_domains: vec![CtaGridStrideDomain {
                dim: GpuAxisDim::X,
                logical_extent: SymExpr::Const(10),
                physical_cap: 4,
            }],
        };
        let strided_plain_id = builder
            .push_kernel_with_coordinate_map(
                ScheduledGraph { nodes: vec![] },
                DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)]),
                [128, 1, 1],
                budget,
                None,
                KernelSyncProtocol::default(),
                None,
                strided_plain_cmap,
            )
            .expect("push strided non-MRW kernel");

        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 0,
                states: 1,
            })
            .expect("finish artifact");
        let sg = artifact.step_graph();
        let StepNode::Kernel(lin_k) = &sg.nodes()[lin_id.0] else {
            panic!("expected kernel");
        };
        let StepNode::Kernel(unaligned_k) = &sg.nodes()[unaligned_id.0] else {
            panic!("expected kernel");
        };
        let StepNode::Kernel(strided_mrw_k) = &sg.nodes()[strided_mrw_id.0] else {
            panic!("expected kernel");
        };
        let StepNode::Kernel(strided_plain_k) = &sg.nodes()[strided_plain_id.0] else {
            panic!("expected kernel");
        };

        let extents = HashMap::new();
        let params = HashMap::new();
        let statics = BTreeMap::new();

        // Linearized MRW: M = 4, N = 32, tile = (1, 16), grid = [8, 1, 1] -> 128 outputs.
        let (tm, tn, ctas) = resolve_contract_roofline_coverage(
            lin_k,
            1,
            32,
            0,
            8,
            [8, 1, 1],
            "linearized_mrw",
            &extents,
            &params,
            &statics,
        );
        assert_eq!((tm, tn, ctas), (1.0, 16.0, 8));
        assert_eq!((ctas as f64) * tm * tn, 128.0);

        // Unaligned linearized MRW: M = 5, N = 20, tile = (4, 16), grid = [4, 1, 1] -> 100 outputs.
        let (tm_u, tn_u, ctas_u) = resolve_contract_roofline_coverage(
            unaligned_k,
            4,
            32,
            0,
            4,
            [4, 1, 1],
            "unaligned_linearized_mrw",
            &extents,
            &params,
            &statics,
        );
        assert_eq!(ctas_u, 4);
        assert!(((ctas_u as f64) * tm_u * tn_u - 100.0).abs() < 1e-6);

        // Strided linearized MRW: physical grid = [4, 1, 1] but logical X = 8 -> 128 outputs.
        let (tm_s, tn_s, ctas_s) = resolve_contract_roofline_coverage(
            strided_mrw_k,
            1,
            32,
            0,
            4,
            [4, 1, 1],
            "strided_linearized_mrw",
            &extents,
            &params,
            &statics,
        );
        assert_eq!((tm_s, tn_s, ctas_s), (1.0, 16.0, 8));
        assert_eq!((ctas_s as f64) * tm_s * tn_s, 128.0);

        // Strided non-MRW contract: physical grid = [4, 1, 1], logical X = 10 -> 2560 outputs.
        let (tm_p, tn_p, ctas_p) = resolve_contract_roofline_coverage(
            strided_plain_k,
            16,
            16,
            0,
            4,
            [4, 1, 1],
            "strided_plain",
            &extents,
            &params,
            &statics,
        );
        assert_eq!((tm_p, tn_p, ctas_p), (16.0, 16.0, 10));
        assert_eq!((ctas_p as f64) * tm_p * tn_p, 2560.0);
    }

    /// Astra `m7bh9q #4`: For an empty segmented MRW sibling (`N = [0, 32]`,
    /// `M = 1`, `tile_n = 16`), `resolve_contract_roofline_coverage` MUST
    /// preserve `Some(0)` (known zero) distinct from `None` (unknown) so the
    /// empty sibling bills `0` outputs rather than falling back to the whole
    /// physical dispatch (`32` extra outputs).
    #[test]
    fn m7bh9q_4_empty_segmented_mrw_preserves_known_zero_outputs() {
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, SymExpr, WorkDomainId,
        };
        use seismic_schedule::{
            AccessMode, CodeWordSchedule, DispatchGrid, MultiRowWarpMapping, PlanBuilder,
            PlanOptimality, ResourceBudget, ScheduledGraph, SegmentedContractSlice, StepNode,
            TargetContext, WarpRowLayout,
        };

        let target = TargetContext {
            name: "test-sm120-m7bh9q-4".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65_536,
            max_smem_bytes_per_sm: 65_536,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let empty_prog = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            tensors: vec![],
            params: vec![],
            work_domains: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            result: seismic_loop_ir::RegionValue::Tuple(vec![]),
            use_edges: vec![],
        };
        let mut builder = PlanBuilder::new(&empty_prog, target);
        let budget = ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };

        // Segmented MRW with N = [0, 32], M = 1, tile_n = 16 -> physical grid = [2, 1, 1].
        let seg_mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(32),
            tile_n: 16,
            rows_per_warp: 4,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: vec![
                SegmentedContractSlice {
                    logical_n: SymExpr::Const(0),
                    cta_count: SymExpr::Const(0),
                    cta_base: SymExpr::Const(0),
                },
                SegmentedContractSlice {
                    logical_n: SymExpr::Const(32),
                    cta_count: SymExpr::Const(2),
                    cta_base: SymExpr::Const(0),
                },
            ],
        };
        let k_id = builder
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph { nodes: vec![] },
                DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(1)]),
                [128, 1, 1],
                budget,
                Some(seg_mrw),
            )
            .expect("push segmented MRW kernel");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 0,
                states: 1,
            })
            .expect("finish artifact");
        let StepNode::Kernel(seg_k) = &artifact.step_graph().nodes()[k_id.0] else {
            panic!("expected kernel");
        };

        let extents = HashMap::new();
        let params = HashMap::new();
        let statics = BTreeMap::new();

        // Sibling 0: N = 0 -> must bill 0 outputs (never fall back to the 2-CTA physical dispatch).
        let (tm0, tn0, ctas0) = resolve_contract_roofline_coverage(
            seg_k,
            1,
            32,
            0,
            2,
            [2, 1, 1],
            "empty_seg_mrw",
            &extents,
            &params,
            &statics,
        );
        assert_eq!((tm0, tn0, ctas0), (0.0, 0.0, 0));
        assert_eq!((ctas0 as f64) * tm0 * tn0, 0.0);

        // Sibling 1: N = 32 -> must bill 32 outputs.
        let (tm1, tn1, ctas1) = resolve_contract_roofline_coverage(
            seg_k,
            1,
            32,
            1,
            2,
            [2, 1, 1],
            "empty_seg_mrw",
            &extents,
            &params,
            &statics,
        );
        assert_eq!((tm1, tn1, ctas1), (1.0, 16.0, 2));
        assert_eq!((ctas1 as f64) * tm1 * tn1, 32.0);

        // Astra m2z3r8 #3: physical grid `[2, 1, 0]` (zero Z dim) must bill 0 outputs
        // and 0.0 ns in `estimate_roofline_ns` rather than clamping Z to 1 and billing 32!
        let (tm_z0, tn_z0, ctas_z0) = resolve_contract_roofline_coverage(
            seg_k,
            1,
            32,
            1,
            0,
            [2, 1, 0],
            "empty_seg_mrw",
            &extents,
            &params,
            &statics,
        );
        assert_eq!((tm_z0, tn_z0, ctas_z0), (0.0, 0.0, 0));

        let compiled_zero_z = CompiledLogicalEntry {
            artifact: Arc::new(artifact),
            source: ProgramSource {
                entries: vec![],
                text: String::new(),
            },
            extra_sources: vec![],
            spirv_words: None,
            entry_name: "empty_seg_mrw".to_string(),
            launch_dispatches: vec![NativeLaunchDispatch::Direct([
                NativeNatExpr::Constant(2),
                NativeNatExpr::Constant(1),
                NativeNatExpr::Constant(0),
            ])],
            protocol_steps: vec![],
            extent_nat_exprs: extents,
            param_nat_exprs: params,
            scratch_buffers: vec![],
            launch_scratch_layouts: vec![],
            launch_dynamic_smem_bytes: vec![0],
            origin_aligned_16b_ordinals: vec![],
            contiguous_layout_ordinals: vec![],
            decoded_weight_fits_f16_ordinals: vec![],
            ring_slot_layout_requirements: vec![],
            cpu_c_sources: vec![],
        };
        let mut physics = TargetPhysics::reference_for_tests();
        physics.stream_bw_gb_s = 100.0;
        physics.vec_fp32_tflops = 10.0;
        let est_ns = estimate_roofline_ns(
            &compiled_zero_z,
            &physics,
            None,
            None,
            &statics,
        );
        assert_eq!(
            est_ns,
            Some(0.0),
            "m2z3r8 #3: physical grid [2, 1, 0] must estimate 0.0 ns, got {est_ns:?}"
        );
    }
}
