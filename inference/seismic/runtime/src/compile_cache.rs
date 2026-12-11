//! Assumption-keyed, two-tier compilation cache for the 4-layer Seismic compiler
//! (`seismic-loop-ir` -> `seismic-operand` -> `seismic-schedule` -> `seismic-codegen`).
//!
//! ## Design Invariants (EP1–EP4 & Astra `m9nmhz` #6 / `m7564b` #1–#3)
//! 1. **Pure assumption/ISA/ABI key ([`FourLayerCacheKey`]):** hashes ONLY baked-in
//!    compiler assumptions — entry source identity, specialized representation/dtype
//!    signature, admission contract, target hardware limits & ISA flags (never cosmetic
//!    device names), baked ABI flags (including `tensor_strides` and every layout
//!    override consumed by `LoweringContext::with_program`), schedule knobs, exact
//!    `batch_m` (never pre-schedule clamped in runtime), and [`ShapeProofBits`].
//!    Volatile timing/measurement evidence ([`VolatileCompileEvidence`]) and live
//!    buffer views/generations NEVER enter the key.
//! 2. **Two-tier cache with single-flight deduplication ([`FourLayerCompileCache`]):**
//!    - **Tier 1 (in-process):** deduplicates identical [`FourLayerCacheKey`] builds
//!      across concurrent threads and repeated model layers, returning bit-identical
//!      [`CompiledLogicalEntry`] / [`CompiledEntryCacheRecord`] values.
//!    - **Tier 2 (persistent [`ArtifactStore`]):** persists full executable
//!      [`CompiledEntryCacheRecord`]s (including full executable [`ProtocolNode`]s /
//!      [`StepNode`]s, `ProgramSource`, `spirv_words`, `NativeLaunchDispatch`,
//!      `LaunchScratchLayout`, `origin_aligned_16b_ordinals`) under namespace
//!      [`FOUR_LAYER_CACHE_NAMESPACE`] and hydrates them directly inside
//!      [`FourLayerCompileCache::compile_logical_entry`] so warm loads skip 100% of
//!      Layers 1–4.
//! 3. **Fail-closed decoding:** every persistent record embeds a format magic, ABI
//!    version, and full [`FourLayerCacheKey`] verified on load; torn, outdated, or
//!    mismatched bytes degrade cleanly to a cache miss.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};

use seismic_codegen::lower::{
    AbiLayout, LaunchScratchLayout, LoweringContext, LoweringPolicy, QuantAccumulationAdmission,
};
use seismic_codegen::StorageCoherence;
use seismic_lang::checked::{LaunchGrid, NativeNatExpr};
use seismic_lang::entry::{LogicalEntry, ParameterKind, PortBinding, ResultKind, TensorAccess};
use seismic_lang::registry::representation_info;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, RegionValue, SymExpr, TensorId,
    ValId, WorkDomainId,
};
use seismic_native_target::{ArtifactKey, ArtifactStore, MemoryStore, ProgramEntry, ProgramSource};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, OperandFormat, TargetCapabilities};
use seismic_schedule::{
    AccessKind, AccessOwner, BarrierIntervalPlan, BarrierKind, ByteInterval, DagScratchPlan,
    DispatchGrid, GlobalSlot, GroupLiveBoundary, IntervalOp, KernelSyncProtocol, MbarrierOp,
    MbarrierPipelineSpec, MemoryAccess, MemorySpace, PageProtocolNode, PdlKernelContract,
    PipelineRole, PlanBuilder, PlanOptimality, ProtocolNode, ResourceBudget,
    ScheduleProgramOptions, ScratchTier, ScratchValueKey, ServedRowRange, SharedSlot,
    SlotRingLayout, StepEdge,
    StepEdgeKind, StepNode, StepNodeId, TargetContext, TargetPhysics, TensorBindRequirement,
    Uniformity, ValFootprint, ValScratchAllocation, ValueReplicationScope, WarpGroupAction,
    WarpGroupRegSpec, WarpRole, WarpSpecializationSpec,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::artifacts::ProgramStore;
use crate::compile_bridge::{
    compile_logical_entry_uncached_with_statics_and_vk_sat, CompileBridgeError,
    CompiledLogicalEntry, CompiledProtocolKind, CompiledProtocolStep, CpuKernelCSource,
    NativeLaunchDispatch,
};

/// `ArtifactStore` namespace storing persistent 4-layer [`CompiledEntryCacheRecord`]s.
pub const FOUR_LAYER_CACHE_NAMESPACE: &str = "seismic-4layer-entry";

/// `ArtifactStore` namespace storing persistent natively compiled CPU shared
/// library artifacts (`.so`/`.dylib`) hydrated via `dlopen` without invoking `cc`.
pub const FOUR_LAYER_CPU_BIN_NAMESPACE: &str = "seismic-4layer-cpu-bin";

/// Compiler ABI & cache-record schema version. Bump whenever any 4-layer
/// lowering, schedule ABI, or record serialization format changes.
pub const FOUR_LAYER_COMPILER_ABI_VERSION: u32 = 15;

/// Compile-time build identity of the 4-layer compiler dependency closure
/// (`<pkg-version>+src.<digest>`). Embedded in every [`FourLayerCacheKey`] so
/// persistent Tier 2 cache entries from an older compiler binary are never
/// silently reused after schedule, operand, or codegen edits.
pub const FOUR_LAYER_COMPILER_BUILD_ID: &str = env!("SEISMIC_FOUR_LAYER_COMPILER_BUILD");

/// Default maximum number of compiled entries retained in the Tier 1
/// in-process LRU cache.
pub const DEFAULT_IN_MEMORY_CACHE_CAPACITY: usize = 512;

/// Wire-format magic for persistent [`CompiledEntryCacheRecord`] payloads.
/// Bumped from `SEIS4L01` -> `SEIS4L02` when full [`KernelSyncProtocol`] and
/// [`DagScratchPlan`] persistence was added so older disk records fail closed
/// to a clean cache miss.
const RECORD_MAGIC: [u8; 8] = *b"SEIS4L02";

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn align_16b_elems(elems_per_block: u32, bytes_per_block: u32) -> u32 {
    let epb = elems_per_block.max(1);
    let bpb = bytes_per_block.max(1);
    epb.saturating_mul(16 / gcd_u32(bpb, 16))
}

fn dtype_elem_bytes(dtype: DType) -> u32 {
    match dtype {
        DType::F32 | DType::I32 | DType::U32 => 4,
        DType::F16 | DType::BF16 => 2,
        DType::U64 => 8,
        DType::Bool => 1,
    }
}

fn collect_format_divisors(fmt: &OperandFormat, k_divisors: &mut Vec<u32>, n_divisors: &mut Vec<u32>) {
    let epb = fmt.elems_per_block();
    if epb > 1 {
        k_divisors.push(epb);
    }
    if let Some(planes) = fmt.planes() {
        let group = u32::from(planes.group_elems);
        if group > 1 {
            k_divisors.push(group);
        }
    }
    let a16 = align_16b_elems(epb, fmt.bytes_per_block());
    if a16 > 1 {
        k_divisors.push(a16);
        if epb <= 1 {
            n_divisors.push(a16);
        }
    }
}

/// Structural divisibility, alignment, and explicitly baked static-extent proof
/// bits that can alter generated instructions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShapeProofBits {
    /// Sorted, deduplicated `(axis_role, divisor)` pairs proven to divide the
    /// corresponding static extent (`AXIS_M`, `AXIS_N`, `AXIS_K`). Divisors are
    /// derived from actual operand formats (`elems_per_block()`, scale
    /// `group_elems`, 16-byte row alignment in elements) and target
    /// MMA/subgroup/tile extents.
    pub divisibility_proofs: Vec<(u8, u32)>,
    pub head_dim_static: Option<u16>,
    pub static_m: Option<u32>,
    pub static_n: Option<u32>,
    pub static_k: Option<u32>,
}

impl ShapeProofBits {
    /// Axis role tag for static M extent (`LoweringContext::m_extent`).
    pub const AXIS_M: u8 = 0;
    /// Axis role tag for static N extent (`LoweringContext::n_extent`).
    pub const AXIS_N: u8 = 1;
    /// Axis role tag for static K extent (`LoweringContext::k_extent`).
    pub const AXIS_K: u8 = 2;

    /// Extract baked-in shape proof bits from a caller's [`LoweringContext`].
    pub fn from_lowering_context(ctx: &LoweringContext) -> Self {
        Self::collect(None, None, ctx)
    }

    /// Extract baked-in shape proof bits from the full compilation inputs
    /// (entry schema representations, target MMA/subgroup extents, and
    /// [`LoweringContext`]).
    pub fn from_inputs(
        entry: &LogicalEntry,
        target: &TargetContext,
        ctx: &LoweringContext,
    ) -> Self {
        Self::collect(Some(entry), Some(target), ctx)
    }

    fn collect(
        entry: Option<&LogicalEntry>,
        target: Option<&TargetContext>,
        ctx: &LoweringContext,
    ) -> Self {
        let mut m_divisors = Vec::new();
        let mut n_divisors = Vec::new();
        let mut k_divisors = Vec::new();

        for fmt in ctx.abi.tensor_formats.values() {
            collect_format_divisors(fmt, &mut k_divisors, &mut n_divisors);
        }
        if let Some(entry) = entry {
            let schema = entry.schema();
            for param in schema.parameters() {
                if let ParameterKind::Tensor { representation, .. } = &param.kind {
                    let info = representation_info(*representation);
                    if let Ok(fmt) = OperandFormat::from_registry_name(info.name) {
                        collect_format_divisors(&fmt, &mut k_divisors, &mut n_divisors);
                    }
                }
            }
            for result in schema.results() {
                if let ResultKind::Tensor { representation, .. } = &result.kind {
                    let info = representation_info(*representation);
                    if let Ok(fmt) = OperandFormat::from_registry_name(info.name) {
                        collect_format_divisors(&fmt, &mut k_divisors, &mut n_divisors);
                    }
                }
            }
        }
        for &eb in ctx.abi.tensor_elem_bytes.values() {
            if eb > 0 {
                let a16 = align_16b_elems(1, eb);
                if a16 > 1 {
                    k_divisors.push(a16);
                    n_divisors.push(a16);
                }
            }
        }
        for &dt in ctx.abi.tensor_dtypes.values() {
            let a16 = align_16b_elems(1, dtype_elem_bytes(dt));
            if a16 > 1 {
                k_divisors.push(a16);
                n_divisors.push(a16);
            }
        }
        if let Some(bx) = ctx.abi.block_dim_x {
            if bx > 1 {
                m_divisors.push(bx);
                n_divisors.push(bx);
            }
        }
        if let Some(target) = target {
            for mma in &target.supported_mmas {
                if mma.m > 1 {
                    m_divisors.push(mma.m);
                }
                if mma.n > 1 {
                    n_divisors.push(mma.n);
                }
                if mma.k > 1 {
                    k_divisors.push(mma.k);
                }
            }
            for sg in target.supported_subgroup_sizes {
                if sg > 1 {
                    n_divisors.push(sg);
                    k_divisors.push(sg);
                }
            }
        }

        let mut divisibility_proofs = Vec::new();
        for (axis_role, extent, divisors) in [
            (Self::AXIS_M, ctx.abi.m_extent, &m_divisors),
            (Self::AXIS_N, ctx.abi.n_extent, &n_divisors),
            (Self::AXIS_K, ctx.abi.k_extent, &k_divisors),
        ] {
            if let Some(ext) = extent {
                for &d in divisors {
                    if d > 1 && ext % d == 0 {
                        divisibility_proofs.push((axis_role, d));
                    }
                }
            }
        }
        divisibility_proofs.sort_unstable();
        divisibility_proofs.dedup();

        Self {
            divisibility_proofs,
            head_dim_static: ctx
                .policy
                .prefill_head_dim
                .and_then(|d| u16::try_from(d).ok()),
            static_m: ctx.abi.m_extent,
            static_n: ctx.abi.n_extent,
            static_k: ctx.abi.k_extent,
        }
    }
}

/// Serializable mirror of [`AdmitContract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CachedAdmitContract {
    Exact,
    Standard,
}

impl From<AdmitContract> for CachedAdmitContract {
    fn from(admit: AdmitContract) -> Self {
        match admit {
            AdmitContract::Exact => Self::Exact,
            AdmitContract::Standard => Self::Standard,
        }
    }
}

impl From<CachedAdmitContract> for AdmitContract {
    fn from(admit: CachedAdmitContract) -> Self {
        match admit {
            CachedAdmitContract::Exact => Self::Exact,
            CachedAdmitContract::Standard => Self::Standard,
        }
    }
}

/// Volatile runtime measurement telemetry and live buffer-binding state.
///
/// Kept strictly separate from [`FourLayerCacheKey`]: changing observed latency,
/// bandwidth measurements, live buffer addresses, or tensor generations MUST
/// NEVER invalidate a compiled 4-layer binary.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VolatileCompileEvidence {
    pub observed_latency_us: Option<f64>,
    pub measured_bandwidth_gb_s: Option<f64>,
    pub live_buffer_generation: u64,
    pub invocation_id: u64,
}

/// Assumption-, ISA-, and ABI-keyed identity for a 4-layer compiled entry.
///
/// Hashes ONLY baked-in compiler assumptions (entry source identity, specialized
/// representation/dtype signature, admission contract, target ISA & resource
/// limits, ABI flags including `tensor_strides`, schedule knobs, exact
/// `batch_m`, and [`ShapeProofBits`]). Never hashes volatile timing/measurement
/// evidence, cosmetic target names, or live buffer views/generations.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FourLayerCacheKey {
    pub compiler_abi_version: u32,
    pub compiler_build_id: String,
    pub entry_source_digest: [u8; 32],
    pub repr_signature_digest: [u8; 32],
    pub statics_digest: [u8; 32],
    pub admit: CachedAdmitContract,
    pub policy_digest: [u8; 32],
    pub target_isa_digest: [u8; 32],
    pub abi_flags_digest: [u8; 32],
    pub schedule_flags_digest: [u8; 32],
    pub batch_m: u32,
    pub shape_proofs: ShapeProofBits,
    pub s8_coop_mat_saturating: bool,
}

impl FourLayerCacheKey {
    /// Construct a [`FourLayerCacheKey`] from the exact baked-in compiler inputs.
    ///
    /// Returns `None` if `caps.batch_m == 0` (invalid batch size; caller lets
    /// `schedule_program_with_options` fail closed).
    pub fn try_from_inputs(
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
    ) -> Option<Self> {
        Self::try_from_inputs_with_statics(
            entry,
            admit,
            target,
            caps,
            options,
            lowering_ctx,
            &BTreeMap::new(),
        )
    }

    /// Construct a [`FourLayerCacheKey`] from the exact baked-in compiler inputs
    /// including specialized static dimension bindings (`NativeSpecialization::statics()`).
    ///
    /// Returns `None` if `caps.batch_m == 0` (invalid batch size; caller lets
    /// `schedule_program_with_options` fail closed).
    pub fn try_from_inputs_with_statics(
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
        statics: &BTreeMap<String, u64>,
    ) -> Option<Self> {
        Self::try_from_inputs_with_statics_and_vk_sat(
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
    pub fn try_from_inputs_with_statics_and_vk_sat(
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
        statics: &BTreeMap<String, u64>,
        s8_coop_mat_saturating: bool,
    ) -> Option<Self> {
        if caps.batch_m == 0 || options.row_range.is_some_and(|r| r.validate().is_err()) {
            return None;
        }
        let resolved_policy = lowering_ctx.policy.clone().resolve_for_target(
            admit,
            caps.backend,
            target.supports_in_dispatch_host_poll,
        );
        let shape_proofs = ShapeProofBits::from_inputs(entry, target, lowering_ctx);
        Some(Self {
            compiler_abi_version: FOUR_LAYER_COMPILER_ABI_VERSION,
            compiler_build_id: FOUR_LAYER_COMPILER_BUILD_ID.to_string(),
            entry_source_digest: hash_entry_source(entry),
            repr_signature_digest: hash_repr_signature(entry),
            statics_digest: hash_statics(entry, statics),
            admit: CachedAdmitContract::from(admit),
            policy_digest: hash_lowering_policy(&resolved_policy),
            target_isa_digest: hash_target_isa(target, caps),
            abi_flags_digest: hash_abi_layout(&lowering_ctx.abi),
            schedule_flags_digest: hash_schedule_flags(options),
            batch_m: options.effective_batch_m(caps.batch_m),
            shape_proofs,
            s8_coop_mat_saturating,
        })
    }

    /// Deterministic content-addressed [`ArtifactKey`] for Tier 2 [`ArtifactStore`]
    /// lookup and persistence.
    pub fn artifact_key(&self) -> ArtifactKey {
        let encoded = postcard::to_allocvec(self)
            .expect("FourLayerCacheKey serialization is infallible");
        ArtifactKey::of(&[b"seismic-4layer-cache-key-v11", encoded.as_slice()])
    }
}

/// Complete executable `StepNode` metadata persisted in Tier 2 cache records so
/// [`CompiledEntryCacheRecord::hydrate`] reconstructs a verified [`StepGraph`]
/// preserving every kernel launch and executable protocol node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CachedStepNode {
    Kernel {
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        bind_requirements: Vec<TensorBindRequirement>,
        in_dispatch_wait: Option<ProtocolNode>,
        #[serde(with = "KernelSyncProtocolSerde")]
        sync_protocol: KernelSyncProtocol,
    },
    HostWait(ProtocolNode),
    HostPublish(ProtocolNode),
    RequestPages(PageProtocolNode),
    AwaitPages(PageProtocolNode),
}

/// Persistent Tier 2 cache record capturing the complete lowered 4-layer
/// compiler output (PTX/MSL/SPIR-V/CPU sources, full executable [`StepNode`] /
/// [`ProtocolNode`] graph, authoritative per-tensor bind proof contract, ABI
/// layout, `LaunchScratchLayout`s, and `NativeLaunchDispatch` descriptors) so
/// warm loads hydrate directly into an executable [`CompiledLogicalEntry`]
/// skipping 100% of Layers 1–4.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledEntryCacheRecord {
    pub key: FourLayerCacheKey,
    pub entry_name: String,
    pub source_hash: u64,
    pub admit: CachedAdmitContract,
    pub optimality: PlanOptimality,
    pub bind_requirements: Vec<TensorBindRequirement>,
    #[serde(with = "ProgramSourceSerde")]
    pub source: ProgramSource,
    #[serde(with = "program_source_vec")]
    pub extra_sources: Vec<ProgramSource>,
    pub spirv_words: Option<Vec<u32>>,
    #[serde(with = "native_launch_dispatch_vec")]
    pub launch_dispatches: Vec<NativeLaunchDispatch>,
    pub launch_blocks: Vec<[u32; 3]>,
    pub launch_smem_bytes: Vec<u32>,
    pub launch_dynamic_smem_bytes: Vec<u32>,
    pub launch_step_nodes: Vec<usize>,
    pub step_nodes: Vec<CachedStepNode>,
    pub step_edges: Vec<StepEdge>,
    #[serde(with = "compiled_protocol_step_vec")]
    pub protocol_steps: Vec<CompiledProtocolStep>,
    pub extent_nat_exprs: HashMap<(TensorId, usize), NativeNatExpr>,
    pub param_nat_exprs: HashMap<ValId, NativeNatExpr>,
    pub scratch_buffers: Vec<(String, NativeNatExpr)>,
    pub launch_scratch_layouts: Vec<LaunchScratchLayout>,
    #[serde(with = "dag_scratch_plan_vec")]
    pub dag_scratch_plans: Vec<DagScratchPlan>,
    pub origin_aligned_16b_ordinals: Vec<usize>,
    pub contiguous_layout_ordinals: Vec<usize>,
    pub decoded_weight_fits_f16_ordinals: Vec<usize>,
    #[serde(default)]
    pub ring_slot_layout_requirements: Vec<crate::compile_bridge::RingSlotBindRequirement>,
    pub cpu_c_sources: Vec<CpuKernelCSource>,
}

impl CompiledEntryCacheRecord {
    /// Extract a persistent [`CompiledEntryCacheRecord`] from a freshly compiled
    /// [`CompiledLogicalEntry`].
    pub fn from_compiled(key: FourLayerCacheKey, compiled: &CompiledLogicalEntry) -> Self {
        let mut launch_blocks = Vec::new();
        let mut launch_smem_bytes = Vec::new();
        let mut launch_step_nodes = Vec::new();
        let mut step_nodes = Vec::with_capacity(compiled.artifact.step_graph().nodes().len());
        for (idx, node) in compiled.artifact.step_graph().nodes().iter().enumerate() {
            match node {
                StepNode::Kernel(kernel) => {
                    launch_blocks.push(kernel.block());
                    launch_smem_bytes.push(kernel.budget().smem_bytes);
                    launch_step_nodes.push(idx);
                    step_nodes.push(CachedStepNode::Kernel {
                        grid: kernel.grid().clone(),
                        block: kernel.block(),
                        budget: kernel.budget(),
                        bind_requirements: kernel.bind_requirements().to_vec(),
                        in_dispatch_wait: kernel.in_dispatch_wait().cloned(),
                        sync_protocol: kernel.sync_protocol().clone(),
                    });
                }
                StepNode::HostWait(proto) => step_nodes.push(CachedStepNode::HostWait(proto.clone())),
                StepNode::HostPublish(proto) => {
                    step_nodes.push(CachedStepNode::HostPublish(proto.clone()))
                }
                StepNode::RequestPages(page) => {
                    step_nodes.push(CachedStepNode::RequestPages(page.clone()))
                }
                StepNode::AwaitPages(page) => {
                    step_nodes.push(CachedStepNode::AwaitPages(page.clone()))
                }
            }
        }
        Self {
            key,
            entry_name: compiled.entry_name.clone(),
            source_hash: compiled.artifact.source_hash(),
            admit: CachedAdmitContract::from(compiled.artifact.admit()),
            optimality: compiled.artifact.optimality(),
            bind_requirements: compiled.artifact.bind_requirements().to_vec(),
            source: compiled.source.clone(),
            extra_sources: compiled.extra_sources.clone(),
            spirv_words: compiled.spirv_words.clone(),
            launch_dispatches: compiled.launch_dispatches.clone(),
            launch_blocks,
            launch_smem_bytes,
            launch_dynamic_smem_bytes: compiled.launch_dynamic_smem_bytes.clone(),
            launch_step_nodes,
            step_nodes,
            step_edges: compiled.artifact.step_graph().edges().to_vec(),
            protocol_steps: compiled.protocol_steps.clone(),
            extent_nat_exprs: compiled.extent_nat_exprs.clone(),
            param_nat_exprs: compiled.param_nat_exprs.clone(),
            scratch_buffers: compiled.scratch_buffers.clone(),
            launch_scratch_layouts: compiled.launch_scratch_layouts.clone(),
            dag_scratch_plans: compiled.artifact.dag_scratch_plans().to_vec(),
            origin_aligned_16b_ordinals: compiled.origin_aligned_16b_ordinals.clone(),
            contiguous_layout_ordinals: compiled.contiguous_layout_ordinals.clone(),
            decoded_weight_fits_f16_ordinals: compiled.decoded_weight_fits_f16_ordinals.clone(),
            ring_slot_layout_requirements: compiled.ring_slot_layout_requirements.clone(),
            cpu_c_sources: compiled.cpu_c_sources.clone(),
        }
    }

    /// Hydrate this persistent Tier 2 record directly into an executable
    /// [`CompiledLogicalEntry`] without running Layers 1–4 (`lift_entry`,
    /// `schedule_program_with_options`, `lower_scheduled_kernel`).
    ///
    /// Reconstructs and verifies the [`StepGraph`] via [`PlanBuilder`],
    /// preserving every kernel launch descriptor and executable protocol node
    /// (`HostWait`, `HostPublish`, `RequestPages`, `AwaitPages`, and
    /// `in_dispatch_wait`). Returns `None` (fail-closed cache miss) if the
    /// persisted graph fails verification against `target`.
    pub fn hydrate(&self, target: &TargetContext) -> Option<CompiledLogicalEntry> {
        let stub_program = LoopProgram {
            source_hash: self.source_hash,
            admit: AdmitContract::from(self.admit),
            params: Vec::new(),
            tensors: Vec::new(),
            work_domains: Vec::new(),
            use_edges: Vec::new(),
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
        };

        let mut builder = PlanBuilder::new(&stub_program, target.clone());
        let mut auto_indirect_edges: HashSet<StepEdge> = HashSet::new();

        for node in &self.step_nodes {
            match node {
                CachedStepNode::Kernel {
                    grid,
                    block,
                    budget,
                    bind_requirements,
                    in_dispatch_wait,
                    sync_protocol,
                } => {
                    let step_id = builder
                        .push_hydrated_kernel(
                            grid.clone(),
                            *block,
                            *budget,
                            bind_requirements.clone(),
                            in_dispatch_wait.clone(),
                            sync_protocol.clone(),
                        )
                        .ok()?;
                    if let DispatchGrid::Indirect { producer_step, .. } = grid {
                        auto_indirect_edges.insert(StepEdge {
                            from: *producer_step,
                            to: step_id,
                            kind: StepEdgeKind::Data,
                        });
                    }
                }
                CachedStepNode::HostWait(proto) => {
                    builder.push_host_wait(proto.clone());
                }
                CachedStepNode::HostPublish(proto) => {
                    builder.push_host_publish(proto.clone());
                }
                CachedStepNode::RequestPages(page) => {
                    builder.push_request_pages(page.clone());
                }
                CachedStepNode::AwaitPages(page) => {
                    builder.push_await_pages(page.clone());
                }
            }
        }

        builder.push_bind_requirements(&self.bind_requirements);
        for plan in &self.dag_scratch_plans {
            builder.push_dag_scratch_plan(plan.clone());
        }

        for edge in &self.step_edges {
            if auto_indirect_edges.contains(edge) {
                continue;
            }
            builder.push_edge(edge.from, edge.to, edge.kind);
        }

        let artifact = Arc::new(builder.finish(self.optimality).ok()?);
        if artifact.bind_requirements() != self.bind_requirements.as_slice() {
            return None;
        }
        let protocol_steps = crate::compile_bridge::extract_protocol_steps(artifact.step_graph());
        if protocol_steps != self.protocol_steps {
            return None;
        }

        if self.launch_dynamic_smem_bytes.len() != self.launch_dispatches.len() {
            return None;
        }

        Some(CompiledLogicalEntry {
            artifact,
            source: self.source.clone(),
            extra_sources: self.extra_sources.clone(),
            spirv_words: self.spirv_words.clone(),
            entry_name: self.entry_name.clone(),
            launch_dispatches: self.launch_dispatches.clone(),
            protocol_steps,
            extent_nat_exprs: self.extent_nat_exprs.clone(),
            param_nat_exprs: self.param_nat_exprs.clone(),
            scratch_buffers: self.scratch_buffers.clone(),
            launch_scratch_layouts: self.launch_scratch_layouts.clone(),
            launch_dynamic_smem_bytes: self.launch_dynamic_smem_bytes.clone(),
            origin_aligned_16b_ordinals: self.origin_aligned_16b_ordinals.clone(),
            contiguous_layout_ordinals: self.contiguous_layout_ordinals.clone(),
            decoded_weight_fits_f16_ordinals: self.decoded_weight_fits_f16_ordinals.clone(),
            ring_slot_layout_requirements: self.ring_slot_layout_requirements.clone(),
            cpu_c_sources: self.cpu_c_sources.clone(),
        })
    }

    /// Encode this record into a self-describing binary payload for [`ArtifactStore`].
    pub fn encode_bytes(&self) -> Vec<u8> {
        let payload = postcard::to_allocvec(self)
            .expect("CompiledEntryCacheRecord serialization is infallible");
        let mut out = Vec::with_capacity(RECORD_MAGIC.len() + 4 + payload.len());
        out.extend_from_slice(&RECORD_MAGIC);
        out.extend_from_slice(&FOUR_LAYER_COMPILER_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Decode a persistent record from `bytes`, verifying magic, ABI version,
    /// and exact [`FourLayerCacheKey`] match. Any corruption or mismatch returns
    /// `None` (clean cache miss).
    pub fn decode_bytes(bytes: &[u8], expected_key: &FourLayerCacheKey) -> Option<Self> {
        if bytes.len() < RECORD_MAGIC.len() + 4 {
            return None;
        }
        if bytes[..RECORD_MAGIC.len()] != RECORD_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(
            bytes[RECORD_MAGIC.len()..RECORD_MAGIC.len() + 4]
                .try_into()
                .ok()?,
        );
        if version != FOUR_LAYER_COMPILER_ABI_VERSION {
            return None;
        }
        let record: Self = postcard::from_bytes(&bytes[RECORD_MAGIC.len() + 4..]).ok()?;
        if &record.key != expected_key {
            return None;
        }
        Some(record)
    }
}

/// Snapshot of cache hit, miss, deduplication, compile, and eviction counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FourLayerCacheStats {
    /// Served directly from Tier 1 in-process cache (0 compiler layers run).
    pub in_memory_hits: u64,
    /// Served from Tier 2 persistent [`ArtifactStore`] (0 compiler layers run).
    pub disk_hits: u64,
    /// Missed both Tier 1 and Tier 2 and ran Layers 1–4.
    pub misses: u64,
    /// Concurrent requests that waited on an in-flight compile of the same key.
    pub dedup_waits: u64,
    /// Actual executions of Layers 1–4 (`compile_logical_entry_uncached`).
    pub compiles: u64,
    /// Entries evicted from Tier 1 in-process LRU cache due to capacity cap.
    pub evictions: u64,
}

struct LruNode<K, V> {
    key: K,
    value: V,
    prev: Option<usize>,
    next: Option<usize>,
}

/// O(1) bounded LRU cache backed by an arena-indexed doubly-linked list and a
/// key index map. Guarantees `len <= capacity` and `nodes.len() <= capacity`
/// with zero `unsafe` code.
struct BoundedLruCache<K, V> {
    capacity: usize,
    index: HashMap<K, usize>,
    nodes: Vec<Option<LruNode<K, V>>>,
    free_slots: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<K: Eq + std::hash::Hash + Clone, V> BoundedLruCache<K, V> {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            index: HashMap::new(),
            nodes: Vec::new(),
            free_slots: Vec::new(),
            head: None,
            tail: None,
        }
    }

    fn len(&self) -> usize {
        self.index.len()
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn clear(&mut self) {
        self.index.clear();
        self.nodes.clear();
        self.free_slots.clear();
        self.head = None;
        self.tail = None;
    }

    fn detach(&mut self, slot: usize) {
        let (prev, next) = {
            let node = self.nodes[slot]
                .as_mut()
                .expect("LRU detach slot must be occupied");
            let prev = node.prev.take();
            let next = node.next.take();
            (prev, next)
        };
        if let Some(p) = prev {
            self.nodes[p]
                .as_mut()
                .expect("LRU prev slot must be occupied")
                .next = next;
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            self.nodes[n]
                .as_mut()
                .expect("LRU next slot must be occupied")
                .prev = prev;
        } else {
            self.tail = prev;
        }
    }

    fn push_front(&mut self, slot: usize) {
        let old_head = self.head;
        {
            let node = self.nodes[slot]
                .as_mut()
                .expect("LRU push_front slot must be occupied");
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            self.nodes[h]
                .as_mut()
                .expect("LRU head slot must be occupied")
                .prev = Some(slot);
        } else {
            self.tail = Some(slot);
        }
        self.head = Some(slot);
    }

    fn move_to_front(&mut self, slot: usize) {
        if self.head == Some(slot) {
            return;
        }
        self.detach(slot);
        self.push_front(slot);
    }

    fn get(&mut self, key: &K) -> Option<&V> {
        let &slot = self.index.get(key)?;
        self.move_to_front(slot);
        Some(
            &self.nodes[slot]
                .as_ref()
                .expect("indexed LRU slot must be occupied")
                .value,
        )
    }

    /// Insert or update `(key, value)` as most-recently-used.
    /// Returns `true` if a least-recently-used entry was evicted to stay within `capacity`.
    fn insert(&mut self, key: K, value: V) -> bool {
        if self.capacity == 0 {
            return false;
        }
        if let Some(&slot) = self.index.get(&key) {
            self.nodes[slot]
                .as_mut()
                .expect("indexed LRU slot must be occupied")
                .value = value;
            self.move_to_front(slot);
            return false;
        }
        let mut evicted = false;
        while self.index.len() >= self.capacity {
            let lru_slot = self.tail.expect("non-empty LRU must have tail");
            self.detach(lru_slot);
            let old = self.nodes[lru_slot]
                .take()
                .expect("LRU tail slot must be occupied");
            self.index.remove(&old.key);
            self.free_slots.push(lru_slot);
            evicted = true;
        }
        let node = LruNode {
            key: key.clone(),
            value,
            prev: None,
            next: None,
        };
        let slot = if let Some(s) = self.free_slots.pop() {
            self.nodes[s] = Some(node);
            s
        } else {
            let s = self.nodes.len();
            self.nodes.push(Some(node));
            s
        };
        self.index.insert(key, slot);
        self.push_front(slot);
        evicted
    }
}

/// Two-tier compilation cache with bounded Tier 1 LRU storage, single-flight
/// in-process deduplication, and persistent Tier 2 [`ArtifactStore`] backing.
pub struct FourLayerCompileCache {
    store: Arc<dyn ArtifactStore>,
    entries: Mutex<BoundedLruCache<FourLayerCacheKey, Arc<CompiledLogicalEntry>>>,
    in_flight: Mutex<HashSet<FourLayerCacheKey>>,
    in_flight_cv: Condvar,
    in_memory_hits: AtomicU64,
    disk_hits: AtomicU64,
    misses: AtomicU64,
    dedup_waits: AtomicU64,
    compiles: AtomicU64,
    evictions: AtomicU64,
}

static GLOBAL_FOUR_LAYER_CACHE: LazyLock<FourLayerCompileCache> =
    LazyLock::new(|| FourLayerCompileCache::new(ProgramStore::user()));

impl FourLayerCompileCache {
    /// The process-wide 4-layer cache backed by [`ProgramStore::user`]
    /// (`DirectoryStore` under `XDG_CACHE_HOME/seismic/programs/artifacts/seismic-4layer-entry`).
    pub fn global() -> &'static Self {
        &GLOBAL_FOUR_LAYER_CACHE
    }

    /// Create a cache backed by an explicit Tier 2 [`ArtifactStore`] (e.g., a
    /// dedicated `DirectoryStore` or [`MemoryStore`] for tests) with the default
    /// Tier 1 LRU capacity ([`DEFAULT_IN_MEMORY_CACHE_CAPACITY`]).
    pub fn new(store: Arc<dyn ArtifactStore>) -> Self {
        Self::with_capacity(store, DEFAULT_IN_MEMORY_CACHE_CAPACITY)
    }

    /// Create a cache backed by an explicit Tier 2 [`ArtifactStore`] and an
    /// explicit Tier 1 in-process LRU entry cap.
    pub fn with_capacity(store: Arc<dyn ArtifactStore>, max_entries: usize) -> Self {
        Self {
            store,
            entries: Mutex::new(BoundedLruCache::new(max_entries)),
            in_flight: Mutex::new(HashSet::new()),
            in_flight_cv: Condvar::new(),
            in_memory_hits: AtomicU64::new(0),
            disk_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            dedup_waits: AtomicU64::new(0),
            compiles: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    /// Create an isolated in-memory cache backed by [`MemoryStore`].
    pub fn in_memory() -> Self {
        Self::new(Arc::new(MemoryStore::default()))
    }

    /// Create an isolated in-memory cache backed by [`MemoryStore`] with an
    /// explicit Tier 1 LRU entry cap.
    pub fn in_memory_with_capacity(max_entries: usize) -> Self {
        Self::with_capacity(Arc::new(MemoryStore::default()), max_entries)
    }

    /// The persistent Tier 2 [`ArtifactStore`] backing this cache.
    pub fn store(&self) -> &Arc<dyn ArtifactStore> {
        &self.store
    }

    /// Current number of entries resident in Tier 1 in-process LRU cache.
    pub fn in_memory_len(&self) -> usize {
        self.entries
            .lock()
            .expect("cache entries mutex not poisoned")
            .len()
    }

    /// Configured maximum number of entries retained in Tier 1 in-process LRU cache.
    pub fn in_memory_capacity(&self) -> usize {
        self.entries
            .lock()
            .expect("cache entries mutex not poisoned")
            .capacity()
    }

    /// Read current cache hit/miss/dedup/compile/eviction statistics.
    pub fn stats(&self) -> FourLayerCacheStats {
        FourLayerCacheStats {
            in_memory_hits: self.in_memory_hits.load(Ordering::Relaxed),
            disk_hits: self.disk_hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            dedup_waits: self.dedup_waits.load(Ordering::Relaxed),
            compiles: self.compiles.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }

    /// Drop Tier 1 in-process entries while keeping Tier 2 persistent
    /// [`ArtifactStore`] contents intact.
    pub fn clear_in_memory(&self) {
        self.entries
            .lock()
            .expect("cache entries mutex not poisoned")
            .clear();
    }

    fn insert_in_memory(&self, key: FourLayerCacheKey, entry: Arc<CompiledLogicalEntry>) {
        let evicted = self
            .entries
            .lock()
            .expect("cache entries mutex not poisoned")
            .insert(key, entry);
        if evicted {
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Look up a persistent Tier 2 [`CompiledEntryCacheRecord`] directly.
    pub fn load_persistent_record(
        &self,
        key: &FourLayerCacheKey,
    ) -> Option<CompiledEntryCacheRecord> {
        let artifact_key = key.artifact_key();
        let bytes = self.store.get(FOUR_LAYER_CACHE_NAMESPACE, &artifact_key)?;
        CompiledEntryCacheRecord::decode_bytes(&bytes, key)
    }

    /// Persist a [`CompiledEntryCacheRecord`] to Tier 2 [`ArtifactStore`].
    pub fn store_persistent_record(&self, record: &CompiledEntryCacheRecord) {
        let artifact_key = record.key.artifact_key();
        let bytes = record.encode_bytes();
        self.store
            .put(FOUR_LAYER_CACHE_NAMESPACE, &artifact_key, &bytes);
    }

    /// Compile `entry` with Tier 1 in-process bounded LRU caching, single-flight
    /// deduplication, and Tier 2 persistent record write-through.
    ///
    /// On a Tier 1 hit, skips 100% of Layers 1–4 and returns a shared
    /// `Arc<CompiledLogicalEntry>` with zero deep cloning.
    pub fn compile_logical_entry(
        &self,
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
    ) -> Result<Arc<CompiledLogicalEntry>, CompileBridgeError> {
        self.compile_logical_entry_with_statics(
            entry,
            admit,
            target,
            caps,
            options,
            lowering_ctx,
            &BTreeMap::new(),
        )
    }

    /// Compile `entry` with specialized static dimension bindings, Tier 1
    /// in-process bounded LRU caching, single-flight deduplication, and Tier 2
    /// persistent record write-through.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_logical_entry_with_statics(
        &self,
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
        statics: &BTreeMap<String, u64>,
    ) -> Result<Arc<CompiledLogicalEntry>, CompileBridgeError> {
        self.compile_logical_entry_with_statics_and_vk_sat(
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
    pub(crate) fn compile_logical_entry_with_statics_and_vk_sat(
        &self,
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
        statics: &BTreeMap<String, u64>,
        s8_coop_mat_saturating: bool,
    ) -> Result<Arc<CompiledLogicalEntry>, CompileBridgeError> {
        let Some(key) = FourLayerCacheKey::try_from_inputs_with_statics_and_vk_sat(
            entry,
            admit,
            target,
            caps,
            options,
            lowering_ctx,
            statics,
            s8_coop_mat_saturating,
        ) else {
            // Invalid `batch_m == 0`: let the scheduler fail closed cleanly.
            return compile_logical_entry_uncached_with_statics_and_vk_sat(
                entry,
                admit,
                target,
                caps,
                options,
                lowering_ctx,
                statics,
                s8_coop_mat_saturating,
            )
            .map(Arc::new);
        };

        self.compile_logical_entry_with_key(
            key,
            entry,
            admit,
            target,
            caps,
            options,
            lowering_ctx,
            statics,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_logical_entry_with_key(
        &self,
        key: FourLayerCacheKey,
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
        statics: &BTreeMap<String, u64>,
    ) -> Result<Arc<CompiledLogicalEntry>, CompileBridgeError> {
        loop {
            if let Some(hit) = self
                .entries
                .lock()
                .expect("cache entries mutex not poisoned")
                .get(&key)
                .cloned()
            {
                self.in_memory_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }

            let claimed = self.acquire_in_flight(&key);
            if !claimed {
                continue;
            }
            let _guard = InFlightGuard {
                cache: self,
                key: key.clone(),
            };

            // Double-check after acquiring the single-flight slot.
            if let Some(hit) = self
                .entries
                .lock()
                .expect("cache entries mutex not poisoned")
                .get(&key)
                .cloned()
            {
                self.in_memory_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }

            // Tier 2 persistent ArtifactStore lookup — hydrate directly into an
            // executable CompiledLogicalEntry skipping 100% of Layers 1–4!
            if let Some(record) = self.load_persistent_record(&key) {
                if let Some(hydrated) = record.hydrate(target) {
                    self.disk_hits.fetch_add(1, Ordering::Relaxed);
                    let compiled_arc = Arc::new(hydrated);
                    self.insert_in_memory(key, Arc::clone(&compiled_arc));
                    return Ok(compiled_arc);
                }
            }

            self.misses.fetch_add(1, Ordering::Relaxed);
            self.compiles.fetch_add(1, Ordering::Relaxed);

            let compiled = compile_logical_entry_uncached_with_statics_and_vk_sat(
                entry,
                admit,
                target,
                caps,
                options,
                lowering_ctx,
                statics,
                key.s8_coop_mat_saturating,
            )?;

            let record = CompiledEntryCacheRecord::from_compiled(key.clone(), &compiled);
            self.store_persistent_record(&record);

            let compiled_arc = Arc::new(compiled);
            self.insert_in_memory(key, Arc::clone(&compiled_arc));

            return Ok(compiled_arc);
        }
    }

    /// Compile or load a [`CompiledEntryCacheRecord`] through both Tier 1
    /// (in-process) and Tier 2 (persistent [`ArtifactStore`]).
    ///
    /// On either a Tier 1 hit OR a Tier 2 persistent disk hit, skips 100% of
    /// Layers 1–4 (`lift_entry`, `schedule_program_with_options`,
    /// `lower_scheduled_kernel`). Derives the record on demand from the single
    /// Tier 1 [`CompiledLogicalEntry`] authority (zero duplicate in-memory
    /// record storage).
    pub fn compile_logical_entry_record(
        &self,
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
    ) -> Result<CompiledEntryCacheRecord, CompileBridgeError> {
        self.compile_logical_entry_record_with_statics(
            entry,
            admit,
            target,
            caps,
            options,
            lowering_ctx,
            &BTreeMap::new(),
        )
    }

    /// Compile or load a [`CompiledEntryCacheRecord`] with specialized static
    /// dimension bindings through Tier 1 and Tier 2 caches.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_logical_entry_record_with_statics(
        &self,
        entry: &LogicalEntry,
        admit: AdmitContract,
        target: &TargetContext,
        caps: TargetCapabilities,
        options: &ScheduleProgramOptions,
        lowering_ctx: &LoweringContext,
        statics: &BTreeMap<String, u64>,
    ) -> Result<CompiledEntryCacheRecord, CompileBridgeError> {
        let Some(key) = FourLayerCacheKey::try_from_inputs_with_statics(
            entry,
            admit,
            target,
            caps,
            options,
            lowering_ctx,
            statics,
        ) else {
            let compiled = compile_logical_entry_uncached_with_statics_and_vk_sat(
                entry,
                admit,
                target,
                caps,
                options,
                lowering_ctx,
                statics,
                false,
            )?;
            // Unreachable when `batch_m == 0`, since scheduler rejects it.
            unreachable!(
                "batch_m == 0 unexpectedly compiled: {}",
                compiled.entry_name
            );
        };

        let compiled = self.compile_logical_entry_with_key(
            key.clone(),
            entry,
            admit,
            target,
            caps,
            options,
            lowering_ctx,
            statics,
        )?;
        Ok(CompiledEntryCacheRecord::from_compiled(key, &compiled))
    }

    fn acquire_in_flight(&self, key: &FourLayerCacheKey) -> bool {
        let mut flight = self
            .in_flight
            .lock()
            .expect("cache in_flight mutex not poisoned");
        if flight.contains(key) {
            self.dedup_waits.fetch_add(1, Ordering::Relaxed);
            while flight.contains(key) {
                flight = self
                    .in_flight_cv
                    .wait(flight)
                    .expect("cache in_flight mutex not poisoned");
            }
            false
        } else {
            flight.insert(key.clone());
            true
        }
    }

    fn release_in_flight(&self, key: &FourLayerCacheKey) {
        let mut flight = self
            .in_flight
            .lock()
            .expect("cache in_flight mutex not poisoned");
        flight.remove(key);
        drop(flight);
        self.in_flight_cv.notify_all();
    }
}

struct InFlightGuard<'a> {
    cache: &'a FourLayerCompileCache,
    key: FourLayerCacheKey,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.cache.release_in_flight(&self.key);
    }
}

// ---------------------------------------------------------------------------
// Deterministic Key Hashing Helpers (Zero Volatile Evidence, Zero SKU Strings)
// ---------------------------------------------------------------------------

fn hash_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_f64(h: &mut Sha256, v: f64) {
    let bits = if v.is_nan() {
        0x7ff8_0000_0000_0000u64
    } else if v == 0.0 {
        0u64
    } else {
        v.to_bits()
    };
    h.update(bits.to_le_bytes());
}

fn hash_sym_expr(h: &mut Sha256, expr: &SymExpr) {
    match expr {
        SymExpr::Const(v) => {
            h.update([0u8]);
            h.update(v.to_le_bytes());
        }
        SymExpr::Axis(AxisId(id)) => {
            h.update([1u8]);
            h.update(id.to_le_bytes());
        }
        SymExpr::Extent { tensor, axis } => {
            h.update([2u8]);
            h.update(tensor.0.to_le_bytes());
            h.update((*axis as u64).to_le_bytes());
        }
        SymExpr::Param(ValId(id)) => {
            h.update([3u8]);
            h.update(id.to_le_bytes());
        }
        SymExpr::Add(a, b) => {
            h.update([4u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::Sub(a, b) => {
            h.update([5u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::Mul(a, b) => {
            h.update([6u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::FloorDiv(a, b) => {
            h.update([7u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::CeilDiv(a, b) => {
            h.update([8u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::Min(a, b) => {
            h.update([9u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
        SymExpr::Max(a, b) => {
            h.update([10u8]);
            hash_sym_expr(h, a);
            hash_sym_expr(h, b);
        }
    }
}

fn hash_dtype(h: &mut Sha256, dtype: DType) {
    let tag: u8 = match dtype {
        DType::F32 => 1,
        DType::BF16 => 2,
        DType::F16 => 3,
        DType::I32 => 4,
        DType::U32 => 5,
        DType::Bool => 6,
        DType::U64 => 7,
    };
    h.update([tag]);
}

fn hash_mma_elem(h: &mut Sha256, elem: MmaElem) {
    let tag: u8 = match elem {
        MmaElem::F16 => 1,
        MmaElem::BF16 => 2,
        MmaElem::TF32 => 3,
        MmaElem::S8 => 4,
        MmaElem::NvFp4 => 5,
        MmaElem::MxFp4 => 6,
        MmaElem::MxFp8 => 7,
        MmaElem::F32 => 8,
        MmaElem::S32 => 9,
    };
    h.update([tag]);
}

fn hash_mma_spec(h: &mut Sha256, spec: &MmaSpec) {
    let MmaSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        block_scaled,
    } = *spec;
    h.update(m.to_le_bytes());
    h.update(n.to_le_bytes());
    h.update(k.to_le_bytes());
    hash_mma_elem(h, a);
    hash_mma_elem(h, b);
    hash_mma_elem(h, acc);
    h.update([u8::from(block_scaled)]);
}

pub(crate) fn hash_entry_source(entry: &LogicalEntry) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"entry-source-v1");
    h.update(entry.identity().digest());
    h.update(entry.module_hash().digest());
    let root_name = entry.program().family(entry.program().root()).name();
    hash_str(&mut h, root_name);
    h.finalize().into()
}

pub(crate) fn hash_repr_signature(entry: &LogicalEntry) -> [u8; 32] {
    let schema = entry.schema();
    let mut h = Sha256::new();
    h.update(b"repr-signature-v1");

    h.update((schema.dimensions().len() as u64).to_le_bytes());
    for dim in schema.dimensions() {
        hash_str(&mut h, &dim.name);
    }

    h.update((schema.parameters().len() as u64).to_le_bytes());
    for param in schema.parameters() {
        hash_str(&mut h, &param.name);
        match param.binding {
            PortBinding::Ordinary => h.update([0u8]),
            PortBinding::Awaited => h.update([1u8]),
            PortBinding::Slab { rows_per_slab } => {
                h.update([2u8]);
                match rows_per_slab {
                    None => h.update([0u8]),
                    Some(pid) => {
                        h.update([1u8]);
                        h.update((schema.parameter_ordinal(pid) as u64).to_le_bytes());
                    }
                }
            }
        }
        match &param.kind {
            ParameterKind::Tensor {
                access,
                representation,
                axes,
            } => {
                h.update([1u8]);
                let access_tag: u8 = match access {
                    TensorAccess::Owned => 0,
                    TensorAccess::Shared => 1,
                    TensorAccess::Mutable => 2,
                    TensorAccess::Host { write: false } => 3,
                    TensorAccess::Host { write: true } => 4,
                };
                h.update([access_tag]);
                h.update(representation.key().to_le_bytes());
                h.update((axes.len() as u64).to_le_bytes());
            }
            ParameterKind::Scalar { dtype, .. } => {
                h.update([2u8]);
                hash_dtype(&mut h, *dtype);
            }
            ParameterKind::Index { .. } => {
                h.update([3u8]);
            }
            ParameterKind::Range { .. } => {
                h.update([4u8]);
            }
        }
    }

    h.update((schema.results().len() as u64).to_le_bytes());
    for result in schema.results() {
        match &result.kind {
            ResultKind::Tensor {
                representation,
                axes,
            } => {
                h.update([1u8]);
                h.update(representation.key().to_le_bytes());
                h.update((axes.len() as u64).to_le_bytes());
            }
            ResultKind::Scalar(dtype) => {
                h.update([2u8]);
                hash_dtype(&mut h, *dtype);
            }
            ResultKind::Index { .. } => {
                h.update([3u8]);
            }
            ResultKind::Range { .. } => {
                h.update([4u8]);
            }
        }
    }

    h.finalize().into()
}

fn hash_statics(entry: &LogicalEntry, statics: &BTreeMap<String, u64>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"statics-v1");
    let declared_dims: HashSet<&str> = entry
        .schema()
        .dimensions()
        .iter()
        .map(|d| d.name.as_str())
        .collect();
    let mut count = 0u64;
    for (name, _) in statics {
        if declared_dims.contains(name.as_str()) {
            count += 1;
        }
    }
    h.update(count.to_le_bytes());
    for (name, &val) in statics {
        if declared_dims.contains(name.as_str()) {
            hash_str(&mut h, name);
            h.update(val.to_le_bytes());
        }
    }
    h.finalize().into()
}

pub(crate) fn hash_target_isa(target: &TargetContext, caps: TargetCapabilities) -> [u8; 32] {
    // Exhaustive destructuring guarantees any new field added to `TargetContext`
    // or `TargetCapabilities` is a compile error until explicitly hashed or
    // documented as intentionally excluded (EP3: correct by construction).
    let TargetContext {
        name: _, // cosmetic label only, never used by scheduler or codegen
        max_threads_per_cta,
        max_ctas_per_sm,
        max_smem_bytes_per_cta,
        max_smem_bytes_per_sm,
        max_regs_per_thread,
        max_regs_per_sm,
        reg_alloc_granularity,
        supported_subgroup_sizes,
        supported_mmas,
        supports_in_dispatch_host_poll,
        supports_shared_u16,
        max_grid_dim,
    } = target;
    let TargetCapabilities {
        backend,
        batch_m: _, // stored and hashed separately in FourLayerCacheKey::batch_m
    } = caps;

    let mut h = Sha256::new();
    h.update(b"target-isa-v2");
    h.update(max_threads_per_cta.to_le_bytes());
    h.update(max_ctas_per_sm.to_le_bytes());
    h.update(max_smem_bytes_per_cta.to_le_bytes());
    h.update(max_smem_bytes_per_sm.to_le_bytes());
    h.update(max_regs_per_thread.to_le_bytes());
    h.update(max_regs_per_sm.to_le_bytes());
    h.update(reg_alloc_granularity.to_le_bytes());
    h.update(supported_subgroup_sizes[0].to_le_bytes());
    h.update(supported_subgroup_sizes[1].to_le_bytes());
    h.update((supported_mmas.len() as u64).to_le_bytes());
    for mma in supported_mmas {
        hash_mma_spec(&mut h, mma);
    }
    h.update([u8::from(*supports_in_dispatch_host_poll)]);
    h.update([u8::from(*supports_shared_u16)]);
    match max_grid_dim {
        Some(dims) => {
            h.update([1u8]);
            for d in dims {
                h.update(d.to_le_bytes());
            }
        }
        None => h.update([0u8]),
    }

    match backend {
        BackendTarget::Cuda {
            sm_arch,
            has_nvfp4_mma,
            has_dp4a,
            has_bf16,
        } => {
            h.update([1u8]);
            h.update(sm_arch.to_le_bytes());
            h.update([
                u8::from(has_nvfp4_mma),
                u8::from(has_dp4a),
                u8::from(has_bf16),
            ]);
        }
        BackendTarget::Metal {
            gpu_family,
            has_simdgroup_matrix,
            has_nax_int8,
            has_bf16,
        } => {
            h.update([2u8]);
            h.update(gpu_family.to_le_bytes());
            h.update([
                u8::from(has_simdgroup_matrix),
                u8::from(has_nax_int8),
                u8::from(has_bf16),
            ]);
        }
        BackendTarget::Vulkan {
            subgroup_size,
            has_coop_mat,
            has_int8_coop_mat,
            has_int_dot,
            has_bf16,
        } => {
            h.update([3u8]);
            h.update(subgroup_size.to_le_bytes());
            h.update([
                u8::from(has_coop_mat),
                u8::from(has_int8_coop_mat),
                u8::from(has_int_dot),
                u8::from(has_bf16),
            ]);
        }
        BackendTarget::Cpu {
            has_sme2,
            has_neon_sdot,
            has_avx512_vnni,
        } => {
            h.update([4u8]);
            h.update([
                u8::from(has_sme2),
                u8::from(has_neon_sdot),
                u8::from(has_avx512_vnni),
            ]);
        }
    }
    h.finalize().into()
}

fn hash_observable_target(h: &mut Sha256, target: &seismic_lang::precision::ObservableTarget) {
    match target {
        seismic_lang::precision::ObservableTarget::ResultLeaf(path) => {
            h.update([0u8]);
            h.update((path.len() as u64).to_le_bytes());
            for &idx in path {
                h.update(idx.to_le_bytes());
            }
        }
        seismic_lang::precision::ObservableTarget::MutableParam(ord) => {
            h.update([1u8]);
            h.update(ord.to_le_bytes());
        }
        seismic_lang::precision::ObservableTarget::Checkpoint(ord) => {
            h.update([2u8]);
            h.update(ord.to_le_bytes());
        }
    }
}

fn hash_precision_bound(h: &mut Sha256, bound: &seismic_lang::precision::PrecisionBound) {
    match *bound {
        seismic_lang::precision::PrecisionBound::Exact => h.update([0u8]),
        seismic_lang::precision::PrecisionBound::FidelityMargin {
            margin_bits,
            floor_rms,
        } => {
            h.update([1u8]);
            h.update(margin_bits.get().to_bits().to_le_bytes());
            h.update(floor_rms.get().to_bits().to_le_bytes());
        }
        seismic_lang::precision::PrecisionBound::RelativeRms(max_rel_rms) => {
            h.update([2u8]);
            h.update(max_rel_rms.get().to_bits().to_le_bytes());
        }
    }
}

/// Deterministically and exhaustively hash a [`seismic_lang::precision::PrecisionContract`]
/// into `h` (EP3: every variant and field is matched exhaustively).
pub fn hash_precision_contract(
    h: &mut Sha256,
    contract: &seismic_lang::precision::PrecisionContract,
) {
    match contract {
        seismic_lang::precision::PrecisionContract::Exact => {
            h.update([0u8]);
        }
        seismic_lang::precision::PrecisionContract::FidelityMargin {
            margin_bits,
            floor_rms,
        } => {
            h.update([1u8]);
            h.update(margin_bits.get().to_bits().to_le_bytes());
            h.update(floor_rms.get().to_bits().to_le_bytes());
        }
        seismic_lang::precision::PrecisionContract::RelativeRms(max_rel_rms) => {
            h.update([2u8]);
            h.update(max_rel_rms.get().to_bits().to_le_bytes());
        }
        seismic_lang::precision::PrecisionContract::PerObservable {
            default,
            per_observable,
        } => {
            h.update([3u8]);
            hash_precision_bound(h, default);
            h.update((per_observable.len() as u64).to_le_bytes());
            for (target, bounds) in per_observable {
                hash_observable_target(h, target);
                h.update((bounds.len() as u64).to_le_bytes());
                for bound in bounds {
                    hash_precision_bound(h, bound);
                }
            }
        }
    }
}

/// Deterministically hash the resolved immutable [`LoweringPolicy`].
pub fn hash_lowering_policy(policy: &LoweringPolicy) -> [u8; 32] {
    // Exhaustive destructuring guarantees any new field added to
    // `LoweringPolicy` is a compile error until explicitly hashed (EP3).
    let LoweringPolicy {
        precision,
        admit,
        quant_accum_admission,
        quant_accum_explicit: _, // already resolved before hashing
        pdl_policy,
        prefill_head_dim,
        use_tma_warp_spec,
        persistent_sm_count,
        supports_in_dispatch_host_poll,
    } = policy;

    let mut h = Sha256::new();
    h.update(b"lowering-policy-v2");
    hash_precision_contract(&mut h, precision);
    h.update([match admit {
        AdmitContract::Exact => 0u8,
        AdmitContract::Standard => 1u8,
    }]);
    match *quant_accum_admission {
        QuantAccumulationAdmission::WideF32 => h.update([0u8]),
        QuantAccumulationAdmission::ProvenF16x2 { max_abs_x } => {
            h.update([1u8]);
            let bits = if max_abs_x.is_nan() {
                0x7fc0_0000u32
            } else if max_abs_x == 0.0 {
                0u32
            } else {
                max_abs_x.to_bits()
            };
            h.update(bits.to_le_bytes());
        }
        QuantAccumulationAdmission::QuantizedActI8 => h.update([2u8]),
    }
    h.update([u8::from(pdl_policy.enabled)]);
    h.update(pdl_policy.producer_waves.to_le_bytes());
    for opt in [*prefill_head_dim, *persistent_sm_count] {
        match opt {
            Some(v) => {
                h.update([1u8]);
                h.update(v.to_le_bytes());
            }
            None => h.update([0u8]),
        }
    }
    h.update([u8::from(*use_tma_warp_spec)]);
    h.update([u8::from(*supports_in_dispatch_host_poll)]);
    h.finalize().into()
}

fn hash_abi_layout(abi: &AbiLayout) -> [u8; 32] {
    // Exhaustive destructuring guarantees any new field added to `AbiLayout`
    // is a compile error until explicitly hashed or documented as derived (EP3).
    let AbiLayout {
        tensor_ordinals,
        tensor_elem_bytes,
        tensor_dtypes,
        tensor_formats,
        tensor_unsupported_reprs,
        tensor_extents,
        tensor_strides,
        tensor_byte_offsets,
        tensor_origin_aligned_16b,
        tensor_coherence,
        record_port_tensors,
        slab_tensors,
        awaited_tensors,
        slab_rows_words,
        record_param_names,
        record_result_ordinals,
        launch_scratch: _, // derived per-launch from DagScratchPlan / ProgramScratchWorkspacePlan
        param_words,
        extent_params,
        stride_params,
        block_dim_x,
        k_extent,
        m_extent,
        n_extent,
    } = abi;

    let mut h = Sha256::new();
    h.update(b"abi-flags-v11");

    // Sorted deterministic traversal for all sets & maps.
    let mut tensor_coherence_sorted: Vec<(u32, u8)> = tensor_coherence
        .iter()
        .map(|(t, c)| {
            let tag = match c {
                StorageCoherence::DeviceLocal => 0u8,
                StorageCoherence::HostVisible => 1u8,
                StorageCoherence::Awaited => 2u8,
            };
            (t.0, tag)
        })
        .collect();
    tensor_coherence_sorted.sort_unstable();
    h.update((tensor_coherence_sorted.len() as u64).to_le_bytes());
    for (tid, tag) in tensor_coherence_sorted {
        h.update(tid.to_le_bytes());
        h.update([tag]);
    }
    let mut record_names: Vec<&String> = record_param_names.iter().collect();
    record_names.sort();
    h.update((record_names.len() as u64).to_le_bytes());
    for name in record_names {
        hash_str(&mut h, name);
    }

    let mut record_results: Vec<u32> = record_result_ordinals.iter().copied().collect();
    record_results.sort_unstable();
    h.update((record_results.len() as u64).to_le_bytes());
    for ord in record_results {
        h.update(ord.to_le_bytes());
    }

    let mut record_port_tensors_sorted: Vec<u32> = record_port_tensors.iter().map(|t| t.0).collect();
    record_port_tensors_sorted.sort_unstable();
    h.update((record_port_tensors_sorted.len() as u64).to_le_bytes());
    for tid in record_port_tensors_sorted {
        h.update(tid.to_le_bytes());
    }

    let mut awaited_tensors_sorted: Vec<u32> = awaited_tensors.iter().map(|t| t.0).collect();
    awaited_tensors_sorted.sort_unstable();
    h.update((awaited_tensors_sorted.len() as u64).to_le_bytes());
    for tid in awaited_tensors_sorted {
        h.update(tid.to_le_bytes());
    }

    let mut slab_tensors_sorted: Vec<u32> = slab_tensors.iter().map(|t| t.0).collect();
    slab_tensors_sorted.sort_unstable();
    h.update((slab_tensors_sorted.len() as u64).to_le_bytes());
    for tid in slab_tensors_sorted {
        h.update(tid.to_le_bytes());
    }

    let mut slab_words: Vec<(u32, usize)> = slab_rows_words
        .iter()
        .map(|(t, &w)| (t.0, w))
        .collect();
    slab_words.sort_unstable();
    h.update((slab_words.len() as u64).to_le_bytes());
    for (tid, word) in slab_words {
        h.update(tid.to_le_bytes());
        h.update((word as u64).to_le_bytes());
    }

    let mut tensor_ordinals_sorted: Vec<(u32, usize)> = tensor_ordinals
        .iter()
        .map(|(t, &ord)| (t.0, ord))
        .collect();
    tensor_ordinals_sorted.sort_unstable();
    h.update((tensor_ordinals_sorted.len() as u64).to_le_bytes());
    for (tid, ord) in tensor_ordinals_sorted {
        h.update(tid.to_le_bytes());
        h.update((ord as u64).to_le_bytes());
    }

    let mut tensor_elem_bytes_sorted: Vec<(u32, u32)> = tensor_elem_bytes
        .iter()
        .map(|(t, &eb)| (t.0, eb))
        .collect();
    tensor_elem_bytes_sorted.sort_unstable();
    h.update((tensor_elem_bytes_sorted.len() as u64).to_le_bytes());
    for (tid, eb) in tensor_elem_bytes_sorted {
        h.update(tid.to_le_bytes());
        h.update(eb.to_le_bytes());
    }

    let mut tensor_dtypes_sorted: Vec<(u32, DType)> = tensor_dtypes
        .iter()
        .map(|(t, &dt)| (t.0, dt))
        .collect();
    tensor_dtypes_sorted.sort_by_key(|(t, _)| *t);
    h.update((tensor_dtypes_sorted.len() as u64).to_le_bytes());
    for (tid, dt) in tensor_dtypes_sorted {
        h.update(tid.to_le_bytes());
        hash_dtype(&mut h, dt);
    }

    let mut tensor_formats_sorted: Vec<(u32, u32, &str)> = tensor_formats
        .iter()
        .map(|(t, fmt)| (t.0, fmt.repr().key(), fmt.name()))
        .collect();
    tensor_formats_sorted.sort_by_key(|(t, _, _)| *t);
    h.update((tensor_formats_sorted.len() as u64).to_le_bytes());
    for (tid, repr_key, name) in tensor_formats_sorted {
        h.update(tid.to_le_bytes());
        h.update(repr_key.to_le_bytes());
        hash_str(&mut h, name);
    }

    let mut tensor_unsupported: Vec<(u32, &String)> = tensor_unsupported_reprs
        .iter()
        .map(|(t, msg)| (t.0, msg))
        .collect();
    tensor_unsupported.sort_by_key(|(t, _)| *t);
    h.update((tensor_unsupported.len() as u64).to_le_bytes());
    for (tid, msg) in tensor_unsupported {
        h.update(tid.to_le_bytes());
        hash_str(&mut h, msg);
    }

    let mut tensor_extents_sorted: Vec<(u32, &Vec<SymExpr>)> = tensor_extents
        .iter()
        .map(|(t, exts)| (t.0, exts))
        .collect();
    tensor_extents_sorted.sort_by_key(|(t, _)| *t);
    h.update((tensor_extents_sorted.len() as u64).to_le_bytes());
    for (tid, exts) in tensor_extents_sorted {
        h.update(tid.to_le_bytes());
        h.update((exts.len() as u64).to_le_bytes());
        for ext in exts {
            hash_sym_expr(&mut h, ext);
        }
    }

    let mut tensor_strides_sorted: Vec<(u32, &Vec<SymExpr>)> = tensor_strides
        .iter()
        .map(|(t, strides)| (t.0, strides))
        .collect();
    tensor_strides_sorted.sort_by_key(|(t, _)| *t);
    h.update((tensor_strides_sorted.len() as u64).to_le_bytes());
    for (tid, strides) in tensor_strides_sorted {
        h.update(tid.to_le_bytes());
        h.update((strides.len() as u64).to_le_bytes());
        for stride in strides {
            hash_sym_expr(&mut h, stride);
        }
    }

    let mut byte_offsets: Vec<(u32, &SymExpr)> = tensor_byte_offsets
        .iter()
        .map(|(t, sym)| (t.0, sym))
        .collect();
    byte_offsets.sort_by_key(|(t, _)| *t);
    h.update((byte_offsets.len() as u64).to_le_bytes());
    for (tid, sym) in byte_offsets {
        h.update(tid.to_le_bytes());
        hash_sym_expr(&mut h, sym);
    }

    let mut aligned_16b: Vec<u32> = tensor_origin_aligned_16b.iter().map(|t| t.0).collect();
    aligned_16b.sort_unstable();
    h.update((aligned_16b.len() as u64).to_le_bytes());
    for tid in aligned_16b {
        h.update(tid.to_le_bytes());
    }

    let mut param_words_sorted: Vec<(u32, usize)> = param_words
        .iter()
        .map(|(v, &w)| (v.0, w))
        .collect();
    param_words_sorted.sort_unstable();
    h.update((param_words_sorted.len() as u64).to_le_bytes());
    for (vid, word) in param_words_sorted {
        h.update(vid.to_le_bytes());
        h.update((word as u64).to_le_bytes());
    }

    let mut extent_params_sorted: Vec<(u32, usize, usize)> = extent_params
        .iter()
        .map(|((t, ax), &w)| (t.0, *ax, w))
        .collect();
    extent_params_sorted.sort_unstable();
    h.update((extent_params_sorted.len() as u64).to_le_bytes());
    for (tid, ax, word) in extent_params_sorted {
        h.update(tid.to_le_bytes());
        h.update((ax as u64).to_le_bytes());
        h.update((word as u64).to_le_bytes());
    }

    let mut stride_params_sorted: Vec<(u32, usize, usize)> = stride_params
        .iter()
        .map(|((t, ax), &w)| (t.0, *ax, w))
        .collect();
    stride_params_sorted.sort_unstable();
    h.update((stride_params_sorted.len() as u64).to_le_bytes());
    for (tid, ax, word) in stride_params_sorted {
        h.update(tid.to_le_bytes());
        h.update((ax as u64).to_le_bytes());
        h.update((word as u64).to_le_bytes());
    }

    for opt in [*block_dim_x, *k_extent, *m_extent, *n_extent] {
        match opt {
            Some(v) => {
                h.update([1u8]);
                h.update(v.to_le_bytes());
            }
            None => h.update([0u8]),
        }
    }

    h.finalize().into()
}

fn hash_target_physics(h: &mut Sha256, p: &TargetPhysics) {
    // Exhaustive destructuring guarantees any new field added to `TargetPhysics`
    // is a compile error until explicitly hashed (EP3: correct by construction).
    let TargetPhysics {
        num_sms,
        l2_bytes,
        stream_bw_gb_s,
        vec_fp32_tflops,
        tc_tflops,
        tc_fma_ops_per_clk,
        sfu_ops_per_clk,
        clock_ghz,
        launch_overhead_us,
        has_pdl,
        dynamic_caching_union_tax,
        has_opaque_cooperative_tensor,
        active_operand_bytes,
        mem_latency_ns,
        l2_bw_gb_s,
        max_warps_per_sm,
        max_load_vector_bytes,
    } = *p;

    h.update(num_sms.to_le_bytes());
    h.update(l2_bytes.to_le_bytes());
    hash_f64(h, stream_bw_gb_s);
    hash_f64(h, vec_fp32_tflops);
    hash_f64(h, tc_tflops);
    hash_f64(h, tc_fma_ops_per_clk);
    hash_f64(h, sfu_ops_per_clk);
    hash_f64(h, clock_ghz);
    hash_f64(h, launch_overhead_us);
    h.update([
        u8::from(has_pdl),
        u8::from(dynamic_caching_union_tax),
        u8::from(has_opaque_cooperative_tensor),
    ]);
    h.update(active_operand_bytes.to_le_bytes());
    hash_f64(h, mem_latency_ns);
    hash_f64(h, l2_bw_gb_s);
    h.update(max_warps_per_sm.to_le_bytes());
    h.update(max_load_vector_bytes.to_le_bytes());
}

pub fn hash_schedule_flags(options: &ScheduleProgramOptions) -> [u8; 32] {
    // Exhaustive destructuring guarantees any new field added to
    // `ScheduleProgramOptions` or `SlotRingLayout` is a compile error until
    // explicitly hashed (EP3: correct by construction).
    let ScheduleProgramOptions {
        min_ctas_per_sm,
        split_k,
        wy_chunk_size,
        physics,
        slot_ring_layout,
        page_lookahead_depth,
        row_range,
        admit_quantized_act_i8,
        precision,
    } = options;

    let mut h = Sha256::new();
    h.update(b"schedule-flags-v6");
    h.update(min_ctas_per_sm.to_le_bytes());
    h.update(split_k.to_le_bytes());
    h.update(wy_chunk_size.to_le_bytes());
    hash_target_physics(&mut h, physics);
    match slot_ring_layout {
        None => h.update([0u8]),
        Some(ring) => {
            let SlotRingLayout {
                flight_slots,
                slot_stride_bytes,
                req_offset_bytes,
                ans_offset_bytes,
            } = *ring;
            h.update([1u8]);
            h.update(flight_slots.to_le_bytes());
            h.update(slot_stride_bytes.to_le_bytes());
            h.update(req_offset_bytes.to_le_bytes());
            h.update(ans_offset_bytes.to_le_bytes());
        }
    }
    h.update(page_lookahead_depth.to_le_bytes());
    match row_range {
        None => h.update([0u8]),
        Some(ServedRowRange { min_rows, max_rows }) => {
            h.update([1u8]);
            h.update(min_rows.to_le_bytes());
            match max_rows {
                None => h.update([0u8]),
                Some(max_rows) => {
                    h.update([1u8]);
                    h.update(max_rows.to_le_bytes());
                }
            }
        }
    }
    h.update([u8::from(*admit_quantized_act_i8)]);
    hash_precision_contract(&mut h, precision);
    h.finalize().into()
}

// ---------------------------------------------------------------------------
// Remote Serde Adapters for External DTOs (checked at compile time against
// the canonical definitions in `seismic-native-target` and `compile_bridge`).
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
#[serde(remote = "ProgramEntry")]
struct ProgramEntrySerde {
    symbol: String,
    group_size: Option<[u32; 3]>,
    constants: Vec<u32>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ProgramSource")]
struct ProgramSourceSerde {
    text: String,
    #[serde(with = "program_entry_vec")]
    entries: Vec<ProgramEntry>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "NativeLaunchDispatch")]
enum NativeLaunchDispatchSerde {
    Direct([NativeNatExpr; 3]),
    Indirect {
        command_tensor: TensorId,
        producer_step: StepNodeId,
        grid: LaunchGrid,
        byte_offset: u64,
        bound_groups: [NativeNatExpr; 3],
    },
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "CompiledProtocolKind")]
enum CompiledProtocolKindSerde {
    HostWait(ProtocolNode),
    HostPublish(ProtocolNode),
    RequestPages(PageProtocolNode),
    AwaitPages(PageProtocolNode),
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "CompiledProtocolStep")]
struct CompiledProtocolStepSerde {
    step_node: StepNodeId,
    #[serde(with = "CompiledProtocolKindSerde")]
    kind: CompiledProtocolKind,
}

macro_rules! serde_remote_vec {
    ($mod_name:ident, $remote_ty:ty, $serde_ty:literal) => {
        mod $mod_name {
            use super::*;
            use serde::{Deserializer, Serializer};

            #[derive(Serialize)]
            struct Ser<'a>(#[serde(with = $serde_ty)] &'a $remote_ty);

            #[derive(Deserialize)]
            struct De(#[serde(with = $serde_ty)] $remote_ty);

            pub fn serialize<S: Serializer>(v: &[$remote_ty], s: S) -> Result<S::Ok, S::Error> {
                s.collect_seq(v.iter().map(Ser))
            }

            pub fn deserialize<'de, D: Deserializer<'de>>(
                d: D,
            ) -> Result<Vec<$remote_ty>, D::Error> {
                Vec::<De>::deserialize(d).map(|items| items.into_iter().map(|w| w.0).collect())
            }
        }
    };
}

macro_rules! serde_remote_opt {
    ($mod_name:ident, $remote_ty:ty, $serde_ty:literal) => {
        mod $mod_name {
            use super::*;
            use serde::{Deserializer, Serializer};

            #[derive(Serialize)]
            struct Ser<'a>(#[serde(with = $serde_ty)] &'a $remote_ty);

            #[derive(Deserialize)]
            struct De(#[serde(with = $serde_ty)] $remote_ty);

            pub fn serialize<S: Serializer>(
                v: &Option<$remote_ty>,
                s: S,
            ) -> Result<S::Ok, S::Error> {
                match v {
                    Some(inner) => s.serialize_some(&Ser(inner)),
                    None => s.serialize_none(),
                }
            }

            pub fn deserialize<'de, D: Deserializer<'de>>(
                d: D,
            ) -> Result<Option<$remote_ty>, D::Error> {
                Option::<De>::deserialize(d).map(|opt| opt.map(|w| w.0))
            }
        }
    };
}

macro_rules! serde_remote_map {
    ($mod_name:ident, $key_ty:ty, $val_ty:ty, $val_serde_ty:literal) => {
        mod $mod_name {
            use super::*;
            use serde::{Deserializer, Serializer};

            #[derive(Serialize)]
            struct ValSer<'a>(#[serde(with = $val_serde_ty)] &'a $val_ty);

            #[derive(Deserialize)]
            struct ValDe(#[serde(with = $val_serde_ty)] $val_ty);

            pub fn serialize<S: Serializer>(
                map: &HashMap<$key_ty, $val_ty>,
                s: S,
            ) -> Result<S::Ok, S::Error> {
                s.collect_map(map.iter().map(|(k, v)| (k, ValSer(v))))
            }

            pub fn deserialize<'de, D: Deserializer<'de>>(
                d: D,
            ) -> Result<HashMap<$key_ty, $val_ty>, D::Error> {
                HashMap::<$key_ty, ValDe>::deserialize(d)
                    .map(|m| m.into_iter().map(|(k, v)| (k, v.0)).collect())
            }
        }
    };
}

serde_remote_vec!(program_entry_vec, ProgramEntry, "ProgramEntrySerde");
serde_remote_vec!(program_source_vec, ProgramSource, "ProgramSourceSerde");
serde_remote_vec!(
    native_launch_dispatch_vec,
    NativeLaunchDispatch,
    "NativeLaunchDispatchSerde"
);
serde_remote_vec!(
    compiled_protocol_step_vec,
    CompiledProtocolStep,
    "CompiledProtocolStepSerde"
);

// ---- KernelSyncProtocol remote serde adapters (checked against seismic-schedule) ----

#[derive(Serialize, Deserialize)]
#[serde(remote = "Uniformity")]
enum UniformitySerde {
    GridUniform,
    CtaUniform,
    WarpGroupUniform,
    SubgroupUniform,
    LaneDivergent,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "WarpRole")]
enum WarpRoleSerde {
    Producer,
    Consumer,
    Epilogue,
    Custom(u16),
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "WarpGroupAction")]
enum WarpGroupActionSerde {
    SetMaxNRegDec { regs: u32 },
    SetMaxNRegInc { regs: u32 },
    BarrierSync { barrier_id: u32 },
    Work,
}

serde_remote_vec!(warp_group_action_vec, WarpGroupAction, "WarpGroupActionSerde");

#[derive(Serialize, Deserialize)]
#[serde(remote = "WarpGroupRegSpec")]
struct WarpGroupRegSpecSerde {
    id: u16,
    #[serde(with = "WarpRoleSerde")]
    role: WarpRole,
    warps: u32,
    initial_regs_per_thread: u32,
    target_regs_per_thread: u32,
    #[serde(with = "warp_group_action_vec")]
    actions: Vec<WarpGroupAction>,
}

serde_remote_vec!(warp_group_reg_spec_vec, WarpGroupRegSpec, "WarpGroupRegSpecSerde");

#[derive(Serialize, Deserialize)]
#[serde(remote = "WarpSpecializationSpec")]
struct WarpSpecializationSpecSerde {
    subgroup_size: u32,
    #[serde(with = "warp_group_reg_spec_vec")]
    warp_groups: Vec<WarpGroupRegSpec>,
}

serde_remote_opt!(
    warp_specialization_spec_opt,
    WarpSpecializationSpec,
    "WarpSpecializationSpecSerde"
);

#[derive(Serialize, Deserialize)]
#[serde(remote = "PipelineRole")]
enum PipelineRoleSerde {
    Producer,
    Consumer,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "MbarrierOp")]
enum MbarrierOpSerde {
    Init {
        stage: Option<u8>,
        arrive_count: u32,
        #[serde(with = "UniformitySerde")]
        uniformity: Uniformity,
    },
    ProxyFenceAsync,
    ExpectTx {
        stage: u8,
        expect_bytes: u32,
    },
    TmaLoad {
        stage: u8,
        payload_bytes: u32,
    },
    ConsumerWaitFull {
        stage: u8,
        phase: u8,
    },
    ConsumerReadSmem {
        stage: u8,
    },
    ConsumerArriveEmpty {
        stage: u8,
    },
    ProducerWaitEmpty {
        stage: u8,
        phase: u8,
    },
    AdvanceStage {
        #[serde(with = "PipelineRoleSerde")]
        role: PipelineRole,
        next_stage: u8,
        next_phase: u8,
    },
    Invalidate {
        stage: Option<u8>,
    },
}

serde_remote_vec!(mbarrier_op_vec, MbarrierOp, "MbarrierOpSerde");

#[derive(Serialize, Deserialize)]
#[serde(remote = "MbarrierPipelineSpec")]
struct MbarrierPipelineSpecSerde {
    id: u32,
    num_stages: u8,
    expected_arrive_count: u32,
    initial_consumer_full_phase: u8,
    initial_producer_empty_phase: u8,
    #[serde(with = "mbarrier_op_vec")]
    ops: Vec<MbarrierOp>,
}

serde_remote_vec!(
    mbarrier_pipeline_spec_vec,
    MbarrierPipelineSpec,
    "MbarrierPipelineSpecSerde"
);

#[derive(Serialize, Deserialize)]
#[serde(remote = "BarrierKind")]
enum BarrierKindSerde {
    CtaSync,
    SubgroupCollective,
    WarpGroupNamed {
        participant_warps: u32,
        expected_threads: u32,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "MemorySpace")]
enum MemorySpaceSerde {
    Shared(u32),
    Global(u32),
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AccessKind")]
enum AccessKindSerde {
    Read,
    Write,
    AtomicReadWrite,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ByteInterval")]
struct ByteIntervalSerde {
    offset: u64,
    len: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "AccessOwner")]
enum AccessOwnerSerde {
    ThreadDisjoint,
    WarpGroup(u16),
    CtaShared,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "MemoryAccess")]
struct MemoryAccessSerde {
    node_idx: usize,
    #[serde(with = "MemorySpaceSerde")]
    space: MemorySpace,
    #[serde(with = "AccessKindSerde")]
    kind: AccessKind,
    #[serde(with = "ByteIntervalSerde")]
    byte_range: ByteInterval,
    stage: Option<u8>,
    #[serde(with = "AccessOwnerSerde")]
    owner: AccessOwner,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "IntervalOp")]
enum IntervalOpSerde {
    EnterRegion {
        #[serde(with = "UniformitySerde")]
        predicate_uniformity: Uniformity,
    },
    EnterScope {
        scope: ControlScopeId,
    },
    EnterValGuard {
        val: ValId,
    },
    ExitRegion,
    Barrier {
        id: u32,
        #[serde(with = "BarrierKindSerde")]
        kind: BarrierKind,
    },
    Access(#[serde(with = "MemoryAccessSerde")] MemoryAccess),
    AtomicSpinWait {
        tensor: TensorId,
    },
}

serde_remote_vec!(interval_op_vec, IntervalOp, "IntervalOpSerde");

#[derive(Serialize, Deserialize)]
#[serde(remote = "BarrierIntervalPlan")]
struct BarrierIntervalPlanSerde {
    #[serde(with = "interval_op_vec")]
    ops: Vec<IntervalOp>,
}

serde_remote_opt!(
    barrier_interval_plan_opt,
    BarrierIntervalPlan,
    "BarrierIntervalPlanSerde"
);

#[derive(Serialize, Deserialize)]
#[serde(remote = "KernelSyncProtocol")]
struct KernelSyncProtocolSerde {
    pdl: Option<PdlKernelContract>,
    #[serde(with = "warp_specialization_spec_opt")]
    warp_spec: Option<WarpSpecializationSpec>,
    #[serde(with = "mbarrier_pipeline_spec_vec")]
    mbarrier_pipelines: Vec<MbarrierPipelineSpec>,
    #[serde(with = "barrier_interval_plan_opt")]
    barrier_plan: Option<BarrierIntervalPlan>,
}

// ---- DagScratchPlan remote serde adapters (checked against seismic-schedule) ----

#[derive(Serialize, Deserialize)]
#[serde(remote = "ValFootprint")]
enum ValFootprintSerde {
    Static {
        elem_bytes: u32,
        elem_count: u64,
        scope: ValueReplicationScope,
    },
    Dynamic {
        elem_bytes: u32,
        elem_count: SymExpr,
        scope: ValueReplicationScope,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ValScratchAllocation")]
struct ValScratchAllocationSerde {
    key: ScratchValueKey,
    tier: ScratchTier,
    producer_stage: usize,
    producer_launch: usize,
    #[serde(with = "ValFootprintSerde")]
    footprint: ValFootprint,
    local_forwarding: Option<ScratchTier>,
    shared_slot: Option<SharedSlot>,
    external_slot: Option<GlobalSlot>,
    byte_offset: u64,
    byte_len: u64,
    aligned_bytes: u64,
}

serde_remote_map!(
    val_scratch_allocation_map,
    ScratchValueKey,
    ValScratchAllocation,
    "ValScratchAllocationSerde"
);

#[derive(Serialize, Deserialize)]
#[serde(remote = "GroupLiveBoundary")]
struct GroupLiveBoundarySerde {
    launch_idx: usize,
    stage_indices: Vec<usize>,
    live_ins: Vec<ScratchValueKey>,
    live_outs: Vec<ScratchValueKey>,
    internal_vals: Vec<ScratchValueKey>,
}

serde_remote_vec!(
    group_live_boundary_vec,
    GroupLiveBoundary,
    "GroupLiveBoundarySerde"
);

#[derive(Serialize, Deserialize)]
#[serde(remote = "DagScratchPlan")]
struct DagScratchPlanSerde {
    #[serde(with = "val_scratch_allocation_map")]
    allocations: HashMap<ScratchValueKey, ValScratchAllocation>,
    val_tensors: HashMap<ValId, TensorId>,
    #[serde(with = "group_live_boundary_vec")]
    group_boundaries: Vec<GroupLiveBoundary>,
    launch_staging_smem_bytes: Vec<u32>,
    launch_smem_bytes: Vec<u32>,
    total_global_workspace_bytes: u64,
    total_workspace_bytes: SymExpr,
}

serde_remote_vec!(dag_scratch_plan_vec, DagScratchPlan, "DagScratchPlanSerde");

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::checked::check_source;
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::dense;
    use seismic_schedule::{
        BufferRef, MemoryEffect, PdlRole, ScratchPrivatizationMode, SM120_NVFP4_MMA,
    };

    fn std_entry(name: &str, bindings: &ElementBindings) -> LogicalEntry {
        let module = check_source(seismic_std::sources()).expect("check embedded seismic-std");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("entry `{name}` not found in embedded seismic-std"));
        module
            .entry(info.id, bindings)
            .unwrap_or_else(|e| panic!("instantiate `{name}`: {e:?}"))
    }

    fn cuda_sm120_target(batch_m: u32) -> (TargetContext, TargetCapabilities) {
        let target = TargetContext {
            name: "cuda-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                SM120_NVFP4_MMA,
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m,
        };
        (target, caps)
    }

    #[test]
    fn bounded_lru_cache_evicts_lru_and_enforces_cap() {
        // Capacity 0 never retains entries and never panics.
        let mut zero = BoundedLruCache::<u32, &'static str>::new(0);
        assert!(!zero.insert(1, "a"));
        assert_eq!(zero.len(), 0);
        assert!(zero.get(&1).is_none());

        // Capacity 3: verify LRU promotion on get and eviction of untouched LRU.
        let mut lru = BoundedLruCache::<u32, &'static str>::new(3);
        assert!(!lru.insert(1, "a"));
        assert!(!lru.insert(2, "b"));
        assert!(!lru.insert(3, "c"));
        assert_eq!(lru.len(), 3);

        // Touch key 1 -> recency order (MRU -> LRU) is [1, 3, 2].
        assert_eq!(lru.get(&1), Some(&"a"));

        // Inserting key 4 must evict key 2 (the LRU), keeping [4, 1, 3].
        assert!(lru.insert(4, "d"));
        assert_eq!(lru.len(), 3);
        assert!(lru.nodes.len() <= 3, "arena must reuse evicted slots");
        assert!(lru.get(&2).is_none());
        assert_eq!(lru.get(&1), Some(&"a"));
        assert_eq!(lru.get(&3), Some(&"c"));
        assert_eq!(lru.get(&4), Some(&"d"));

        // Updating existing key 3 must not evict or grow len.
        assert!(!lru.insert(3, "c2"));
        assert_eq!(lru.len(), 3);
        assert_eq!(lru.get(&3), Some(&"c2"));

        // Clear resets state cleanly for reuse.
        lru.clear();
        assert_eq!(lru.len(), 0);
        assert!(!lru.insert(9, "z"));
        assert_eq!(lru.get(&9), Some(&"z"));
    }

    #[test]
    fn four_layer_cache_lru_eviction_and_tier2_fallback() {
        let bindings = ElementBindings::new()
            .bind("T", dense(DType::F32))
            .bind("U", dense(DType::F32));
        let entry = std_entry("gelu", &bindings);
        let options = ScheduleProgramOptions::for_tests();
        let lowering_ctx = LoweringContext::default();

        let (t1, c1) = cuda_sm120_target(1);
        let (t2, c2) = cuda_sm120_target(2);
        let (t4, c4) = cuda_sm120_target(4);

        let cache = FourLayerCompileCache::in_memory_with_capacity(2);
        assert_eq!(cache.in_memory_capacity(), 2);

        // Cold compile batch_m=1 and batch_m=2 -> fills Tier 1 to cap (2).
        let e1 = cache
            .compile_logical_entry(&entry, AdmitContract::Standard, &t1, c1, &options, &lowering_ctx)
            .expect("compile batch_m=1");
        let e2 = cache
            .compile_logical_entry(&entry, AdmitContract::Standard, &t2, c2, &options, &lowering_ctx)
            .expect("compile batch_m=2");
        assert_eq!(cache.in_memory_len(), 2);
        assert_eq!(cache.stats().compiles, 2);
        assert_eq!(cache.stats().evictions, 0);

        // Touch batch_m=1 -> Tier 1 hit, promotes batch_m=1 to MRU; batch_m=2 is now LRU.
        let e1_hit = cache
            .compile_logical_entry(&entry, AdmitContract::Standard, &t1, c1, &options, &lowering_ctx)
            .expect("tier1 hit batch_m=1");
        assert!(
            Arc::ptr_eq(&e1_hit, &e1),
            "Tier 1 cache hit must return the same Arc without deep-cloning"
        );
        assert_eq!(e1_hit, e1);
        assert_eq!(cache.stats().in_memory_hits, 1);

        // Cold compile batch_m=4 -> evicts LRU (batch_m=2), keeping {4, 1}.
        let _e4 = cache
            .compile_logical_entry(&entry, AdmitContract::Standard, &t4, c4, &options, &lowering_ctx)
            .expect("compile batch_m=4");
        assert_eq!(cache.in_memory_len(), 2);
        assert_eq!(cache.stats().compiles, 3);
        assert_eq!(cache.stats().evictions, 1);

        // batch_m=1 must still be in Tier 1 (0 disk hits).
        let rec1 = cache
            .compile_logical_entry_record(
                &entry,
                AdmitContract::Standard,
                &t1,
                c1,
                &options,
                &lowering_ctx,
            )
            .expect("tier1 record hit batch_m=1");
        assert_eq!(rec1.source, e1.source);
        assert_eq!(cache.stats().in_memory_hits, 2);
        assert_eq!(cache.stats().disk_hits, 0);

        // batch_m=2 was evicted from Tier 1, so it must hydrate from Tier 2 (0 recompiles!)
        // and evict batch_m=4 from Tier 1.
        let e2_hydrated = cache
            .compile_logical_entry(&entry, AdmitContract::Standard, &t2, c2, &options, &lowering_ctx)
            .expect("tier2 hit batch_m=2");
        assert_eq!(e2_hydrated.source, e2.source);
        assert_eq!(cache.in_memory_len(), 2);
        assert_eq!(cache.stats().compiles, 3);
        assert_eq!(cache.stats().disk_hits, 1);
        assert_eq!(cache.stats().evictions, 2);
    }

    #[test]
    fn tier2_round_trip_preserves_full_sync_protocol_and_dag_scratch_plans() {
        let bindings = ElementBindings::new()
            .bind("T", dense(DType::F32))
            .bind("U", dense(DType::F32));
        let entry = std_entry("gelu", &bindings);
        let (target, caps) = cuda_sm120_target(1);
        let options = ScheduleProgramOptions::for_tests();
        let lowering_ctx = LoweringContext::default();

        let key = FourLayerCacheKey::try_from_inputs(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
        )
        .expect("cache key");

        let cold = crate::compile_bridge::compile_logical_entry_uncached(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
        )
        .expect("cold compile");

        let mut record = CompiledEntryCacheRecord::from_compiled(key.clone(), &cold);

        // Attach a full, verifier-valid KernelSyncProtocol (pdl + warp_spec +
        // mbarrier_pipelines + barrier_plan) to the first kernel node.
        let full_sync = KernelSyncProtocol {
            pdl: Some(PdlKernelContract {
                role: PdlRole::Primary,
                producer_waves: Some(1),
                launch_post_dominated_by_exit: true,
                wait_dominates_primary_reads: true,
                effects: vec![
                    MemoryEffect::Write(BufferRef::Global(TensorId(0))),
                    MemoryEffect::PdlLaunchDependents {
                        has_device_barrier: true,
                    },
                ],
            }),
            warp_spec: Some(WarpSpecializationSpec {
                subgroup_size: 32,
                warp_groups: vec![
                    WarpGroupRegSpec {
                        id: 0,
                        role: WarpRole::Producer,
                        warps: 4,
                        initial_regs_per_thread: 128,
                        target_regs_per_thread: 40,
                        actions: vec![
                            WarpGroupAction::SetMaxNRegDec { regs: 40 },
                            WarpGroupAction::Work,
                        ],
                    },
                    WarpGroupRegSpec {
                        id: 1,
                        role: WarpRole::Consumer,
                        warps: 4,
                        initial_regs_per_thread: 128,
                        target_regs_per_thread: 216,
                        actions: vec![
                            WarpGroupAction::SetMaxNRegInc { regs: 216 },
                            WarpGroupAction::Work,
                        ],
                    },
                ],
            }),
            mbarrier_pipelines: vec![MbarrierPipelineSpec {
                id: 0,
                num_stages: 2,
                expected_arrive_count: 1,
                initial_consumer_full_phase: 0,
                initial_producer_empty_phase: 1,
                ops: vec![
                    MbarrierOp::Init {
                        stage: None,
                        arrive_count: 1,
                        uniformity: Uniformity::CtaUniform,
                    },
                    MbarrierOp::ProxyFenceAsync,
                    MbarrierOp::ExpectTx {
                        stage: 0,
                        expect_bytes: 1024,
                    },
                    MbarrierOp::TmaLoad {
                        stage: 0,
                        payload_bytes: 1024,
                    },
                    MbarrierOp::ConsumerWaitFull { stage: 0, phase: 0 },
                    MbarrierOp::ConsumerReadSmem { stage: 0 },
                    MbarrierOp::ConsumerArriveEmpty { stage: 0 },
                    MbarrierOp::ProducerWaitEmpty { stage: 0, phase: 1 },
                    MbarrierOp::AdvanceStage {
                        role: PipelineRole::Producer,
                        next_stage: 1,
                        next_phase: 1,
                    },
                    MbarrierOp::AdvanceStage {
                        role: PipelineRole::Consumer,
                        next_stage: 1,
                        next_phase: 0,
                    },
                    MbarrierOp::Invalidate { stage: None },
                ],
            }],
            barrier_plan: Some(BarrierIntervalPlan {
                ops: vec![
                    IntervalOp::EnterRegion {
                        predicate_uniformity: Uniformity::CtaUniform,
                    },
                    IntervalOp::Access(MemoryAccess {
                        node_idx: 0,
                        space: MemorySpace::Shared(0),
                        kind: AccessKind::Write,
                        byte_range: ByteInterval::new(0, 256),
                        stage: Some(0),
                        owner: AccessOwner::ThreadDisjoint,
                    }),
                    IntervalOp::Barrier {
                        id: 0,
                        kind: BarrierKind::CtaSync,
                    },
                    IntervalOp::Access(MemoryAccess {
                        node_idx: 1,
                        space: MemorySpace::Shared(0),
                        kind: AccessKind::Read,
                        byte_range: ByteInterval::new(0, 256),
                        stage: Some(0),
                        owner: AccessOwner::CtaShared,
                    }),
                    IntervalOp::ExitRegion,
                ],
            }),
        };

        let mut updated_kernel = false;
        for node in &mut record.step_nodes {
            if let CachedStepNode::Kernel { sync_protocol, .. } = node {
                *sync_protocol = full_sync.clone();
                updated_kernel = true;
                break;
            }
        }
        assert!(updated_kernel, "compiled entry must have at least one kernel");

        // Attach a non-trivial DagScratchPlan covering both static and dynamic allocations.
        let mut allocations = HashMap::new();
        allocations.insert(
            ScratchValueKey::Ssa(ValId(7)),
            ValScratchAllocation {
                key: ScratchValueKey::Ssa(ValId(7)),
                tier: ScratchTier::Shared,
                producer_stage: 0,
                producer_launch: 0,
                footprint: ValFootprint::Static {
                    elem_bytes: 4,
                    elem_count: 64,
                    scope: ValueReplicationScope::Cta,
                },
                local_forwarding: Some(ScratchTier::Shared),
                shared_slot: Some(SharedSlot {
                    byte_offset: 0,
                    byte_len: 256,
                    aligned_bytes: 256,
                }),
                external_slot: None,
                byte_offset: 0,
                byte_len: 256,
                aligned_bytes: 256,
            },
        );
        allocations.insert(
            ScratchValueKey::Tensor(TensorId(3)),
            ValScratchAllocation {
                key: ScratchValueKey::Tensor(TensorId(3)),
                tier: ScratchTier::Global,
                producer_stage: 1,
                producer_launch: 0,
                footprint: ValFootprint::Dynamic {
                    elem_bytes: 2,
                    elem_count: SymExpr::Extent {
                        tensor: TensorId(0),
                        axis: 0,
                    },
                    scope: ValueReplicationScope::Invocation,
                },
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(GlobalSlot::symbolic_slot(
                    SymExpr::Const(256),
                    SymExpr::Extent {
                        tensor: TensorId(0),
                        axis: 0,
                    },
                    SymExpr::Const(512),
                    ScratchPrivatizationMode::None,
                )),
                byte_offset: 0,
                byte_len: 0,
                aligned_bytes: 0,
            },
        );
        let mut val_tensors = HashMap::new();
        val_tensors.insert(ValId(7), TensorId(3));
        let scratch_plan = DagScratchPlan {
            allocations,
            val_tensors,
            group_boundaries: vec![GroupLiveBoundary {
                launch_idx: 0,
                stage_indices: vec![0, 1],
                live_ins: vec![ScratchValueKey::Tensor(TensorId(0))],
                live_outs: vec![ScratchValueKey::Tensor(TensorId(3))],
                internal_vals: vec![ScratchValueKey::Ssa(ValId(7))],
            }],
            launch_staging_smem_bytes: vec![1024],
            launch_smem_bytes: vec![256],
            total_global_workspace_bytes: 512,
            total_workspace_bytes: SymExpr::Const(768),
        };
        record.dag_scratch_plans = vec![scratch_plan.clone()];

        // Round-trip through binary wire encoding -> decoding -> hydration.
        let bytes = record.encode_bytes();
        let decoded = CompiledEntryCacheRecord::decode_bytes(&bytes, &key)
            .expect("record must decode cleanly");
        assert_eq!(decoded, record);

        // Old SEIS4L01 magic must fail closed cleanly.
        let mut old_magic_bytes = bytes.clone();
        old_magic_bytes[..8].copy_from_slice(b"SEIS4L01");
        assert!(CompiledEntryCacheRecord::decode_bytes(&old_magic_bytes, &key).is_none());

        let hydrated = decoded
            .hydrate(&target)
            .expect("record with full KernelSyncProtocol & DagScratchPlan must hydrate");

        let hydrated_kernel = hydrated
            .artifact
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("hydrated kernel node");
        assert_eq!(
            hydrated_kernel.sync_protocol(),
            &full_sync,
            "Tier-2 hydration must preserve full KernelSyncProtocol (pdl, warp_spec, mbarrier_pipelines, barrier_plan)"
        );
        assert_eq!(
            hydrated.artifact.dag_scratch_plans(),
            &[scratch_plan],
            "Tier-2 hydration must preserve DagScratchPlan metadata"
        );
    }

    #[test]
    fn as31_compiler_build_id_keys_and_invalidates_stale_cache_records() {
        let bindings = ElementBindings::new()
            .bind("T", dense(DType::F32))
            .bind("U", dense(DType::F32));
        let entry = std_entry("gelu", &bindings);
        let (target, caps) = cuda_sm120_target(1);
        let options = ScheduleProgramOptions::for_tests();
        let lowering_ctx = LoweringContext::default();

        let key = FourLayerCacheKey::try_from_inputs(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
        )
        .expect("cache key");
        assert_eq!(key.compiler_build_id, FOUR_LAYER_COMPILER_BUILD_ID);
        assert!(
            key.compiler_build_id.contains("+src."),
            "expected source-closure build fingerprint, got `{}`",
            key.compiler_build_id
        );

        let mut stale_key = key.clone();
        stale_key.compiler_build_id = "0.0.0+src.deadbeef0000".to_string();
        assert_ne!(
            key.artifact_key(),
            stale_key.artifact_key(),
            "different compiler_build_id must map to distinct Tier-2 ArtifactKey"
        );

        let cold = crate::compile_bridge::compile_logical_entry_uncached(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
        )
        .expect("cold compile");
        let stale_record = CompiledEntryCacheRecord::from_compiled(stale_key, &cold);
        let stale_bytes = stale_record.encode_bytes();
        assert!(
            CompiledEntryCacheRecord::decode_bytes(&stale_bytes, &key).is_none(),
            "stale compiler_build_id record must fail closed on decode"
        );
    }

    /// m33b6x #8 witness: `resolve_for_target` normalizes `LoweringPolicy::admit`
    /// to the caller's `AdmitContract`, so stale `ctx.policy.admit` values never
    /// produce divergent hashes for the same resolved contract.
    #[test]
    fn m33b6x_8_abi_flags_hash_does_not_duplicate_admit() {
        let mut ctx_std = LoweringContext::default();
        ctx_std.policy.admit = AdmitContract::Standard;
        let mut ctx_exact = LoweringContext::default();
        ctx_exact.policy.admit = AdmitContract::Exact;
        assert_eq!(
            hash_abi_layout(&ctx_std.abi),
            hash_abi_layout(&ctx_exact.abi),
            "m33b6x #8: LoweringPolicy::admit must not be hashed redundantly in abi_flags_hash"
        );
    }

    #[test]
    fn hash_schedule_flags_and_lowering_policy_exhaustively_hash_precision_contract() {
        use seismic_lang::precision::{ObservableTarget, PrecisionBound, PrecisionContract};

        let opts_exact =
            ScheduleProgramOptions::for_tests().with_precision(PrecisionContract::Exact);
        let opts_fm = ScheduleProgramOptions::for_tests()
            .with_precision(PrecisionContract::default_fidelity_margin());
        let opts_rms_tight = ScheduleProgramOptions::for_tests()
            .with_precision(PrecisionContract::relative_rms(1e-3).unwrap());
        let opts_rms_loose = ScheduleProgramOptions::for_tests()
            .with_precision(PrecisionContract::relative_rms(1e-2).unwrap());
        let opts_per_obs = ScheduleProgramOptions::for_tests().with_precision(
            PrecisionContract::try_per_observable(
                PrecisionBound::fidelity_margin_default(),
                vec![(ObservableTarget::MutableParam(0), vec![PrecisionBound::Exact])],
            )
            .unwrap(),
        );

        let hashes = [
            hash_schedule_flags(&opts_exact),
            hash_schedule_flags(&opts_fm),
            hash_schedule_flags(&opts_rms_tight),
            hash_schedule_flags(&opts_rms_loose),
            hash_schedule_flags(&opts_per_obs),
        ];
        for i in 0..hashes.len() {
            for j in (i + 1)..hashes.len() {
                assert_ne!(
                    hashes[i], hashes[j],
                    "distinct PrecisionContract variants ({i} vs {j}) must produce distinct schedule_flags_digest"
                );
            }
        }

        let pol_exact = LoweringPolicy::default().with_precision(PrecisionContract::Exact);
        let pol_fm = LoweringPolicy::default()
            .with_precision(PrecisionContract::default_fidelity_margin());
        let pol_rms =
            LoweringPolicy::default().with_precision(PrecisionContract::relative_rms(5e-3).unwrap());
        assert_ne!(hash_lowering_policy(&pol_exact), hash_lowering_policy(&pol_fm));
        assert_ne!(hash_lowering_policy(&pol_fm), hash_lowering_policy(&pol_rms));
        assert_ne!(hash_lowering_policy(&pol_exact), hash_lowering_policy(&pol_rms));
    }

    #[test]
    fn hash_abi_layout_distinguishes_awaited_tensors() {
        let mut ctx_a = LoweringContext::default();
        let mut ctx_b = LoweringContext::default();
        ctx_b.abi.awaited_tensors.insert(TensorId(7));
        assert_ne!(
            hash_abi_layout(&ctx_a.abi),
            hash_abi_layout(&ctx_b.abi),
            "caller-supplied awaited_tensors must affect hash_abi_layout to prevent cache-key collisions"
        );
        ctx_a.abi.awaited_tensors.insert(TensorId(7));
        assert_eq!(hash_abi_layout(&ctx_a.abi), hash_abi_layout(&ctx_b.abi));
    }

    #[test]
    fn mftd6b_3_cache_key_distinguishes_vulkan_s8_coop_mat_saturating() {
        let bindings = ElementBindings::new()
            .bind("T", dense(DType::F32))
            .bind("U", dense(DType::F32));
        let entry = std_entry("gelu", &bindings);
        let (target, caps) = cuda_sm120_target(1);
        let options = ScheduleProgramOptions::for_tests();
        let lowering_ctx = LoweringContext::default();
        let statics = BTreeMap::new();
        let k_nonsat = FourLayerCacheKey::try_from_inputs_with_statics_and_vk_sat(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
            &statics,
            false,
        )
        .expect("non-sat key");
        let k_sat = FourLayerCacheKey::try_from_inputs_with_statics_and_vk_sat(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
            &statics,
            true,
        )
        .expect("sat key");
        assert_ne!(
            k_nonsat, k_sat,
            "s8_coop_mat_saturating must be part of FourLayerCacheKey"
        );
        assert_ne!(
            k_nonsat.artifact_key(),
            k_sat.artifact_key(),
            "s8_coop_mat_saturating must yield distinct Tier-2 ArtifactKeys"
        );
    }
}
