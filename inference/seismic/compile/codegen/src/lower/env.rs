#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
use std::fmt;

#[allow(unused_imports)]
use seismic_lang::intrinsics::AtomicOp;
#[allow(unused_imports)]
use seismic_lang::reference_math::ReferenceScalar;
#[allow(unused_imports)]
use seismic_lang::registry::{
    representation_info, Layout, PackedRowLayout, RepresentationKind, RowPlaneContent,
};
#[allow(unused_imports)]
use seismic_lang::syntax::ast::UnaryOp;
#[allow(unused_imports)]
use seismic_lang::types::DType;
#[allow(unused_imports)]
use seismic_loop_ir::{
    AxisId, Block, LoopProgram, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, Stmt,
    StmtId, SymExpr, SyncScope, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId,
};
#[allow(unused_imports)]
use seismic_operand::{
    AddrExpr64, AddrParam, BlockPlaneLayout, BoundPhysicalView, BoundViewOrigin, CodeSemantics,
    CoeffSemantics, ExecutableOperandRecipe, MatrixAtomSpec, MatrixElem, NarrowCode, NibbleOrder,
    OperandFormat, OperandView, PackedFloat, PhysicalAddressPlan, ResidentCodeOrder,
    ResidentRowGeometry, ResidentScaleOrder, ScaleLayout,
};
#[allow(unused_imports)]
use seismic_schedule::{
    AxisBinding, CtaSwizzlePolicy, DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot,
    GpuAxisDim, IntraStageSharedAllocation, LaunchWorkspaceLayoutSpec,
    LinearRecurrenceFactorization, MultiRowWarpMapping, OnlineSoftmaxSplitSpec, PartialMergeSpec,
    ProgramScratchWorkspacePlan, ProtocolNode,
    RootExecutionMode, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind,
    ScratchPrivatizationMode, ScratchTier, ScratchValueKey, SharedSlot, TensorScratchAllocation,
    TileAsyncLoadKind, TilePipelineSpec, ValScratchAllocation, ValueReplicationScope,
    ValueResidency, WarpRoleSplit,
};
#[allow(unused_imports)]
use seismic_schedule::scratch::LaunchLocalSmemLayout;

#[allow(unused_imports)]
use crate::{
    AtomicRmw, KernelMeta, MemScope, MmaFragRole, MmaOperand, MmaScaleOperand, PdlPolicy,
    SimtBuilder, SimtCmp,
};

#[allow(unused_imports)]
use super::*;

/// Borrowed per-launch view over the single-owner schedule scratch authorities:
/// [`ProgramScratchWorkspacePlan`], [`LaunchWorkspaceLayoutSpec`],
/// [`DagScratchPlan`], and [`LaunchLocalSmemLayout`].
///
/// Zero owned placement maps, zero duplicate layout representation — all
/// queries read directly from the schedule's authoritative plans.
#[derive(Clone, Copy, Debug, Default)]
pub struct LaunchScratchBinding<'a> {
    pub launch_idx: usize,
    pub workspace_buffer_ordinal: Option<usize>,
    pub workspace_plan: Option<&'a ProgramScratchWorkspacePlan>,
    pub dag_plan: Option<&'a DagScratchPlan>,
    pub workspace_spec: Option<&'a LaunchWorkspaceLayoutSpec>,
    pub local_smem_layout: Option<&'a LaunchLocalSmemLayout>,
}

impl<'a> LaunchScratchBinding<'a> {
    /// Bind a launch directly from a [`ProgramScratchWorkspacePlan`], its
    /// [`DagScratchPlan`]s, and an optional [`LaunchLocalSmemLayout`].
    pub fn from_workspace_plan(
        launch_idx: usize,
        workspace_buffer_ordinal: Option<usize>,
        workspace_plan: &'a ProgramScratchWorkspacePlan,
        dag_plans: &'a [DagScratchPlan],
        local_smem_layout: Option<&'a LaunchLocalSmemLayout>,
    ) -> Self {
        let workspace_spec = workspace_plan.launch_specs.get(launch_idx);
        let dag_plan = workspace_spec.and_then(|spec| dag_plans.get(spec.plan_index));
        Self {
            launch_idx,
            workspace_buffer_ordinal,
            workspace_plan: Some(workspace_plan),
            dag_plan,
            workspace_spec,
            local_smem_layout,
        }
    }

    /// Bind a launch directly from a single [`DagScratchPlan`] and optional
    /// [`LaunchWorkspaceLayoutSpec`] / [`LaunchLocalSmemLayout`].
    pub fn from_dag_plan(
        launch_idx: usize,
        workspace_buffer_ordinal: Option<usize>,
        dag_plan: &'a DagScratchPlan,
        workspace_spec: Option<&'a LaunchWorkspaceLayoutSpec>,
        local_smem_layout: Option<&'a LaunchLocalSmemLayout>,
    ) -> Self {
        Self {
            launch_idx,
            workspace_buffer_ordinal,
            workspace_plan: None,
            dag_plan: Some(dag_plan),
            workspace_spec,
            local_smem_layout,
        }
    }

    /// Return a copy of this binding with `local_smem_layout` filled in if absent.
    pub fn with_fallback_local_smem_layout(
        mut self,
        layout: Option<&'a LaunchLocalSmemLayout>,
    ) -> Self {
        if self.local_smem_layout.is_none() {
            self.local_smem_layout = layout;
        }
        self
    }

    /// Effective local launch index within `dag_plan` (`workspace_spec.local_launch_idx`
    /// when present, else `launch_idx`).
    pub fn effective_launch_idx(&self) -> usize {
        self.workspace_spec
            .map_or(self.launch_idx, |spec| spec.local_launch_idx)
    }

    /// Validate single-owner invariants on this launch binding before lowering:
    /// - Rejects negative constant `global_arena_base`.
    /// - Fails closed if two distinct active keys in `dag_plan` map to the same
    ///   `TensorId` with conflicting scratch placements.
    pub fn validate(&self) -> Result<(), String> {
        let eff_launch = self.effective_launch_idx();
        if let Some(spec) = self.workspace_spec {
            if let SymExpr::Const(c) = spec.global_arena_base {
                if c < 0 {
                    return Err(format!(
                        "LaunchScratchBinding launch {eff_launch} has negative global_arena_base ({c})"
                    ));
                }
            }
        }
        if let Some(plan) = self.dag_plan {
            let boundary = plan.boundary(eff_launch);
            let mut sorted_keys: Vec<ScratchValueKey> = plan.allocations.keys().copied().collect();
            sorted_keys.sort_unstable();
            let mut tensor_to_key: HashMap<TensorId, ScratchValueKey> = HashMap::new();
            for key in sorted_keys {
                let Some(tid) = plan.tensor_for_key(key) else {
                    continue;
                };
                let alloc = &plan.allocations[&key];
                let active_in_launch = alloc.producer_launch == eff_launch
                    || boundary.is_none()
                    || boundary.is_some_and(|b| {
                        b.live_ins.contains(&key)
                            || b.live_outs.contains(&key)
                            || b.internal_vals.contains(&key)
                    });
                if !active_in_launch {
                    continue;
                }
                if let Some(&prev_key) = tensor_to_key.get(&tid) {
                    let prev = &plan.allocations[&prev_key];
                    let prev_sig = (
                        prev.producer_launch == eff_launch,
                        if prev.producer_launch == eff_launch {
                            prev.local_forwarding
                        } else {
                            None
                        },
                        if prev.producer_launch == eff_launch {
                            prev.shared_slot
                        } else {
                            None
                        },
                        self.external_slot_for_alloc(prev),
                        prev.footprint.scope(),
                    );
                    let cur_sig = (
                        alloc.producer_launch == eff_launch,
                        if alloc.producer_launch == eff_launch {
                            alloc.local_forwarding
                        } else {
                            None
                        },
                        if alloc.producer_launch == eff_launch {
                            alloc.shared_slot
                        } else {
                            None
                        },
                        self.external_slot_for_alloc(alloc),
                        alloc.footprint.scope(),
                    );
                    if prev_sig != cur_sig {
                        return Err(format!(
                            "conflicting DagScratchPlan placements for {tid:?} in launch {eff_launch}: {prev_key:?} ({prev_sig:?}) vs {key:?} ({cur_sig:?})"
                        ));
                    }
                } else {
                    tensor_to_key.insert(tid, key);
                }
            }
        }
        Ok(())
    }

    pub fn staging_smem_bytes(&self) -> u32 {
        self.dag_plan
            .map_or(0, |p| p.staging_smem_bytes(self.effective_launch_idx()))
    }

    pub fn scratch_smem_bytes(&self) -> u32 {
        let mut bytes = self
            .dag_plan
            .map_or(0, |p| p.scratch_smem_bytes(self.effective_launch_idx()));
        if let Some(ws) = self.workspace_plan {
            for alloc in &ws.intra_stage_shared_allocations {
                if alloc.launch_idx == self.launch_idx {
                    let end = alloc
                        .shared_slot
                        .byte_offset
                        .saturating_add(alloc.shared_slot.byte_len);
                    let aligned_end = (end + 15) & !15;
                    bytes = bytes.max(aligned_end);
                }
            }
        }
        bytes
    }

    pub fn total_smem_bytes(&self) -> u32 {
        let local_bytes = self.local_smem_layout.map_or(0, |l| l.total_smem_bytes);
        local_bytes.max(
            self.staging_smem_bytes()
                .saturating_add(self.scratch_smem_bytes()),
        )
    }

    pub fn has_shared_scratch(&self) -> bool {
        self.scratch_smem_bytes() > 0
            || self.workspace_plan.is_some_and(|ws| {
                ws.intra_stage_shared_allocations
                    .iter()
                    .any(|a| a.launch_idx == self.launch_idx)
            })
    }

    fn const_arena_base_offset(&self) -> u64 {
        match self.workspace_spec.map(|s| &s.global_arena_base) {
            Some(SymExpr::Const(c)) if *c >= 0 => *c as u64,
            _ => 0,
        }
    }

    /// Symbolic arena base remaining after folding any non-negative constant
    /// base into each resolved `GlobalSlot`.
    pub fn global_arena_base(&self) -> SymExpr {
        match self.workspace_spec.map(|s| &s.global_arena_base) {
            Some(SymExpr::Const(c)) if *c >= 0 => SymExpr::Const(0),
            Some(sym) => sym.clone(),
            None => SymExpr::Const(0),
        }
    }

    pub fn cta_privatization(&self) -> Option<&'a ([SymExpr; 3], SymExpr)> {
        self.workspace_spec
            .and_then(|s| s.cta_privatization.as_ref())
    }

    pub fn placement_for_val(&self, val: ValId) -> Option<&'a ValScratchAllocation> {
        self.dag_plan?.allocations.get(&ScratchValueKey::Ssa(val))
    }

    pub fn tensor_for_alloc(&self, alloc: &ValScratchAllocation) -> Option<TensorId> {
        self.dag_plan?.tensor_for_key(alloc.key)
    }

    pub fn placement_for_tensor(&self, tid: TensorId) -> Option<&'a ValScratchAllocation> {
        let plan = self.dag_plan?;
        let eff_launch = self.effective_launch_idx();
        let boundary = plan.boundary(eff_launch);
        let mut best: Option<(ScratchValueKey, &'a ValScratchAllocation)> = None;
        for (&key, alloc) in &plan.allocations {
            if plan.tensor_for_key(key) != Some(tid) {
                continue;
            }
            let active_in_launch = alloc.producer_launch == eff_launch
                || boundary.is_none()
                || boundary.is_some_and(|b| {
                    b.live_ins.contains(&key)
                        || b.live_outs.contains(&key)
                        || b.internal_vals.contains(&key)
                });
            if !active_in_launch {
                continue;
            }
            if best.is_none_or(|(prev_k, _)| key < prev_k) {
                best = Some((key, alloc));
            }
        }
        best.map(|(_, a)| a)
            .or_else(|| plan.allocations.get(&ScratchValueKey::Tensor(tid)))
    }

    /// Resolve the effective [`GlobalSlot`] for a [`ValScratchAllocation`],
    /// honoring any `ProgramScratchWorkspacePlan::intra_stage_allocations`
    /// `PerAxis` promotion sync and `LaunchWorkspaceLayoutSpec::slot_byte_offsets`.
    pub fn external_slot_for_alloc(&self, alloc: &ValScratchAllocation) -> Option<GlobalSlot> {
        let g = alloc.external_slot.as_ref()?;
        if let Some(tid) = self.tensor_for_alloc(alloc) {
            if let Some(intra) = self.intra_stage_slot_for_tensor(tid) {
                return Some(intra);
            }
        }
        if !g.is_non_empty() {
            return None;
        }
        let repacked = self
            .workspace_spec
            .and_then(|s| s.slot_byte_offsets.get(&alloc.key))
            .map_or_else(|| g.clone(), |off| g.with_byte_offset(off.clone()));
        Some(repacked.with_const_base(self.const_arena_base_offset()))
    }

    fn intra_stage_allocation(&self, tid: TensorId) -> Option<&'a TensorScratchAllocation> {
        self.workspace_plan?
            .intra_stage_allocations
            .iter()
            .rev()
            .find(|a| a.tensor == tid)
    }

    /// May a scoped override replace all global accesses in this launch?
    /// A write-through cache still owes publication to a different launch.
    pub(super) fn is_launch_private(&self, tid: TensorId) -> bool {
        if self.placement_for_tensor(tid).is_some()
            || self.workspace_plan.is_some_and(|ws| ws.dag_global_tensors.contains(&tid))
        {
            return false;
        }
        if let Some(shared) = self.intra_stage_shared_slot_for_tensor(tid) {
            return !shared.write_through_global && self.intra_stage_allocation(tid).is_none();
        }
        self.intra_stage_allocation(tid)
            .is_some_and(|alloc| alloc.exclusive_launch == Some(self.launch_idx))
    }

    pub fn intra_stage_slot_for_tensor(&self, tid: TensorId) -> Option<GlobalSlot> {
        self.intra_stage_allocation(tid)
            .map(|alloc| {
                GlobalSlot::symbolic_slot(
                    alloc.byte_offset.clone(),
                    alloc.slice_bytes.clone(),
                    alloc.slice_bytes.clone(),
                    alloc.privatization.clone(),
                )
            })
    }

    pub fn intra_stage_shared_slot_for_tensor(
        &self,
        tid: TensorId,
    ) -> Option<&'a IntraStageSharedAllocation> {
        let ws = self.workspace_plan?;
        ws.intra_stage_shared_allocations
            .iter()
            .rev()
            .find(|a| a.launch_idx == self.launch_idx && a.tensor == tid)
    }
}

/// Single-owner delegation to [`seismic_schedule::scratch_slice_bytes`].
pub fn scratch_slice_bytes(program: &LoopProgram, decl: &TensorDecl) -> Result<SymExpr, String> {
    seismic_schedule::scratch_slice_bytes(program, decl)
}

/// Explicit accumulator precision / activation range admission policy for
/// quantized sub-group dot-product accumulation.
///
/// Defaults to [`QuantAccumulationAdmission::WideF32`]: codegen never narrows
/// unscaled group dot products to FP16 (`fma_f16x2`) solely because activations
/// are stored in `F16` (e.g. `q=15, x=8192, scale=1/16` overflows FP16 before
/// rescale while the true F32 dot is `7680.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum QuantAccumulationAdmission {
    /// Default: accumulate unscaled group dot products in wide F32 without
    /// quantizing activations to int8 or narrowing sub-group sums to FP16.
    #[default]
    WideF32,
    /// Admit `f16x2` sub-group accumulation only when a proven activation
    /// magnitude bound `max_abs_x` guarantees the worst-case unscaled per-lane
    /// partial sum `(group_elems / 2) * max_abs_q * max_abs_x` and `x_sum`
    /// stay strictly within finite FP16 range (`<= 65504.0`).
    ProvenF16x2 { max_abs_x: f32 },
    /// Admit dynamic per-subblock int8 activation quantization
    /// (`QuantizeSubblockI8` + `dp4a_s32`) under non-`Exact` contracts.
    QuantizedActI8,
}

impl QuantAccumulationAdmission {
    /// Returns `true` iff dynamic per-subblock int8 activation quantization
    /// (`QuantizeSubblockI8` + `dp4a_s32`) is admitted under `precision`.
    /// Never admitted under `PrecisionContract::Exact` or `WideF32`.
    pub fn admits_i8_activation_quant(
        self,
        precision: &seismic_lang::precision::PrecisionContract,
    ) -> bool {
        !precision.is_exact() && matches!(self, Self::QuantizedActI8)
    }

    /// Returns `true` iff `f16x2` sub-group accumulation is mathematically
    /// admitted without intermediate FP16 overflow for `group_elems` elements
    /// decoded with `code_semantics`.
    pub fn admits_f16x2(self, group_elems: u32, code_semantics: CodeSemantics) -> bool {
        let Self::ProvenF16x2 { max_abs_x } = self else {
            return false;
        };
        if !max_abs_x.is_finite() || max_abs_x < 0.0 || group_elems == 0 {
            return false;
        }
        let max_abs_q: f64 = match code_semantics {
            CodeSemantics::Unsigned => 15.0,
            CodeSemantics::Offset(bias) => {
                let b = f64::from(bias);
                (-b).abs().max((15.0 - b).abs())
            }
            _ => return false,
        };
        let terms_per_lane = f64::from(group_elems.div_ceil(2));
        let max_lane_dot = terms_per_lane * max_abs_q * f64::from(max_abs_x);
        let max_lane_xsum = terms_per_lane * f64::from(max_abs_x);
        // FP16 max finite value is 65504.0.
        max_lane_dot <= 65_504.0 && max_lane_xsum <= 65_504.0
    }
}

/// Immutable compilation & numeric policy resolved ONCE before compile cache
/// lookup and hashed directly into `CompileCacheKey`.
///
/// Single owner of precision contract (`precision`) and quantized sub-group
/// accumulation admission (`quant_accum_admission`) — zero `Option` drift
/// inside codegen and zero duplicate `admit` / `exact_mode` flags.
#[derive(Clone, Debug, PartialEq)]
pub struct LoweringPolicy {
    /// Single-owner precision contract from `seismic-lang::precision`.
    /// Arithmetic also observes launch-local requirements from
    /// `ScheduledKernel::requires_exact_math`.
    pub precision: seismic_lang::precision::PrecisionContract,
    /// Resolved accumulator precision / activation range admission policy
    /// for quantized sub-group dot products (defaults to `WideF32`).
    pub quant_accum_admission: QuantAccumulationAdmission,
    /// Wave-gated PDL policy (`producer_waves == 1` only).
    pub pdl_policy: PdlPolicy,
    /// Optional attention head dimension hint for prefill lowering.
    pub prefill_head_dim: Option<u32>,
    /// Opt into SM120 3-WG cooperative warp-specialized TMA prefill lowering
    /// (1 producer WG `setmaxnreg.dec 40` + 2 consumer WGs `setmaxnreg.inc 232`,
    /// 1-CTA `cp.async.bulk.tensor.2d` + `mbarrier` full/empty ring).
    pub use_tma_warp_spec: bool,
    /// Optional persistent CTA grid width (e.g. `Some(170)` for RTX 5090 170 SMs).
    pub persistent_sm_count: Option<u32>,
    /// Whether the target backend parks inside kernels (`supports_in_dispatch_host_poll`),
    /// requiring in-dispatch spin-waits on `&await` exchange slot tables.
    pub supports_in_dispatch_host_poll: bool,
}

impl Default for LoweringPolicy {
    fn default() -> Self {
        Self {
            precision: seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
            quant_accum_admission: QuantAccumulationAdmission::WideF32,
            pdl_policy: PdlPolicy::default(),
            prefill_head_dim: None,
            use_tma_warp_spec: false,
            persistent_sm_count: None,
            supports_in_dispatch_host_poll: false,
        }
    }
}

impl LoweringPolicy {
    /// Attach an explicit [`PrecisionContract`](seismic_lang::precision::PrecisionContract).
    pub fn with_precision(
        mut self,
        precision: seismic_lang::precision::PrecisionContract,
    ) -> Self {
        if precision.is_exact() {
            self.quant_accum_admission = QuantAccumulationAdmission::WideF32;
        }
        self.precision = precision;
        self
    }

    /// Explicit admission for an untiled quantized dot. Tiled activation
    /// quantization is represented by the selected operand recipe.
    pub fn with_quant_accum_admission(
        mut self,
        admission: QuantAccumulationAdmission,
    ) -> Self {
        self.quant_accum_admission = admission;
        self
    }

    /// Explicitly configure the wave-gated Programmatic Dependent Launch policy.
    pub fn with_pdl_policy(mut self, pdl_policy: PdlPolicy) -> Self {
        self.pdl_policy = pdl_policy;
        self
    }

    /// Explicitly configure the attention prefill head-dimension hint, failing
    /// closed on `Some(0)`.
    pub fn with_prefill_head_dim(mut self, prefill_head_dim: Option<u32>) -> Result<Self, String> {
        if prefill_head_dim == Some(0) {
            return Err("LoweringPolicy::prefill_head_dim must be positive when Some".to_string());
        }
        self.prefill_head_dim = prefill_head_dim;
        Ok(self)
    }

    /// Explicitly configure 3-WG cooperative warp-specialized TMA prefill lowering.
    pub fn with_tma_warp_spec(mut self, use_tma_warp_spec: bool) -> Self {
        self.use_tma_warp_spec = use_tma_warp_spec;
        self
    }

    /// Explicitly configure the persistent CTA grid width, failing closed on `Some(0)`.
    pub fn with_persistent_sm_count(
        mut self,
        persistent_sm_count: Option<u32>,
    ) -> Result<Self, String> {
        if persistent_sm_count == Some(0) {
            return Err(
                "LoweringPolicy::persistent_sm_count must be positive when Some".to_string(),
            );
        }
        self.persistent_sm_count = persistent_sm_count;
        Ok(self)
    }

    /// Explicitly configure whether in-dispatch host polling is enabled.
    pub fn with_in_dispatch_host_poll(mut self, supports_in_dispatch_host_poll: bool) -> Self {
        self.supports_in_dispatch_host_poll = supports_in_dispatch_host_poll;
        self
    }

    /// Single-owner predicate for whether `device` legally supports the 3-WG
    /// (384-thread) cooperative TMA warp-specialized pipeline (`cp.async.bulk.tensor.2d`
    /// + `setmaxnreg`, CUDA `sm_90+`, PTX 8.0+).
    pub fn device_supports_tma_warp_spec(device: &seismic_operand::DeviceSpec) -> bool {
        matches!(
            device.dialect_floor(),
            seismic_operand::DialectVersionFloor::CudaPtx {
                sm_arch,
                ptx_major,
                ..
            } if sm_arch >= 90 && ptx_major >= 8
        ) && device.limits().max_threads_per_cta >= 384
            && device.limits().max_smem_bytes_per_cta > 0
    }

    /// Fail-closed validation of every [`LoweringPolicy`] degree of freedom
    /// against `device` (zero silent overrides or illegal flag combinations).
    pub fn validate_for_device(&self, device: &seismic_operand::DeviceSpec) -> Result<(), String> {
        let precision_exact = self.precision.is_exact();
        match self.quant_accum_admission {
            QuantAccumulationAdmission::WideF32 => {}
            QuantAccumulationAdmission::QuantizedActI8 => {
                if precision_exact
                    || self.precision.has_any_exact_observable()
                    || !self.precision.allows_i8_activation_quant()
                {
                    return Err(format!(
                        "QuantAccumulationAdmission::QuantizedActI8 is illegal under precision {:?}",
                        self.precision
                    ));
                }
            }
            QuantAccumulationAdmission::ProvenF16x2 { max_abs_x } => {
                if precision_exact
                    || self.precision.has_any_exact_observable()
                    || !max_abs_x.is_finite()
                    || max_abs_x < 0.0
                {
                    return Err(format!(
                        "QuantAccumulationAdmission::ProvenF16x2 {{ max_abs_x: {max_abs_x} }} is illegal under precision {:?}",
                        self.precision
                    ));
                }
            }
        }
        if self.pdl_policy.should_emit() && !device.has_pdl() {
            return Err(format!(
                "PdlPolicy {:?} requires CUDA sm_90+ PDL support, unsupported on {:?}",
                self.pdl_policy,
                device.dialect_floor()
            ));
        }
        if self.use_tma_warp_spec && !Self::device_supports_tma_warp_spec(device) {
            return Err(format!(
                "LoweringPolicy::use_tma_warp_spec requires CUDA sm_90+ (PTX >= 8.0), max_threads_per_cta >= 384, and non-zero SMEM; unsupported on {:?}",
                device.dialect_floor()
            ));
        }
        if let Some(sms) = self.persistent_sm_count {
            if sms == 0 {
                return Err(
                    "LoweringPolicy::persistent_sm_count must be positive when Some".to_string(),
                );
            }
            if matches!(
                device.dialect_floor(),
                seismic_operand::DialectVersionFloor::CpuIsa { .. }
            ) {
                return Err(
                    "LoweringPolicy::persistent_sm_count is illegal on CpuIsa targets".to_string(),
                );
            }
        }
        if self.prefill_head_dim == Some(0) {
            return Err("LoweringPolicy::prefill_head_dim must be positive when Some".to_string());
        }
        if self.supports_in_dispatch_host_poll && !device.limits().supports_in_dispatch_host_poll {
            return Err(
                "LoweringPolicy::supports_in_dispatch_host_poll requested on device without host-poll support"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Fail-closed validation of this [`LoweringPolicy`] against `device`,
    /// `required_precision`, and a concrete [`ScheduledKernel`].
    pub fn validate_for_kernel_and_device(
        &self,
        required_precision: &seismic_lang::precision::PrecisionContract,
        kernel: &ScheduledKernel,
        device: &seismic_operand::DeviceSpec,
    ) -> Result<(), String> {
        self.validate_for_device(device)?;
        let must_be_exact = required_precision.is_exact() || kernel.requires_exact_math();
        if must_be_exact {
            if !self.precision.is_exact() {
                return Err(format!(
                    "forbidden exact-mode lowering policy: exact precision required by contract/kernel, got precision={:?}",
                    self.precision
                ));
            }
            if self.quant_accum_admission != QuantAccumulationAdmission::WideF32 {
                return Err(format!(
                    "forbidden exact-mode lowering policy: {:?} is illegal under Exact precision",
                    self.quant_accum_admission
                ));
            }
        }
        if matches!(
            self.quant_accum_admission,
            QuantAccumulationAdmission::QuantizedActI8
        ) && !required_precision.allows_i8_activation_quant()
        {
            return Err(format!(
                "forbidden lowering policy: QuantizedActI8 is illegal under required precision {:?}",
                required_precision
            ));
        }
        if matches!(
            self.quant_accum_admission,
            QuantAccumulationAdmission::ProvenF16x2 { .. }
        ) && required_precision.has_any_exact_observable()
        {
            return Err(format!(
                "forbidden lowering policy: {:?} is illegal under required precision {:?}",
                self.quant_accum_admission, required_precision
            ));
        }
        if self.pdl_policy.should_emit() && kernel.has_checks() {
            return Err(
                "LoweringPolicy::pdl_policy cannot emit PDL on a kernel with runtime semantic checks"
                    .to_string(),
            );
        }
        if self.use_tma_warp_spec && kernel.tile_pipeline().is_none() {
            return Err(
                "LoweringPolicy::use_tma_warp_spec requires a kernel TilePipelineSpec".to_string(),
            );
        }
        Ok(())
    }

    /// Single-owner direct constructor for a validated [`LoweringPolicy`] from
    /// a precision contract and target [`DeviceSpec`].
    pub fn for_device(
        precision: seismic_lang::precision::PrecisionContract,
        device: &seismic_operand::DeviceSpec,
        prefill_head_dim: Option<u32>,
    ) -> Result<Self, String> {
        let mut policy = Self::default().with_precision(precision);
        policy.prefill_head_dim = prefill_head_dim;
        policy.supports_in_dispatch_host_poll = device.limits().supports_in_dispatch_host_poll;
        policy.validate_for_device(device)?;
        Ok(policy)
    }

    /// Construct or fail-closed validate the region [`LoweringPolicy`] directly
    /// against `required_precision` and `device`.
    pub fn select_for_region(
        required_precision: &seismic_lang::precision::PrecisionContract,
        device: &seismic_operand::DeviceSpec,
        known_head_dim_w: Option<u32>,
        forced_policy: Option<&Self>,
    ) -> Result<Self, String> {
        if let Some(forced) = forced_policy {
            forced.validate_for_device(device)?;
            if forced.precision != *required_precision {
                return Err(format!(
                    "forced LoweringPolicy precision {:?} does not match required precision {:?}",
                    forced.precision, required_precision
                ));
            }
            if required_precision.is_exact()
                && (!forced.precision.is_exact()
                    || forced.quant_accum_admission != QuantAccumulationAdmission::WideF32)
            {
                return Err(format!(
                    "forbidden exact-mode lowering policy {forced:?} under required precision {required_precision:?}"
                ));
            }
            if forced.supports_in_dispatch_host_poll != device.limits().supports_in_dispatch_host_poll {
                return Err(format!(
                    "forced LoweringPolicy supports_in_dispatch_host_poll={} does not match device ({})",
                    forced.supports_in_dispatch_host_poll,
                    device.limits().supports_in_dispatch_host_poll
                ));
            }
            return Ok(forced.clone());
        }
        Self::for_device(required_precision.clone(), device, known_head_dim_w)
    }

    /// Construct or fail-closed validate the [`LoweringPolicy`] for a concrete
    /// [`ScheduledKernel`] directly from its scheduled execution contract.
    pub fn select_for_scheduled_kernel(
        required_precision: &seismic_lang::precision::PrecisionContract,
        kernel: &ScheduledKernel,
        device: &seismic_operand::DeviceSpec,
        known_head_dim_w: Option<u32>,
        proven_max_abs_x: Option<f32>,
        forced_policy: Option<&Self>,
    ) -> Result<Self, String> {
        if let Some(max_abs_x) = proven_max_abs_x {
            if !max_abs_x.is_finite() || max_abs_x < 0.0 {
                return Err(format!(
                    "proven_max_abs_x must be finite and non-negative, got {max_abs_x}"
                ));
            }
        }
        let effective_precision = if kernel.requires_exact_math() {
            seismic_lang::precision::PrecisionContract::Exact
        } else {
            required_precision.clone()
        };
        if let Some(forced) = forced_policy {
            forced.validate_for_kernel_and_device(required_precision, kernel, device)?;
            if forced.precision != effective_precision {
                return Err(format!(
                    "forced LoweringPolicy precision {:?} does not match effective precision {:?}",
                    forced.precision, effective_precision
                ));
            }
            if forced.supports_in_dispatch_host_poll != device.limits().supports_in_dispatch_host_poll {
                return Err(format!(
                    "forced LoweringPolicy supports_in_dispatch_host_poll={} does not match device ({})",
                    forced.supports_in_dispatch_host_poll,
                    device.limits().supports_in_dispatch_host_poll
                ));
            }
            return Ok(forced.clone());
        }

        let prefill_head_dim = kernel
            .known_head_dim_w()
            .map(|(_, w)| *w)
            .or(known_head_dim_w);
        let mut policy = Self::for_device(effective_precision.clone(), device, prefill_head_dim)?;

        let wants_quant_i8 = kernel.graph().nodes.iter().any(|node| {
            node.contract_operands().is_ok_and(|ops| {
                ops.iter()
                    .any(|(_, r)| r.view() == seismic_operand::OperandView::QuantizeActivationI8)
            })
        });
        if wants_quant_i8
            && (effective_precision.is_exact() || effective_precision.allows_i8_activation_quant())
        {
            policy.quant_accum_admission = QuantAccumulationAdmission::QuantizedActI8;
        }
        let wants_pdl = !kernel.has_checks()
            && kernel
                .sync_protocol()
                .pdl
                .as_ref()
                .is_some_and(|pdl| pdl.waits_for_predecessor() || pdl.signals_dependents());
        policy.pdl_policy = if wants_pdl {
            PdlPolicy::for_waves(1)
        } else {
            PdlPolicy::disabled()
        };
        policy.use_tma_warp_spec = kernel.tile_pipeline().is_some_and(|tp| {
            tp.uses_tma() || matches!(tp.warp_split, WarpRoleSplit::ProducerConsumer { .. })
        });
        policy.persistent_sm_count =
            kernel.tile_pipeline().and_then(|tp| match tp.cta_swizzle {
                CtaSwizzlePolicy::SerpentineM {
                    persistent_sm_count,
                    ..
                } => persistent_sm_count,
                _ => None,
            });
        policy.validate_for_kernel_and_device(required_precision, kernel, device)?;
        Ok(policy)
    }

    /// Resolve the final immutable [`LoweringPolicy`] for
    /// `(precision, backend, supports_in_dispatch_host_poll)` BEFORE compile
    /// cache lookup so cache key hashing and codegen consume the exact same
    /// resolved policy with zero post-keying mutation.
    pub fn resolve_for_precision(
        mut self,
        precision: seismic_lang::precision::PrecisionContract,
        _backend: seismic_operand::BackendTarget,
        supports_in_dispatch_host_poll: bool,
    ) -> Self {
        self.precision = precision;
        self.supports_in_dispatch_host_poll = supports_in_dispatch_host_poll;
        // A relaxed default does not select an activation transform.
        if self.precision.is_exact()
            || (self.quant_accum_admission == QuantAccumulationAdmission::QuantizedActI8
                && !self.precision.allows_i8_activation_quant())
        {
            self.quant_accum_admission = QuantAccumulationAdmission::WideF32;
        }
        self
    }
}

/// Immutable ABI binding, parameter, stride, alignment, and per-storage
/// coherence layout supplied by the caller/runtime when lowering a
/// [`ScheduledKernel`] or [`ScheduledGraph`].
#[derive(Clone, Debug, Default)]
pub struct AbiLayout {
    pub tensor_ordinals: HashMap<TensorId, usize>,
    pub tensor_elem_bytes: HashMap<TensorId, u32>,
    pub tensor_dtypes: HashMap<TensorId, DType>,
    /// Operand formats for tensors (both dense and non-dense quantized/packed).
    pub tensor_formats: HashMap<TensorId, OperandFormat>,
    /// Fail-closed errors recorded for non-dense tensor representations that
    /// could not be resolved to an [`OperandFormat`], preventing silent
    /// fallthrough to dense scalar addressing.
    pub tensor_unsupported_reprs: HashMap<TensorId, String>,
    pub tensor_extents: HashMap<TensorId, Vec<SymExpr>>,
    pub tensor_strides: HashMap<TensorId, Vec<SymExpr>>,
    pub tensor_byte_offsets: HashMap<TensorId, SymExpr>,
    /// Tensors whose runtime binding origin (the base pointer returned by
    /// `load_buf_base(ordinal)`) is explicitly proven 16-byte aligned by the
    /// binding ABI.
    pub tensor_origin_aligned_16b: HashSet<TensorId>,
    /// Per-tensor memory coherence class derived from `TensorDecl.view.access`
    /// (`DeviceLocal`, `HostVisible`, or `Awaited`).
    pub tensor_coherence: HashMap<TensorId, crate::StorageCoherence>,
    /// Tensors bound as runtime record-address tables (`device const ulong*`),
    /// where leading-axis index `0` selects the 64-bit record base address.
    pub record_port_tensors: HashSet<TensorId>,
    /// Tensors backed by runtime slab address tables (`StorageAccess::Slab` /
    /// `PhysicalView::slab`).
    pub slab_tensors: HashSet<TensorId>,
    /// Tensors declared as host-awaited exchange tables (`StorageAccess::Awaited`).
    pub awaited_tensors: HashSet<TensorId>,
    /// Mapping from each slab-backed `TensorId` to the ABI scalar word index
    /// holding its `rows_per_slab` (`u32`) divisor.
    pub slab_rows_words: HashMap<TensorId, usize>,
    /// Schema parameter names declared as record ports (`RecordPort::Parameter`).
    pub record_param_names: HashSet<String>,
    /// Schema result ordinals declared as record ports (`RecordPort::Result`).
    pub record_result_ordinals: HashSet<u32>,
    /// Private u32 fault word, present only for unresolved semantic checks.
    pub check_status_ordinal: Option<usize>,
    /// Bound ABI buffer ordinal of `scratch_workspace`, when allocated.
    pub workspace_buffer_ordinal: Option<usize>,
    /// Single-owner program-wide global scratch workspace plan.
    pub workspace_plan: Option<ProgramScratchWorkspacePlan>,
    /// DAG scratch plans referenced by `workspace_plan.launch_specs`.
    pub dag_scratch_plans: Vec<DagScratchPlan>,
    /// Launch index within `workspace_plan` / `dag_scratch_plans`.
    pub launch_idx: usize,
    /// Optional explicit per-launch CTA-local SMEM layout (when not carried on
    /// `ScheduledKernel::local_layout()`).
    pub local_smem_layout: Option<LaunchLocalSmemLayout>,
    pub param_words: HashMap<ValId, usize>,
    pub extent_params: HashMap<(TensorId, usize), usize>,
    /// Runtime ABI argument-word indices for tensor axis strides (`STRIDE_{axis}`
    /// in elements).
    pub stride_params: HashMap<(TensorId, usize), usize>,
    /// Optional explicit block X dimension when lowering a standalone `ScheduledGraph`.
    pub block_dim_x: Option<u32>,
    pub k_extent: Option<u32>,
    pub m_extent: Option<u32>,
    pub n_extent: Option<u32>,
}

impl AbiLayout {
    /// The launch checks the origin of a bound buffer. A derived view can use
    /// that proof only through the same buffer slot, before its own byte offset.
    pub fn aligned_binding_origin(&self, tensor: TensorId) -> Option<TensorId> {
        if self.tensor_origin_aligned_16b.contains(&tensor) {
            return Some(tensor);
        }
        let ordinal = self.tensor_ordinals.get(&tensor)?;
        self.tensor_origin_aligned_16b
            .iter()
            .copied()
            .filter(|id| self.tensor_ordinals.get(id) == Some(ordinal))
            .min_by_key(|id| id.0)
    }

    /// Derive a borrowed [`LaunchScratchBinding`] directly from this ABI's
    /// single-owner schedule scratch authorities (`ProgramScratchWorkspacePlan`,
    /// `DagScratchPlan`, `LaunchLocalSmemLayout`).
    pub fn launch_scratch_binding(&self) -> Option<LaunchScratchBinding<'_>> {
        if self.workspace_buffer_ordinal.is_none()
            && self.workspace_plan.is_none()
            && self.dag_scratch_plans.is_empty()
            && self.local_smem_layout.is_none()
        {
            return None;
        }
        let workspace_spec = self
            .workspace_plan
            .as_ref()
            .and_then(|ws| ws.launch_specs.get(self.launch_idx));
        let dag_plan = workspace_spec
            .and_then(|spec| self.dag_scratch_plans.get(spec.plan_index))
            .or_else(|| self.dag_scratch_plans.first());
        Some(LaunchScratchBinding {
            launch_idx: self.launch_idx,
            workspace_buffer_ordinal: self.workspace_buffer_ordinal,
            workspace_plan: self.workspace_plan.as_ref(),
            dag_plan,
            workspace_spec,
            local_smem_layout: self.local_smem_layout.as_ref(),
        })
    }

    /// Derive the exact [`crate::DirectLaunchAbi`] (`buffer_count`, `word_count`)
    /// required by this ABI layout from its bound tensor ordinals, optional
    /// scratch workspace buffer ordinal, and scalar parameter word indices.
    pub fn direct_launch_abi(&self) -> crate::DirectLaunchAbi {
        let buffer_count = self
            .tensor_ordinals
            .values()
            .copied()
            .chain(self.workspace_buffer_ordinal)
            .chain(self.check_status_ordinal)
            .map(|ord| ord + 1)
            .max()
            .unwrap_or(0);
        let word_count = self
            .param_words
            .values()
            .copied()
            .chain(self.extent_params.values().copied())
            .chain(self.stride_params.values().copied())
            .chain(self.slab_rows_words.values().copied())
            .map(|word| word + 1)
            .max()
            .unwrap_or(0);
        crate::DirectLaunchAbi {
            buffer_count,
            word_count,
        }
    }
}

/// Immutable IR indices derived strictly from a [`LoopProgram`] inside codegen.
/// Never passed in by the runtime or hashed in `CompileCacheKey`.
///
/// All internal maps are private and read-only after construction via
/// [`ProgramIndex::build`] (or [`ProgramIndexBuilder::build`] for synthetic
/// unit-test fixtures), guaranteeing by construction that stale entries from a
/// previously indexed program can never leak into a subsequent program.
#[derive(Clone, Debug, Default)]
pub struct ProgramIndex {
    /// Physical backing `StorageId` for each declared `TensorId`, populated
    /// from `LoopProgram::tensors` so aliasing-sensitive passes track physical
    /// storage hazards rather than nominal `TensorId` identity.
    tensor_storages: HashMap<TensorId, seismic_loop_ir::StorageId>,
    /// Declared [`seismic_loop_ir::StorageAccess`] for each `TensorId`,
    /// populated from `LoopProgram::tensors` so slot-layout / watchdog proofs
    /// verify write permission from the single authoritative IR declaration.
    tensor_access: HashMap<TensorId, seismic_loop_ir::StorageAccess>,
    /// Declared [`TensorRole`] for each `TensorId`, distinguishing immutable
    /// `&await` (`TensorRole::Input`) from mutable `&await mut`
    /// (`TensorRole::InOut`) so immutable awaited slots never enable watchdog writes.
    tensor_roles: HashMap<TensorId, TensorRole>,
    val_dtypes: HashMap<ValId, DType>,
    /// Pure scalar defining statements (`Stmt::Let`, `Stmt::DivRem`, store-free
    /// `Stmt::If` with scalar joins) indexed by `ValId`.
    val_defs: HashMap<ValId, Stmt>,
    /// Unconditional `Stmt::Load` statements targeting `TensorRole::Scratch`
    /// buffers, indexed by `ValId`. Rematerialized on demand ONLY when the
    /// target scratch tensor is proven read-only within the current launch
    /// (bound in `ctx.abi.tensor_ordinals` and never written by any node in
    /// the launch).
    scratch_load_defs: HashMap<ValId, Stmt>,
    /// Enclosing top-level `Stmt::If` path guards `(cond, expected_bool)` for each
    /// `StmtId` and `WorkDomainId`.
    stmt_if_guards: HashMap<StmtId, Vec<(PureExpr, bool)>>,
    domain_if_guards: HashMap<WorkDomainId, Vec<(PureExpr, bool)>>,
    axis_bounds: HashMap<AxisId, (SymExpr, SymExpr)>,
    stmt_parallel_axes: HashMap<StmtId, Vec<AxisId>>,
    source_stmts: HashMap<StmtId, Stmt>,
    pub(super) checks: seismic_loop_ir::CheckLayout,
}

impl ProgramIndex {
    /// Build a fresh, read-only [`ProgramIndex`] strictly from `program`.
    pub fn build(program: &LoopProgram) -> Self {
        let mut idx = Self::default();
        for param in &program.params {
            if let RegionParam::Scalar(vid, dtype) = *param {
                idx.val_dtypes.insert(vid, dtype);
            }
        }
        let input_tensors: HashSet<TensorId> = program
            .tensors
            .iter()
            .filter(|decl| decl.role == TensorRole::Input)
            .map(|decl| decl.id)
            .collect();
        let scratch_tensors: HashSet<TensorId> = program
            .tensors
            .iter()
            .filter(|decl| decl.role == TensorRole::Scratch)
            .map(|decl| decl.id)
            .collect();
        index_block_stmts(
            &program.body,
            &input_tensors,
            &scratch_tensors,
            &mut idx.source_stmts,
            &mut idx.val_dtypes,
            &mut idx.val_defs,
            &mut idx.scratch_load_defs,
            &mut idx.stmt_if_guards,
            &mut idx.domain_if_guards,
            &mut idx.axis_bounds,
            &mut idx.stmt_parallel_axes,
            &[],
            &[],
            false,
            false,
        );
        idx.checks = seismic_loop_ir::CheckLayout::from_program(program);
        for decl in &program.tensors {
            idx.tensor_storages.insert(decl.id, decl.view.storage);
            idx.tensor_access.insert(decl.id, decl.view.access);
            idx.tensor_roles.insert(decl.id, decl.role);
        }
        idx
    }

    pub fn checks(&self) -> &seismic_loop_ir::CheckLayout { &self.checks }

    /// Start a builder for synthetic test fixtures that construct a
    /// [`ProgramIndex`] without a full [`LoopProgram`].
    pub fn builder() -> ProgramIndexBuilder {
        ProgramIndexBuilder {
            inner: Self::default(),
        }
    }

    /// Convert an existing [`ProgramIndex`] back into a [`ProgramIndexBuilder`]
    /// for synthetic test fixtures.
    pub fn into_builder(self) -> ProgramIndexBuilder {
        ProgramIndexBuilder { inner: self }
    }

    pub fn tensor_storages(&self) -> &HashMap<TensorId, seismic_loop_ir::StorageId> {
        &self.tensor_storages
    }

    pub fn tensor_access(&self, tid: TensorId) -> Option<seismic_loop_ir::StorageAccess> {
        self.tensor_access.get(&tid).copied()
    }

    pub fn tensor_role(&self, tid: TensorId) -> Option<TensorRole> {
        self.tensor_roles.get(&tid).copied()
    }

    pub fn val_dtypes(&self) -> &HashMap<ValId, DType> {
        &self.val_dtypes
    }

    pub fn val_defs(&self) -> &HashMap<ValId, Stmt> {
        &self.val_defs
    }

    pub fn scratch_load_defs(&self) -> &HashMap<ValId, Stmt> {
        &self.scratch_load_defs
    }

    pub fn stmt_if_guards(&self) -> &HashMap<StmtId, Vec<(PureExpr, bool)>> {
        &self.stmt_if_guards
    }

    pub fn domain_if_guards(&self) -> &HashMap<WorkDomainId, Vec<(PureExpr, bool)>> {
        &self.domain_if_guards
    }

    pub fn axis_bounds(&self) -> &HashMap<AxisId, (SymExpr, SymExpr)> {
        &self.axis_bounds
    }

    pub fn stmt_parallel_axes(&self) -> &HashMap<StmtId, Vec<AxisId>> {
        &self.stmt_parallel_axes
    }

    pub fn source_stmts(&self) -> &HashMap<StmtId, Stmt> {
        &self.source_stmts
    }
}

/// Builder for constructing a read-only [`ProgramIndex`] in synthetic test
/// fixtures without a full [`LoopProgram`].
#[derive(Clone, Debug, Default)]
pub struct ProgramIndexBuilder {
    inner: ProgramIndex,
}

impl ProgramIndexBuilder {
    pub fn tensor_storage(mut self, tid: TensorId, sid: seismic_loop_ir::StorageId) -> Self {
        self.inner.tensor_storages.insert(tid, sid);
        self
    }

    pub fn tensor_access(mut self, tid: TensorId, access: seismic_loop_ir::StorageAccess) -> Self {
        self.inner.tensor_access.insert(tid, access);
        self
    }

    pub fn tensor_role(mut self, tid: TensorId, role: TensorRole) -> Self {
        self.inner.tensor_roles.insert(tid, role);
        self
    }

    pub fn tensor_storages(
        mut self,
        storages: HashMap<TensorId, seismic_loop_ir::StorageId>,
    ) -> Self {
        self.inner.tensor_storages = storages;
        self
    }

    pub fn val_dtype(mut self, vid: ValId, dtype: DType) -> Self {
        self.inner.val_dtypes.insert(vid, dtype);
        self
    }

    pub fn val_def(mut self, vid: ValId, stmt: Stmt) -> Self {
        self.inner.val_defs.insert(vid, stmt);
        self
    }

    pub fn axis_bound(mut self, aid: AxisId, bounds: (SymExpr, SymExpr)) -> Self {
        self.inner.axis_bounds.insert(aid, bounds);
        self
    }

    pub fn source_stmt(mut self, sid: StmtId, stmt: Stmt) -> Self {
        self.inner.source_stmts.insert(sid, stmt);
        self
    }

    pub fn source_stmts(mut self, stmts: HashMap<StmtId, Stmt>) -> Self {
        self.inner.source_stmts = stmts;
        self
    }

    pub fn build(self) -> ProgramIndex {
        self.inner
    }
}

/// Immutable lowering context composed of three distinct, single-owner
/// authorities:
/// - [`LoweringPolicy`]: resolved numeric & codegen policy (hashed in cache key).
/// - [`AbiLayout`]: buffer ordinals, strides, alignment & coherence (hashed in cache key).
/// - [`ProgramIndex`]: IR indices derived strictly from [`LoopProgram`] (never hashed).
#[derive(Clone, Debug, Default)]
pub struct LoweringContext {
    pub policy: LoweringPolicy,
    pub abi: AbiLayout,
    pub index: ProgramIndex,
}

impl LoweringContext {
    /// Derive the exact [`crate::DirectLaunchAbi`] for this lowering context's ABI layout.
    pub fn direct_launch_abi(&self) -> crate::DirectLaunchAbi {
        self.abi.direct_launch_abi()
    }

    /// Effective quantized sub-group accumulation admission policy.
    pub fn effective_quant_accum_admission(&self) -> QuantAccumulationAdmission {
        self.policy.quant_accum_admission
    }

    /// Populate `index` and default `abi` metadata from a lifted [`LoopProgram`]
    /// so scheduled nodes referencing `StmtId`s lower their exact source
    /// statements.
    ///
    /// Always replaces `self.index` with a freshly built [`ProgramIndex::build`]
    /// so zero stale entries can survive across program re-indexing.
    pub fn with_program(mut self, program: &LoopProgram) -> Self {
        let intersected = self.policy.precision.intersect(&program.precision);
        self.policy = self.policy.with_precision(intersected);
        self.index = ProgramIndex::build(program);
        self.abi.awaited_tensors.clear();
        let mut storage_coherence: HashMap<seismic_loop_ir::StorageId, crate::StorageCoherence> =
            HashMap::new();
        for decl in &program.tensors {
            let coherence = crate::StorageCoherence::from_storage_access(decl.view.access);
            storage_coherence
                .entry(decl.view.storage)
                .and_modify(|c| *c = c.merge(coherence))
                .or_insert(coherence);
        }
        for decl in &program.tensors {
            self.abi
                .tensor_extents
                .entry(decl.id)
                .or_insert_with(|| decl.view.extents.clone());
            self.abi
                .tensor_strides
                .entry(decl.id)
                .or_insert_with(|| decl.view.strides.clone());
            self.abi
                .tensor_byte_offsets
                .entry(decl.id)
                .or_insert_with(|| decl.view.byte_offset.clone());
            self.abi
                .tensor_dtypes
                .entry(decl.id)
                .or_insert(decl.view.decoded_dtype);
            let coherence = storage_coherence
                .get(&decl.view.storage)
                .copied()
                .unwrap_or_else(|| crate::StorageCoherence::from_storage_access(decl.view.access));
            self.abi
                .tensor_coherence
                .entry(decl.id)
                .and_modify(|c| *c = c.merge(coherence))
                .or_insert(coherence);
            let repr_info = representation_info(decl.view.repr);
            match &repr_info.kind {
                RepresentationKind::Dense(_) => {
                    if let Ok(fmt) = OperandFormat::from_registry_name(repr_info.name) {
                        self.abi.tensor_formats.entry(decl.id).or_insert(fmt);
                    }
                }
                RepresentationKind::PackedRows(_)
                | RepresentationKind::External(_)
                | RepresentationKind::Packed(_) => {
                    match OperandFormat::from_registry_name(repr_info.name) {
                        Ok(fmt) => {
                            self.abi.tensor_formats.entry(decl.id).or_insert(fmt);
                        }
                        Err(err) => {
                            self.abi
                                .tensor_unsupported_reprs
                                .entry(decl.id)
                                .or_insert_with(|| {
                                    format!(
                                        "unsupported non-dense representation '{}' for {:?}: {err}",
                                        repr_info.name, decl.id
                                    )
                                });
                        }
                    }
                }
            }
            let eb = match decl.view.decoded_dtype {
                DType::F32 | DType::U32 | DType::I32 => 4,
                DType::F16 | DType::BF16 => 2,
                DType::U64 => 8,
                DType::Bool => 1,
            };
            self.abi.tensor_elem_bytes.entry(decl.id).or_insert(eb);
            if decl.view.slab.is_some() {
                self.abi.slab_tensors.insert(decl.id);
            }
            if matches!(decl.view.access, seismic_loop_ir::StorageAccess::Awaited) {
                self.abi.awaited_tensors.insert(decl.id);
            }
        }
        self
    }

    /// Attach the single-owner [`ProgramScratchWorkspacePlan`] and associated
    /// [`DagScratchPlan`]s for `launch_idx`.
    pub fn with_workspace_plan(
        mut self,
        launch_idx: usize,
        workspace_buffer_ordinal: Option<usize>,
        workspace_plan: ProgramScratchWorkspacePlan,
        dag_scratch_plans: Vec<DagScratchPlan>,
    ) -> Self {
        self.abi.launch_idx = launch_idx;
        self.abi.workspace_buffer_ordinal = workspace_buffer_ordinal;
        self.abi.workspace_plan = Some(workspace_plan);
        self.abi.dag_scratch_plans = dag_scratch_plans;
        self
    }

    /// Attach a single [`DagScratchPlan`] directly for `launch_idx`.
    pub fn with_dag_scratch_plan(
        mut self,
        launch_idx: usize,
        workspace_buffer_ordinal: Option<usize>,
        dag_plan: DagScratchPlan,
    ) -> Self {
        self.abi.launch_idx = launch_idx;
        self.abi.workspace_buffer_ordinal = workspace_buffer_ordinal;
        self.abi.dag_scratch_plans = vec![dag_plan];
        self
    }

    /// Attach a pre-solved [`LaunchLocalSmemLayout`].
    pub fn with_local_smem_layout(mut self, layout: LaunchLocalSmemLayout) -> Self {
        self.abi.local_smem_layout = Some(layout);
        self
    }

    /// Resolve the ABI buffer ordinal for `tensor`, failing closed if absent
    /// from `abi.tensor_ordinals` (never defaulting to `tensor.0`).
    pub fn tensor_ordinal(&self, tensor: TensorId) -> Result<usize, String> {
        self.abi.tensor_ordinals.get(&tensor).copied().ok_or_else(|| {
            format!("missing ABI buffer ordinal for {tensor:?} in LoweringContext::abi.tensor_ordinals")
        })
    }

    /// Resolve the decoded element byte size for `tensor`, failing closed if
    /// absent from both `abi.tensor_elem_bytes` and `abi.tensor_dtypes` (never defaulting to `4`).
    pub fn elem_bytes(&self, tensor: TensorId) -> Result<u32, String> {
        if let Some(&eb) = self.abi.tensor_elem_bytes.get(&tensor) {
            return Ok(eb);
        }
        if let Some(&dt) = self.abi.tensor_dtypes.get(&tensor) {
            return Ok(match dt {
                DType::F32 | DType::U32 | DType::I32 => 4,
                DType::F16 | DType::BF16 => 2,
                DType::U64 => 8,
                DType::Bool => 1,
            });
        }
        Err(format!(
            "missing element byte size for {tensor:?} in LoweringContext::abi.tensor_elem_bytes / tensor_dtypes"
        ))
    }
}

// Enforce by construction (EP3) that `LoweringContext` is `Sync + Send` so
// multi-launch parallel codegen shares `&LoweringContext` with zero cloning.
const _: fn() = || {
    fn assert_sync_send<T: Sync + Send>() {}
    assert_sync_send::<LoweringContext>();
};

/// Single-owner subgroup/warp geometry derived from [`SimtBuilder::subgroup_size`].
///
/// Replaces hardcoded 32-lane warp arithmetic (`tid & 31`, `tid >> 5`,
/// `block_dim_x / 32`, `tid < 32`) across lowering so Wave32, Wave64, and
/// CPU SIMD subgroup widths are handled uniformly by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SubgroupGeom {
    size: u32,
    mask: u32,
    shift: u32,
}

impl SubgroupGeom {
    pub(super) fn from_builder<B: SimtBuilder>(b: &B) -> Self {
        Self::new(b.subgroup_size())
    }

    pub(super) fn new(size: u32) -> Self {
        assert!(
            size > 0 && size.is_power_of_two(),
            "SubgroupGeom requires power-of-two subgroup_size, got {size}"
        );
        Self {
            size,
            mask: size - 1,
            shift: size.trailing_zeros(),
        }
    }

    pub(super) const fn size(self) -> u32 {
        self.size
    }

    pub(super) fn lane_id<B: SimtBuilder>(self, b: &B, tid: B::U32) -> B::U32 {
        b.and_u32(tid, b.const_u32(self.mask))
    }

    pub(super) fn subgroup_id<B: SimtBuilder>(self, b: &B, tid: B::U32) -> B::U32 {
        b.shr_u32(tid, b.const_u32(self.shift))
    }

    pub(super) fn subgroups_per_cta(self, block_x: u32) -> Result<u32, String> {
        if block_x == 0 {
            return Err("CTA requires non-zero block_dim_x".to_string());
        }
        if block_x > self.size && block_x % self.size != 0 {
            return Err(format!(
                "CTA block_dim_x ({block_x}) must be a multiple of subgroup_size ({})",
                self.size
            ));
        }
        Ok(block_x.div_ceil(self.size))
    }

    pub(super) fn reduce_xor<B: SimtBuilder>(
        self,
        b: &B,
        mut val: B::F32,
        group_lanes: u32,
    ) -> B::F32 {
        let sg = b.subgroup_size();
        let width = group_lanes.min(self.size);
        // Active warp member mask MUST reflect all lanes in the warp executing
        // `shfl.sync` (full 0xFFFF_FFFF whenever `block_dim_x >= warp_size`,
        // or `(1 << block_dim_x) - 1` for sub-warp CTAs) — NEVER `(1 << group_lanes) - 1`,
        // which causes SM70+ UB/deadlock when all 32 lanes execute sub-warp shuffles.
        let active_lanes = b
            .block_threads()
            .filter(|&bt| bt > 0 && bt < sg)
            .unwrap_or(sg);
        let member_mask = if active_lanes >= 32 {
            0xffff_ffffu32
        } else {
            (1u32 << active_lanes) - 1
        };
        let mut offset = width / 2;
        while offset > 0 {
            let other = b.shfl_bfly_f32_masked(val, offset, member_mask);
            val = b.add_f32(val, other);
            offset /= 2;
        }
        val
    }
}

/// Typed SSA value handle tracked in [`LowerEnv`].
pub enum TypedVal<B: SimtBuilder> {
    F16(B::U16),
    BF16(B::U16),
    U32(B::U32),
    /// Signed 32-bit two's-complement integer stored in a 32-bit integer register.
    I32(B::U32),
    S32(B::S32),
    U64(B::U64),
    F32(B::F32),
    Pred(B::Pred),
}

impl<B: SimtBuilder> Clone for TypedVal<B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: SimtBuilder> Copy for TypedVal<B> {}

impl<B: SimtBuilder> fmt::Debug for TypedVal<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F16(v) => f.debug_tuple("F16").field(v).finish(),
            Self::BF16(v) => f.debug_tuple("BF16").field(v).finish(),
            Self::U32(v) => f.debug_tuple("U32").field(v).finish(),
            Self::I32(v) => f.debug_tuple("I32").field(v).finish(),
            Self::S32(v) => f.debug_tuple("S32").field(v).finish(),
            Self::U64(v) => f.debug_tuple("U64").field(v).finish(),
            Self::F32(v) => f.debug_tuple("F32").field(v).finish(),
            Self::Pred(v) => f.debug_tuple("Pred").field(v).finish(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum SlabRowKey {
    Axis(AxisId),
    Val(ValId),
}

pub(super) struct ScopeSnapshot<B: SimtBuilder> {
    vals: HashMap<ValId, TypedVal<B>>,
    slab_row_cache: HashMap<(TensorId, SlabRowKey), (B::U64, B::U32)>,
    slab_div_cache: HashMap<(usize, SlabRowKey), (B::U32, B::U32)>,
}

impl<B: SimtBuilder> Clone for ScopeSnapshot<B> {
    fn clone(&self) -> Self {
        Self {
            vals: self.vals.clone(),
            slab_row_cache: self.slab_row_cache.clone(),
            slab_div_cache: self.slab_div_cache.clone(),
        }
    }
}

/// Fallback hardware CTA shared-memory ceiling (bytes) used ONLY when a caller
/// does not bind an explicit target/kernel CTA SMEM budget on [`LowerEnv`].
/// Never derived from requested bytes + padding.
pub const DEFAULT_CTA_SMEM_BUDGET_BYTES: u32 = 232_448;

pub(super) struct LowerEnvState<B: SimtBuilder> {
    pub(super) vals: HashMap<ValId, TypedVal<B>>,
    pub(super) multi_row_vals: HashMap<ValId, Vec<B::F32>>,
    /// Staged SMEM accumulator tiles `(smem_base, eff_tile_m, eff_tile_n, acc_elem)`
    /// published by earlier sibling `Contract` nodes for a coupled multi-accum
    /// epilogue (`CoupledContractEpilogue`, e.g. `dense_expand`'s `gate + up`).
    pub(super) coupled_mma_tiles: HashMap<ValId, (B::U32, u32, u32, MatrixElem)>,
    pub(super) reg_tensors: HashMap<TensorId, TypedVal<B>>,
    pub(super) multi_row_tensors: HashMap<TensorId, Vec<TypedVal<B>>>,
    pub(super) axes: HashMap<AxisId, B::U32>,
    pub(super) parallel_axes: HashSet<AxisId>,
    pub(super) block_stride_axes: HashSet<AxisId>,
    pub(super) block_stride_barrier_axes: HashSet<AxisId>,
    pub(super) warp_tiled_axes: HashMap<AxisId, u32>,
    pub(super) non_uniform_axes: HashSet<AxisId>,
    pub(super) non_uniform_vals: HashSet<ValId>,
    pub(super) non_uniform_control_depth: u32,
    pub(super) enclosing_shared_axes: HashSet<AxisId>,
    /// Dedicated SMEM slots allocated strictly through [`crate::PlannedSmemArena`]
    /// for `ValueResidency::Shared { smem_offset, .. }` producer-consumer edges.
    planned_shared_residency_slots: Vec<(u32, B::U32)>,
    pub(super) hoisted_buf_bases: HashMap<TensorId, B::U64>,
    pub(super) slab_row_cache: HashMap<(TensorId, SlabRowKey), (B::U64, B::U32)>,
    pub(super) slab_div_cache: HashMap<(usize, SlabRowKey), (B::U32, B::U32)>,
    pub(super) dag_scratch_smem_base: Option<B::U32>,
    pub(super) cta_reduce_smem_base: Option<B::U32>,
    pub(super) block_dim_x: Option<u32>,
    pub(super) row_cooperative_1d_grid: bool,
    pub(super) contract_consumer_grid: bool,
    pub(super) promoted_2d_delegated_grid: bool,
    pub(super) outer_2d_cta_coop_grid: bool,
    pub(super) outer_2d_warp_tiled_grid: bool,
    pub(super) cta_coop_mode: bool,
    pub(super) warp_coop_mode: bool,
    pub(super) in_block_stride: bool,
    pub(super) last_stmt_was_barrier: bool,
    pub(super) delegated_thread_strided_axes: Vec<AxisId>,
    pub(super) delegated_warp_tiled_axes: Vec<(AxisId, u32)>,
    pub(super) multi_row_warp_mapping: Option<MultiRowWarpMapping>,
    pub(super) segmented_contract_cursor: usize,
    pub(super) segmented_contract_cta_base: Option<B::U32>,
    pub(super) prequant_acts: Vec<seismic_schedule::CpuActPreQuantSpec>,
    pub(super) root_execution_mode: RootExecutionMode,
    pub(super) standalone_single_node: bool,
    pub(super) tile_pipeline: Option<TilePipelineSpec>,
    pub(super) mma_linearized_x: bool,
    pub(super) used_origin_aligned_16b: HashSet<TensorId>,
    pub(super) online_softmax_split: Option<OnlineSoftmaxSplitSpec>,
    pub(super) split_reduce: Option<seismic_schedule::SplitReduceSpec>,
    pub(super) contract_col_coord: Option<B::U32>,
    pub(super) contract_row_coord: Option<B::U32>,
    /// Active 64-bit grid-strided CTA ordinal per grid dimension `[X, Y, Z]` when
    /// an outer grid-strided CTA loop (`CtaGridStrided` or explicit
    /// `CtaGridStrideDomain`) wraps the kernel body.
    pub(super) cta_grid_strided_ordinals: [Option<B::U64>; 3],
    /// Pre-allocated kernel-entry-scope mutable cells for values defined in one
    /// scheduled stage and read in a later stage of the same kernel. Allocating
    /// at entry scope guarantees strict SSA dominance across sibling stage
    /// guard/loop blocks on every backend (PTX, SPIR-V, MSL, CPU).
    pub(super) cross_stage_cells: HashMap<ValId, TypedVal<B>>,
    /// Pre-allocated outer-scope mutable F32 cells for `MultiRowWarpMapping`
    /// outputs produced inside segmented `if_else(in_seg, ...)` dispatches so
    /// downstream fused epilogues read strictly dominating SSA registers.
    pub(super) multi_row_cross_stage_cells: HashMap<ValId, Vec<B::F32>>,
    /// Scoped CTA-local SMEM base overrides (`TensorId -> (smem_base_u32, prefix_dims)`),
    /// used by bounded-SMEM lowerings (e.g. Decode Split-KV) to redirect CTA-private
    /// symbolic scratch tensors into 16B-aligned SMEM tiles with `barrier_shared()` only
    /// and zero global scratch traffic.
    pub(super) smem_tensor_overrides: HashMap<TensorId, (B::U32, usize)>,
    /// Scoped small constant-indexed `u32` register-slot overrides (`TensorId -> Vec<B::U32>`),
    /// used to keep the 4-word `SpanList` streaming cursor in 4 scalar `u32` registers
    /// with ZERO SMEM traffic and ZERO barriers inside `for t`.
    pub(super) reg_u32_slot_overrides: HashMap<TensorId, Vec<B::U32>>,
    /// Scoped lane-private `f32` scalar register overrides (`TensorId -> B::F32`),
    /// used by direct-register dense K/V decode to load `k_vec`/`v_vec` columns directly
    /// from global memory into lane registers with ZERO SMEM staging and ZERO barriers.
    pub(super) reg_f32_scalar_overrides: HashMap<TensorId, B::F32>,
    /// True if any CTA-coop statement has written to non-shared global memory
    /// since kernel entry or the last `mem_device` barrier.
    pub(super) cta_dirty_global: bool,
    /// Optional proven head-dimension `(w_extent_sym, w_val)` carried from `ScheduledKernel`.
    pub(super) known_head_dim_w: Option<(SymExpr, u32)>,
    /// Real device/caller CTA SMEM hard cap in bytes (`max_smem_bytes_per_cta`,
    /// when explicitly bound via [`LowerEnv::set_cta_smem_budget_bytes`]).
    /// Never derived from advisory `ScheduledKernel::budget().smem_bytes`
    /// estimates or from requested allocation sizes.
    pub(super) cta_smem_budget_bytes: Option<u32>,
    /// Monotonically tracked CTA SMEM bytes already allocated across all
    /// concurrently-live arenas in this launch (DAG scratch, CTA reduce,
    /// contract pipeline staging, and kernel-level local layouts).
    pub(super) allocated_smem_bytes: u32,
    /// Optional pre-solved kernel-level [`LaunchLocalSmemLayout`] and its
    /// [`DerivedFence`]s, consumed verbatim without re-solving.
    pub(super) kernel_local_layout: Option<(
        seismic_schedule::scratch::LaunchLocalSmemLayout,
        Vec<seismic_schedule::scratch::DerivedFence>,
    )>,
    pub(super) kernel_storage: Option<crate::planned_smem::KernelSmemStorage<B::U32>>,
    kernel_storage_taken: bool,
    /// `TensorRole::Scratch` tensors that are bound in this launch's ABI and
    /// proven never written by any node in this launch (i.e., materialized by a
    /// prior launch), so unconditional loads from them may be rematerialized
    /// safely inside absorbed epilogues (`ContractOutputBody`).
    pub(super) read_only_scratch_tensors: HashSet<TensorId>,
}

/// Lowering environment mapping IR IDs to [`SimtBuilder`] registers.
///
/// Uses interior mutability so structured control-flow closures (`if_else`,
/// `while_loop`) share one environment cleanly.
pub struct LowerEnv<'c, B: SimtBuilder> {
    pub ctx: &'c LoweringContext,
    /// Shared by expression lowering and the backend's module flags.
    pub(super) exact_math: bool,
    pub launch_scratch: Option<LaunchScratchBinding<'c>>,
    pub(super) state: RefCell<LowerEnvState<B>>,
}

impl<'c, B: SimtBuilder> LowerEnv<'c, B> {
    pub fn new(ctx: &'c LoweringContext) -> Self {
        Self::with_block_dim_x_and_scratch(ctx, ctx.abi.block_dim_x, ctx.abi.launch_scratch_binding())
    }

    pub fn with_block_dim_x(ctx: &'c LoweringContext, block_dim_x: Option<u32>) -> Self {
        Self::with_block_dim_x_and_scratch(ctx, block_dim_x, ctx.abi.launch_scratch_binding())
    }

    pub fn with_block_dim_x_and_scratch(
        ctx: &'c LoweringContext,
        block_dim_x: Option<u32>,
        launch_scratch: Option<LaunchScratchBinding<'c>>,
    ) -> Self {
        Self {
            ctx,
            exact_math: ctx.policy.precision.is_exact()
                || ctx.policy.precision.has_any_exact_observable(),
            launch_scratch,
            state: RefCell::new(LowerEnvState {
                vals: HashMap::new(),
                multi_row_vals: HashMap::new(),
                coupled_mma_tiles: HashMap::new(),
                reg_tensors: HashMap::new(),
                multi_row_tensors: HashMap::new(),
                axes: HashMap::new(),
                parallel_axes: HashSet::new(),
                block_stride_axes: HashSet::new(),
                block_stride_barrier_axes: HashSet::new(),
                warp_tiled_axes: HashMap::new(),
                non_uniform_axes: HashSet::new(),
                non_uniform_vals: HashSet::new(),
                non_uniform_control_depth: 0,
                enclosing_shared_axes: HashSet::new(),
                planned_shared_residency_slots: Vec::new(),
                hoisted_buf_bases: HashMap::new(),
                slab_row_cache: HashMap::new(),
                slab_div_cache: HashMap::new(),
                dag_scratch_smem_base: None,
                cta_reduce_smem_base: None,
                block_dim_x,
                row_cooperative_1d_grid: false,
                contract_consumer_grid: false,
                promoted_2d_delegated_grid: false,
                outer_2d_cta_coop_grid: false,
                outer_2d_warp_tiled_grid: false,
                cta_coop_mode: false,
                warp_coop_mode: false,
                in_block_stride: false,
                last_stmt_was_barrier: false,
                delegated_thread_strided_axes: Vec::new(),
                delegated_warp_tiled_axes: Vec::new(),
                multi_row_warp_mapping: None,
                segmented_contract_cursor: 0,
                segmented_contract_cta_base: None,
                prequant_acts: Vec::new(),
                root_execution_mode: RootExecutionMode::ParallelGrid,
                standalone_single_node: false,
                tile_pipeline: None,
                mma_linearized_x: false,
                used_origin_aligned_16b: HashSet::new(),
                online_softmax_split: None,
                split_reduce: None,
                contract_col_coord: None,
                contract_row_coord: None,
                cta_grid_strided_ordinals: [None; 3],
                cross_stage_cells: HashMap::new(),
                multi_row_cross_stage_cells: HashMap::new(),
                smem_tensor_overrides: HashMap::new(),
                reg_u32_slot_overrides: HashMap::new(),
                reg_f32_scalar_overrides: HashMap::new(),
                cta_dirty_global: false,
                known_head_dim_w: None,
                cta_smem_budget_bytes: None,
                allocated_smem_bytes: 0,
                kernel_local_layout: None,
                kernel_storage: None,
                kernel_storage_taken: false,
                read_only_scratch_tensors: HashSet::new(),
            }),
        }
    }

    /// Pre-allocate kernel-entry-scope mutable cells for values defined in one
    /// scheduled stage and read in a later stage so their SSA definitions
    /// strictly dominate every sibling stage block across all backends.
    pub(super) fn preallocate_cross_stage_cells(
        &self,
        b: &B,
        vals: &[ValId],
    ) -> Result<(), String> {
        let mut sorted: Vec<ValId> = vals.to_vec();
        sorted.sort_unstable_by_key(|v| v.0);
        sorted.dedup();
        for vid in sorted {
            let Some(&dtype) = self.ctx.index.val_dtypes.get(&vid) else {
                continue;
            };
            let cell = alloc_zero_cell(b, dtype)?;
            let mut s = self.state.borrow_mut();
            s.cross_stage_cells.insert(vid, cell);
            s.vals.insert(vid, cell);
        }
        Ok(())
    }

    /// Return the pre-allocated dominating cell for `vid`, if any.
    pub(super) fn cross_stage_cell(&self, vid: ValId) -> Option<TypedVal<B>> {
        self.state.borrow().cross_stage_cells.get(&vid).copied()
    }

    /// Return the pre-allocated dominating multi-row cells for `vid`, if any.
    pub(super) fn multi_row_cross_stage_cells(&self, vid: ValId) -> Option<Vec<B::F32>> {
        self.state.borrow().multi_row_cross_stage_cells.get(&vid).cloned()
    }

    /// Ensure every output `ValId` of `node` has a mutable cell registered in
    /// `cross_stage_cells` at the current (outer) scope before entering any
    /// nested branch (`if_else(in_n)`, `if_else(is_writer)`, `if_else(is_tid0)`,
    /// `if_else(in_seg)`). Existing Scope-0 cells are preserved untouched.
    pub(super) fn ensure_node_output_cells(
        &self,
        b: &B,
        node: &ScheduledNode,
    ) -> Result<(), String> {
        if self.is_standalone_single_node() {
            return Ok(());
        }
        for edge in &node.outputs {
            if self.state.borrow().cross_stage_cells.contains_key(&edge.val) {
                continue;
            }
            let dtype = self
                .ctx
                .index
                .val_dtypes()
                .get(&edge.val)
                .copied()
                .unwrap_or(DType::F32);
            let cell = alloc_zero_cell(b, dtype)?;
            let mut s = self.state.borrow_mut();
            s.cross_stage_cells.insert(edge.val, cell);
            s.vals.insert(edge.val, cell);
        }
        Ok(())
    }

    /// Ensure every F32-compatible output `ValId` of `node` has `slot_count`
    /// outer-scope mutable F32 cells registered in `multi_row_cross_stage_cells`
    /// before entering a segmented branch (`if_else(in_seg)`).
    pub(super) fn ensure_multi_row_output_cells(
        &self,
        b: &B,
        node: &ScheduledNode,
        slot_count: usize,
    ) {
        if self.is_standalone_single_node() || slot_count == 0 {
            return;
        }
        for edge in &node.outputs {
            if self
                .state
                .borrow()
                .multi_row_cross_stage_cells
                .contains_key(&edge.val)
            {
                continue;
            }
            if !matches!(
                self.ctx.index.val_dtypes().get(&edge.val),
                None | Some(DType::F32 | DType::F16 | DType::BF16)
            ) {
                continue;
            }
            let cells: Vec<B::F32> = (0..slot_count)
                .map(|_| b.alloc_f32(b.const_f32(0.0)))
                .collect();
            let mut s = self.state.borrow_mut();
            s.multi_row_cross_stage_cells
                .insert(edge.val, cells.clone());
            if matches!(
                self.ctx.index.val_dtypes().get(&edge.val),
                None | Some(DType::F32)
            ) {
                s.multi_row_vals.insert(edge.val, cells.clone());
            }
            if let Some(layout) = self.launch_scratch {
                if let Some(alloc) = layout.placement_for_val(edge.val) {
                    if layout.effective_launch_idx() == alloc.producer_launch
                        && alloc.local_forwarding == Some(ScratchTier::Registers)
                    {
                        if let Some(tid) = layout.tensor_for_alloc(alloc) {
                            s.multi_row_tensors
                                .insert(tid, cells.iter().copied().map(TypedVal::F32).collect());
                        }
                    }
                }
            }
        }
    }

    pub fn set_contract_row_col_coords(&self, row: Option<B::U32>, col: Option<B::U32>) {
        let mut s = self.state.borrow_mut();
        s.contract_row_coord = row;
        s.contract_col_coord = col;
    }

    pub fn contract_col_coord(&self) -> Option<B::U32> {
        self.state.borrow().contract_col_coord
    }

    pub fn contract_row_coord(&self) -> Option<B::U32> {
        self.state.borrow().contract_row_coord
    }

    pub fn set_segmented_contract_cta_base(&self, base: Option<B::U32>) {
        self.state.borrow_mut().segmented_contract_cta_base = base;
    }

    pub fn segmented_contract_cta_base(&self) -> Option<B::U32> {
        self.state.borrow().segmented_contract_cta_base
    }

    pub fn record_used_origin_aligned_16b(&self, tensor: TensorId) {
        self.state.borrow_mut().used_origin_aligned_16b.insert(tensor);
    }

    pub fn take_used_origin_aligned_16b(&self) -> HashSet<TensorId> {
        std::mem::take(&mut self.state.borrow_mut().used_origin_aligned_16b)
    }

    pub fn tile_pipeline(&self) -> Option<TilePipelineSpec> {
        self.state.borrow().tile_pipeline.clone()
    }

    /// Active X-dimension thread count for multi-packet K striding.
    pub fn block_dim_x(&self, b: &B) -> u32 {
        self.state
            .borrow()
            .block_dim_x
            .unwrap_or_else(|| b.subgroup_size())
            .max(1)
    }

    pub fn insert_val(&self, vid: ValId, val: TypedVal<B>) {
        let mut s = self.state.borrow_mut();
        s.vals.insert(vid, val);
        s.slab_row_cache
            .retain(|(_, rk), _| *rk != SlabRowKey::Val(vid));
        s.slab_div_cache
            .retain(|(_, rk), _| *rk != SlabRowKey::Val(vid));
    }

    /// Bind an SSA scalar `ValId` in this lowering environment and spill it to
    /// its scheduled [`LaunchScratchBinding`] shared/external slot when this
    /// launch is the value's producer.
    pub(super) fn define_val(&self, b: &B, vid: ValId, val: TypedVal<B>) -> Result<(), String> {
        let existing_cell = self.state.borrow().cross_stage_cells.get(&vid).copied();
        let bound_val = if let Some(cell) = existing_cell {
            assign_mutable_cell(b, cell, val)?;
            cell
        } else {
            val
        };
        self.insert_val(vid, bound_val);
        let Some(layout) = self.launch_scratch else {
            return Ok(());
        };
        let Some(alloc) = layout.placement_for_val(vid) else {
            return Ok(());
        };
        if layout.effective_launch_idx() != alloc.producer_launch {
            return Ok(());
        }
        let storage_dtype = self.ctx.index.val_dtypes.get(&vid).copied();
        let multi_lane = self.block_dim_x(b) > 1;
        let alloc_scope = alloc.footprint.scope();
        if alloc.local_forwarding == Some(ScratchTier::Shared) {
            if let Some(slot) = alloc.shared_slot {
                let smem_addr = self.dag_shared_slot_addr(
                    b,
                    layout.scratch_smem_bytes(),
                    slot.byte_offset,
                    b.const_u32(0),
                );
                let guard_lane0 = multi_lane
                    && (matches!(
                        alloc_scope,
                        ValueReplicationScope::Invocation | ValueReplicationScope::Cta
                    ) || self.is_cta_coop_active());
                if guard_lane0 {
                    let is_lane0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
                    b.if_else(
                        is_lane0,
                        |b| store_shared_typed(b, smem_addr, val, storage_dtype),
                        |_| Ok(()),
                    )?;
                } else {
                    store_shared_typed(b, smem_addr, val, storage_dtype)?;
                }
            }
        }
        if let Some(gslot) = layout.external_slot_for_alloc(alloc) {
            let base = self.dag_global_slot_base(b, &gslot, alloc_scope)?;
            let guard_lane0 = multi_lane
                && (self.is_cta_coop_active()
                    || (matches!(
                        gslot.privatization,
                        ScratchPrivatizationMode::None | ScratchPrivatizationMode::PerCta { .. }
                    ) && matches!(
                        alloc_scope,
                        ValueReplicationScope::Invocation | ValueReplicationScope::Cta
                    )));
            if guard_lane0 {
                let is_lane0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
                b.if_else(
                    is_lane0,
                    |b| store_global_typed(b, base, b.const_u32(0), val, storage_dtype),
                    |_| Ok(()),
                )?;
            } else {
                store_global_typed(b, base, b.const_u32(0), val, storage_dtype)?;
            }
        }
        Ok(())
    }

    pub fn get_val(&self, vid: ValId) -> Option<TypedVal<B>> {
        self.state.borrow().vals.get(&vid).copied()
    }

    pub fn insert_multi_row_val(&self, vid: ValId, vals: Vec<B::F32>) {
        self.state.borrow_mut().multi_row_vals.insert(vid, vals);
    }

    pub fn multi_row_vals_snapshot(&self) -> Vec<(ValId, Vec<B::F32>)> {
        self.state
            .borrow()
            .multi_row_vals
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect()
    }

    pub fn insert_coupled_mma_tile(
        &self,
        vid: ValId,
        smem_base: B::U32,
        eff_tile_m: u32,
        eff_tile_n: u32,
        acc_elem: MatrixElem,
    ) {
        self.state
            .borrow_mut()
            .coupled_mma_tiles
            .insert(vid, (smem_base, eff_tile_m, eff_tile_n, acc_elem));
    }

    pub fn coupled_mma_tiles_snapshot(&self) -> Vec<(ValId, B::U32, u32, u32, MatrixElem)> {
        self.state
            .borrow()
            .coupled_mma_tiles
            .iter()
            .map(|(&vid, &(base, tm, tn, elem))| (vid, base, tm, tn, elem))
            .collect()
    }

    pub fn vals_snapshot(&self) -> HashMap<ValId, TypedVal<B>> {
        self.state.borrow().vals.clone()
    }

    pub fn restore_vals(&self, snapshot: HashMap<ValId, TypedVal<B>>) {
        self.state.borrow_mut().vals = snapshot;
    }

    pub fn insert_reg_tensor(&self, tid: TensorId, val: TypedVal<B>) {
        self.state.borrow_mut().reg_tensors.insert(tid, val);
    }

    pub fn get_reg_tensor(&self, tid: TensorId) -> Option<TypedVal<B>> {
        self.state.borrow().reg_tensors.get(&tid).copied()
    }

    pub fn reg_tensors_snapshot(&self) -> HashMap<TensorId, TypedVal<B>> {
        self.state.borrow().reg_tensors.clone()
    }

    pub fn restore_reg_tensors(&self, snapshot: HashMap<TensorId, TypedVal<B>>) {
        self.state.borrow_mut().reg_tensors = snapshot;
    }

    pub fn insert_multi_row_tensor(&self, tid: TensorId, vals: Vec<TypedVal<B>>) {
        self.state.borrow_mut().multi_row_tensors.insert(tid, vals);
    }

    pub fn multi_row_tensors_snapshot(&self) -> Vec<(TensorId, Vec<TypedVal<B>>)> {
        self.state
            .borrow()
            .multi_row_tensors
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect()
    }

    pub fn insert_axis(&self, aid: AxisId, val: B::U32) {
        let mut s = self.state.borrow_mut();
        s.axes.insert(aid, val);
        // Evict cached slab pointers and div/rem pairs keyed by `aid` or by any
        // `Val` (which may have been derived from `aid`).
        s.slab_row_cache
            .retain(|(_, rk), _| matches!(rk, SlabRowKey::Axis(other) if *other != aid));
        s.slab_div_cache
            .retain(|(_, rk), _| matches!(rk, SlabRowKey::Axis(other) if *other != aid));
    }

    pub fn restore_axis(&self, aid: AxisId, prev: Option<B::U32>) {
        let mut s = self.state.borrow_mut();
        match prev {
            Some(v) => {
                s.axes.insert(aid, v);
            }
            None => {
                s.axes.remove(&aid);
                s.parallel_axes.remove(&aid);
            }
        }
        s.slab_row_cache
            .retain(|(_, rk), _| matches!(rk, SlabRowKey::Axis(other) if *other != aid));
        s.slab_div_cache
            .retain(|(_, rk), _| matches!(rk, SlabRowKey::Axis(other) if *other != aid));
    }

    pub(super) fn scope_snapshot(&self) -> ScopeSnapshot<B> {
        let s = self.state.borrow();
        ScopeSnapshot {
            vals: s.vals.clone(),
            slab_row_cache: s.slab_row_cache.clone(),
            slab_div_cache: s.slab_div_cache.clone(),
        }
    }

    pub(super) fn restore_scope(&self, snapshot: ScopeSnapshot<B>) {
        let mut s = self.state.borrow_mut();
        s.vals = snapshot.vals;
        s.slab_row_cache = snapshot.slab_row_cache;
        s.slab_div_cache = snapshot.slab_div_cache;
    }

    /// Execute `f` inside an isolated SSA scope snapshot (`vals`, `slab_row_cache`,
    /// `slab_div_cache`), unconditionally restoring the outer scope on exit so no
    /// SSA register defined or lazily materialized inside a nested `if`/`for`/`while`
    /// can ever escape and cause a non-dominating use in a sibling or outer scope.
    pub(super) fn with_isolated_scope<T>(&self, f: impl FnOnce() -> T) -> T {
        let snap = self.scope_snapshot();
        let res = f();
        self.restore_scope(snap);
        res
    }

    pub(super) fn slab_cache_snapshot(
        &self,
    ) -> (
        HashMap<(TensorId, SlabRowKey), (B::U64, B::U32)>,
        HashMap<(usize, SlabRowKey), (B::U32, B::U32)>,
    ) {
        let s = self.state.borrow();
        (s.slab_row_cache.clone(), s.slab_div_cache.clone())
    }

    pub(super) fn restore_slab_cache(
        &self,
        snapshot: (
            HashMap<(TensorId, SlabRowKey), (B::U64, B::U32)>,
            HashMap<(usize, SlabRowKey), (B::U32, B::U32)>,
        ),
    ) {
        let mut s = self.state.borrow_mut();
        s.slab_row_cache = snapshot.0;
        s.slab_div_cache = snapshot.1;
    }

    pub(super) fn retain_slab_cache_for_vals(&self, live_vals: &HashMap<ValId, TypedVal<B>>) {
        let mut s = self.state.borrow_mut();
        s.slab_row_cache.retain(|(_, rk), _| match rk {
            SlabRowKey::Axis(_) => true,
            SlabRowKey::Val(v) => live_vals.contains_key(v),
        });
        s.slab_div_cache.retain(|(_, rk), _| match rk {
            SlabRowKey::Axis(_) => true,
            SlabRowKey::Val(v) => live_vals.contains_key(v),
        });
    }

    pub fn get_axis(&self, aid: AxisId) -> Option<B::U32> {
        self.state.borrow().axes.get(&aid).copied()
    }

    pub fn mark_parallel_axis(&self, aid: AxisId) {
        self.state.borrow_mut().parallel_axes.insert(aid);
    }

    pub fn is_parallel_axis(&self, aid: AxisId) -> bool {
        self.state.borrow().parallel_axes.contains(&aid)
    }

    pub fn mark_block_stride_axis(&self, aid: AxisId) {
        let mut s = self.state.borrow_mut();
        s.block_stride_axes.insert(aid);
        s.non_uniform_axes.insert(aid);
    }

    pub fn is_block_stride_axis(&self, aid: AxisId) -> bool {
        self.state.borrow().block_stride_axes.contains(&aid)
    }

    pub fn is_enclosing_shared_axis(&self, aid: AxisId) -> bool {
        self.state.borrow().enclosing_shared_axes.contains(&aid)
    }

    pub fn has_enclosing_shared_axes(&self) -> bool {
        !self.state.borrow().enclosing_shared_axes.is_empty()
    }

    pub fn mark_enclosing_shared_axis(&self, aid: AxisId) {
        self.state.borrow_mut().enclosing_shared_axes.insert(aid);
    }

    pub fn mark_block_stride_barrier_axis(&self, aid: AxisId) {
        let mut s = self.state.borrow_mut();
        s.block_stride_axes.insert(aid);
        s.block_stride_barrier_axes.insert(aid);
        s.non_uniform_axes.insert(aid);
    }

    pub fn is_block_stride_barrier_axis(&self, aid: AxisId) -> bool {
        self.state.borrow().block_stride_barrier_axes.contains(&aid)
    }

    pub fn mark_warp_tiled_axis(&self, aid: AxisId, subgroup_size: u32) {
        let mut s = self.state.borrow_mut();
        s.warp_tiled_axes.insert(aid, subgroup_size);
        s.non_uniform_axes.insert(aid);
    }

    pub fn set_axis_non_uniform(&self, aid: AxisId, non_uniform: bool) {
        let mut s = self.state.borrow_mut();
        if non_uniform {
            s.non_uniform_axes.insert(aid);
        } else {
            s.non_uniform_axes.remove(&aid);
        }
    }

    pub fn is_axis_non_uniform(&self, aid: AxisId) -> bool {
        self.state.borrow().non_uniform_axes.contains(&aid)
    }

    pub fn set_val_non_uniform(&self, vid: ValId, non_uniform: bool) {
        let mut s = self.state.borrow_mut();
        if non_uniform {
            s.non_uniform_vals.insert(vid);
        } else {
            s.non_uniform_vals.remove(&vid);
        }
    }

    pub fn is_val_non_uniform(&self, vid: ValId) -> bool {
        self.state.borrow().non_uniform_vals.contains(&vid)
    }

    pub fn is_cta_control_uniform(&self) -> bool {
        self.state.borrow().non_uniform_control_depth == 0
    }

    pub fn enter_non_uniform_control(&self) {
        self.state.borrow_mut().non_uniform_control_depth += 1;
    }

    pub fn exit_non_uniform_control(&self) {
        let mut s = self.state.borrow_mut();
        s.non_uniform_control_depth = s.non_uniform_control_depth.saturating_sub(1);
    }

    pub fn warp_tiled_axis_subgroup(&self, aid: AxisId) -> Option<u32> {
        self.state.borrow().warp_tiled_axes.get(&aid).copied()
    }

    pub fn is_standalone_single_node(&self) -> bool {
        self.state.borrow().standalone_single_node
    }

    pub fn set_standalone_single_node(&self, enabled: bool) {
        self.state.borrow_mut().standalone_single_node = enabled;
    }

    pub fn is_cta_coop_active(&self) -> bool {
        let s = self.state.borrow();
        s.cta_coop_mode && !s.in_block_stride
    }

    pub fn is_warp_coop_active(&self) -> bool {
        let s = self.state.borrow();
        s.cta_coop_mode && s.warp_coop_mode && !s.in_block_stride
    }

    pub fn is_cta_wide_coop_active(&self) -> bool {
        let s = self.state.borrow();
        s.cta_coop_mode && !s.warp_coop_mode && !s.in_block_stride
    }

    pub fn set_cta_coop_mode(&self, enabled: bool) {
        let mut s = self.state.borrow_mut();
        s.cta_coop_mode = enabled;
        if !enabled {
            s.warp_coop_mode = false;
            s.in_block_stride = false;
            s.last_stmt_was_barrier = false;
        }
    }

    pub fn set_warp_coop_mode(&self, enabled: bool) {
        let mut s = self.state.borrow_mut();
        s.warp_coop_mode = enabled;
        s.last_stmt_was_barrier = false;
    }

    pub fn set_in_block_stride(&self, active: bool) {
        self.state.borrow_mut().in_block_stride = active;
    }

    pub fn last_stmt_was_barrier(&self) -> bool {
        self.state.borrow().last_stmt_was_barrier
    }

    pub fn set_last_stmt_was_barrier(&self, val: bool) {
        self.state.borrow_mut().last_stmt_was_barrier = val;
    }

    pub fn cta_reduce_smem_base(&self) -> Option<B::U32> {
        self.state.borrow().cta_reduce_smem_base
    }

    pub fn online_softmax_split(&self) -> Option<OnlineSoftmaxSplitSpec> {
        self.state.borrow().online_softmax_split.clone()
    }

    pub fn set_online_softmax_split(&self, spec: Option<OnlineSoftmaxSplitSpec>) {
        self.state.borrow_mut().online_softmax_split = spec;
    }

    pub(super) fn set_shared_override(
        &self,
        tid: TensorId,
        smem_base: B::U32,
        prefix_dims: usize,
    ) -> Option<(B::U32, usize)> {
        self.state
            .borrow_mut()
            .smem_tensor_overrides
            .insert(tid, (smem_base, prefix_dims))
    }

    pub(super) fn restore_shared_override(
        &self,
        tid: TensorId,
        prev: Option<(B::U32, usize)>,
    ) {
        let mut st = self.state.borrow_mut();
        match prev {
            Some(v) => {
                st.smem_tensor_overrides.insert(tid, v);
            }
            None => {
                st.smem_tensor_overrides.remove(&tid);
            }
        }
    }

    pub(super) fn shared_override_for_tensor(&self, tid: TensorId) -> Option<(B::U32, usize)> {
        self.state
            .borrow()
            .smem_tensor_overrides
            .get(&tid)
            .copied()
    }

    pub(super) fn has_shared_overrides(&self) -> bool {
        !self.state.borrow().smem_tensor_overrides.is_empty()
    }

    pub(super) fn set_reg_u32_slot_override(
        &self,
        tid: TensorId,
        slots: Vec<B::U32>,
    ) -> Option<Vec<B::U32>> {
        self.state
            .borrow_mut()
            .reg_u32_slot_overrides
            .insert(tid, slots)
    }

    pub(super) fn restore_reg_u32_slot_override(
        &self,
        tid: TensorId,
        prev: Option<Vec<B::U32>>,
    ) {
        let mut st = self.state.borrow_mut();
        match prev {
            Some(v) => {
                st.reg_u32_slot_overrides.insert(tid, v);
            }
            None => {
                st.reg_u32_slot_overrides.remove(&tid);
            }
        }
    }

    pub(super) fn reg_u32_slot_override(&self, tid: TensorId, slot: usize) -> Option<B::U32> {
        self.state
            .borrow()
            .reg_u32_slot_overrides
            .get(&tid)
            .and_then(|v| v.get(slot).copied())
    }

    pub(super) fn set_reg_f32_scalar_override(
        &self,
        tid: TensorId,
        reg: B::F32,
    ) -> Option<B::F32> {
        self.state
            .borrow_mut()
            .reg_f32_scalar_overrides
            .insert(tid, reg)
    }

    pub(super) fn restore_reg_f32_scalar_override(
        &self,
        tid: TensorId,
        prev: Option<B::F32>,
    ) {
        let mut st = self.state.borrow_mut();
        match prev {
            Some(v) => {
                st.reg_f32_scalar_overrides.insert(tid, v);
            }
            None => {
                st.reg_f32_scalar_overrides.remove(&tid);
            }
        }
    }

    pub(super) fn reg_f32_scalar_override(&self, tid: TensorId) -> Option<B::F32> {
        self.state
            .borrow()
            .reg_f32_scalar_overrides
            .get(&tid)
            .copied()
    }

    pub(super) fn set_known_head_dim_w(&self, w: Option<(SymExpr, u32)>) {
        self.state.borrow_mut().known_head_dim_w = w;
    }

    pub(super) fn known_head_dim_w(&self) -> Option<(SymExpr, u32)> {
        self.state.borrow().known_head_dim_w.clone()
    }

    /// True iff `axis` is a CTA-uniform parallel axis (bound to `ctaid` / `grid_strided`,
    /// never lane-bound via `block_stride`, `warp_tiled`, or non-uniform control).
    pub(super) fn is_cta_uniform_parallel_axis(&self, axis: AxisId) -> bool {
        let s = self.state.borrow();
        s.parallel_axes.contains(&axis)
            && !s.block_stride_axes.contains(&axis)
            && !s.non_uniform_axes.contains(&axis)
            && !s.warp_tiled_axes.contains_key(&axis)
    }

    pub(super) fn cta_dirty_global(&self) -> bool {
        self.state.borrow().cta_dirty_global
    }

    pub(super) fn set_cta_dirty_global(&self, dirty: bool) {
        self.state.borrow_mut().cta_dirty_global = dirty;
    }

    pub fn set_split_reduce(&self, spec: Option<seismic_schedule::SplitReduceSpec>) {
        self.state.borrow_mut().split_reduce = spec;
    }

    pub fn split_reduce(&self) -> Option<seismic_schedule::SplitReduceSpec> {
        self.state.borrow().split_reduce.clone()
    }

    /// Bind the real device/kernel CTA shared-memory budget (in bytes) on this
    /// launch environment. All subsequent SMEM allocations are checked
    /// monotonically against this cap and fail closed on overrun.
    pub fn set_cta_smem_budget_bytes(&self, budget_bytes: u32) {
        self.state.borrow_mut().cta_smem_budget_bytes = Some(budget_bytes);
    }

    /// Builder-style variant of [`Self::set_cta_smem_budget_bytes`].
    pub fn with_cta_smem_budget_bytes(self, budget_bytes: u32) -> Self {
        self.set_cta_smem_budget_bytes(budget_bytes);
        self
    }

    /// Explicitly bound CTA SMEM budget cap in bytes, if set.
    pub fn cta_smem_budget_bytes(&self) -> Option<u32> {
        self.state.borrow().cta_smem_budget_bytes
    }

    /// Effective CTA SMEM budget cap in bytes (bound cap, or hardware ceiling
    /// [`DEFAULT_CTA_SMEM_BUDGET_BYTES`]; never derived from requested bytes).
    pub fn effective_cta_smem_budget_bytes(&self) -> u32 {
        self.state
            .borrow()
            .cta_smem_budget_bytes
            .unwrap_or(DEFAULT_CTA_SMEM_BUDGET_BYTES)
    }

    /// Total CTA SMEM bytes already reserved in this launch.
    pub fn allocated_smem_bytes(&self) -> u32 {
        self.state.borrow().allocated_smem_bytes
    }

    /// Remaining CTA SMEM bytes available in this launch (`cap - allocated`).
    pub fn remaining_cta_smem_bytes(&self) -> u32 {
        let st = self.state.borrow();
        let cap = st
            .cta_smem_budget_bytes
            .unwrap_or(DEFAULT_CTA_SMEM_BUDGET_BYTES);
        cap.saturating_sub(st.allocated_smem_bytes)
    }

    /// Monotonically reserve `bytes` from this launch's CTA SMEM budget,
    /// failing closed if `allocated + bytes` exceeds the CTA SMEM cap.
    pub fn reserve_cta_smem_bytes(&self, owner_origin: &str, bytes: u32) -> Result<(), String> {
        let mut st = self.state.borrow_mut();
        let cap = st
            .cta_smem_budget_bytes
            .unwrap_or(DEFAULT_CTA_SMEM_BUDGET_BYTES);
        let new_total = st.allocated_smem_bytes.checked_add(bytes).ok_or_else(|| {
            format!(
                "{owner_origin}: CTA SMEM allocation ({bytes} B) + already allocated ({} B) overflows u32",
                st.allocated_smem_bytes
            )
        })?;
        if new_total > cap {
            return Err(format!(
                "{owner_origin}: CTA SMEM allocation ({bytes} B) + already allocated ({} B) = {new_total} B exceeds CTA SMEM budget ({cap} B)",
                st.allocated_smem_bytes
            ));
        }
        st.allocated_smem_bytes = new_total;
        Ok(())
    }

    /// Attach a pre-solved kernel-level [`LaunchLocalSmemLayout`] and its
    /// [`DerivedFence`]s so contract/scratch slot checkouts consume its exact
    /// offsets directly from ONE [`PlannedSmemArena`] without re-solving.
    pub fn set_kernel_local_layout(
        &self,
        layout: seismic_schedule::scratch::LaunchLocalSmemLayout,
        derived_fences: Vec<seismic_schedule::scratch::DerivedFence>,
    ) {
        let mut st = self.state.borrow_mut();
        st.kernel_local_layout = Some((layout, derived_fences));
        assert!(st.kernel_storage.is_none() && !st.kernel_storage_taken);
    }

    /// Builder-style variant of [`Self::set_kernel_local_layout`].
    pub fn with_kernel_local_layout(
        self,
        layout: seismic_schedule::scratch::LaunchLocalSmemLayout,
        derived_fences: Vec<seismic_schedule::scratch::DerivedFence>,
    ) -> Self {
        self.set_kernel_local_layout(layout, derived_fences);
        self
    }

    fn ensure_kernel_local_arena_opened(&self, b: &B) -> Result<(), String> {
        let bytes = {
            let state = self.state.borrow();
            if state.kernel_storage_taken {
                return Err("kernel local storage already consumed".into());
            }
            if state.kernel_storage.is_some() {
                return Ok(());
            }
            state.kernel_local_layout.as_ref()
                .ok_or_else(|| "kernel local layout not bound or already consumed".to_string())?
                .0.total_smem_bytes
        };
        self.reserve_cta_smem_bytes("kernel_local_layout", bytes)?;
        let mut state = self.state.borrow_mut();
        let (layout, fences) = state.kernel_local_layout.as_ref().unwrap();
        state.kernel_storage = Some(crate::PlannedSmemArena::allocate_storage(b, layout, fences)?);
        Ok(())
    }

    /// Check out one or more concurrently-live CTA SMEM slots:
    /// 1. When `kernel_local_layout` is bound on `env`, opens that single
    ///    kernel-level [`PlannedSmemArena`] once and returns the exact
    ///    pre-solved slot addresses verbatim (never re-solving or discarding
    ///    custom legal offsets). Fails closed if ANY requested slot is missing
    ///    from the bound layout — including 0-match (all requested slots
    ///    missing).
    /// 2. When no `kernel_local_layout` is bound (`None`), solves through
    ///    [`solve_launch_local_layout`] against the REAL remaining CTA SMEM
    ///    budget (`cap - allocated_smem_bytes`, never `requested_bytes + padding`)
    ///    and monotonically reserves the solved bytes on `env`.
    pub fn checkout_cta_smem_slots(
        &self,
        b: &B,
        owner_origin: &str,
        specs: &[(&str, u32, u32)],
    ) -> Result<Vec<B::U32>, String> {
        if self.state.borrow().kernel_storage_taken {
            return Err(format!("{owner_origin}: dedicated emitter owns kernel local storage"));
        }
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        // 1. When a kernel-level LaunchLocalSmemLayout is bound on `env`,
        //    every requested CTA SMEM slot MUST resolve from that selected
        //    layout verbatim — NEVER fall through to re-solving (including on
        //    0-match), which would bypass the scheduler's priced layout and
        //    alter occupancy after pricing.
        let layout_check: Option<Result<(), (Vec<String>, Vec<String>)>> = {
            let st = self.state.borrow();
            st.kernel_local_layout.as_ref().map(|(layout, _)| {
                let missing: Vec<String> = specs
                    .iter()
                    .filter(|&&(id, _, _)| !layout.allocations.iter().any(|a| a.id == id))
                    .map(|&(id, _, _)| id.to_string())
                    .collect();
                if missing.is_empty() {
                    Ok(())
                } else {
                    let available: Vec<String> =
                        layout.allocations.iter().map(|a| a.id.clone()).collect();
                    Err((missing, available))
                }
            })
        };
        if let Some(check) = layout_check {
            match check {
                Ok(()) => {
                    self.ensure_kernel_local_arena_opened(b)?;
                    let mut state = self.state.borrow_mut();
                    let mut out = Vec::with_capacity(specs.len());
                    for &(id, align_bytes, byte_len) in specs {
                        let slot = state.kernel_local_layout.as_ref().unwrap().0.allocations
                            .iter().find(|alloc| alloc.id == id).unwrap();
                        let (slot_off, slot_len, slot_align) =
                            (slot.byte_offset, slot.byte_len, slot.align_bytes);
                        let req_len = byte_len.max(1);
                        if slot_len < req_len {
                            return Err(format!(
                                "{owner_origin}: kernel LaunchLocalSmemLayout slot '{id}' byte_len ({slot_len}) < required ({req_len})"
                            ));
                        }
                        if align_bytes == 0 || !align_bytes.is_power_of_two() {
                            return Err(format!(
                                "{owner_origin}: invalid alignment {align_bytes} for slot '{id}'"
                            ));
                        }
                        if slot_off % align_bytes != 0 || slot_align < align_bytes {
                            return Err(format!(
                                "{owner_origin}: kernel LaunchLocalSmemLayout slot '{id}' (offset={slot_off}, align={slot_align}) does not satisfy required alignment {align_bytes}"
                            ));
                        }
                        out.push(state.kernel_storage.as_mut().unwrap().slot_address(b, id)?);
                    }
                    return Ok(out);
                }
                Err((missing, available)) => {
                    return Err(format!(
                        "{owner_origin}: kernel LaunchLocalSmemLayout is missing requested slots {missing:?} (available slots: {available:?}; refusing to bypass selected layout and re-solve)"
                    ));
                }
            }
        }

        // 2. No kernel-level layout covering these slots: solve against REAL
        //    remaining CTA SMEM budget (`cap - allocated`), NEVER self-capping.
        use crate::{PlannedSmemArena, PlannedSmemEmitter, SlotOffset};
        use seismic_schedule::scratch::{
            LocalTempRequest, ParticipantKind, solve_launch_local_layout,
        };
        let mut reqs = Vec::with_capacity(specs.len());
        for &(id, align_bytes, byte_len) in specs {
            let eff_len = byte_len.max(1);
            reqs.push(LocalTempRequest {
                id: id.to_string(),
                owner_origin: owner_origin.to_string(),
                scope: ValueReplicationScope::Cta,
                elem_bytes: 1,
                extents: vec![SymExpr::Const(i64::from(eff_len))],
                align_bytes,
                live_interval: (0, 0),
                participant: ParticipantKind::CrossLaneCollective,
                phase_deps: vec![],
            });
        }
        let remaining_cap = self.remaining_cta_smem_bytes();
        let solved = solve_launch_local_layout(&reqs, remaining_cap, &|_| None).map_err(|e| {
            format!(
                "{owner_origin}: CTA SMEM allocation exceeds remaining budget ({remaining_cap} B remaining of {} B cap, {} B already allocated): {e}",
                self.effective_cta_smem_budget_bytes(),
                self.allocated_smem_bytes(),
            )
        })?;
        self.reserve_cta_smem_bytes(owner_origin, solved.layout.total_smem_bytes)?;
        let mut arena = PlannedSmemArena::from_layout(b, &solved.layout, &solved.derived_fences)?;
        let mut addrs = Vec::with_capacity(specs.len());
        for &(id, align_bytes, byte_len) in specs {
            let slot = arena.take_slot_by_id(id)?;
            arena.begin_write(&slot, 0)?;
            let addr = arena.slot_addr_for_write(
                &slot,
                SlotOffset::Static { byte_offset: 0 },
                byte_len.max(1),
                align_bytes,
            )?;
            addrs.push(addr);
        }
        Ok(addrs)
    }

    /// Allocate a dedicated, budget-checked CTA shared-memory tile through
    /// [`crate::PlannedSmemArena`] + [`seismic_schedule::scratch::solve_launch_local_layout`].
    ///
    /// Structurally disjoint from any kernel-local pipeline staging arena
    /// (`SMEM_SLOT_MMA_STAGE_*` / `SMEM_SLOT_MMA_EPILOGUE_C`) and from every
    /// sibling allocation, so coupled contractions cannot alias offset 0 by
    /// construction while remaining accounted against the launch's CTA SMEM
    /// budget.
    pub fn alloc_dedicated_cta_smem_slot(
        &self,
        b: &B,
        owner_origin: &str,
        slot_id: &str,
        align_bytes: u32,
        byte_len: u32,
    ) -> Result<B::U32, String> {
        use crate::{PlannedSmemArena, PlannedSmemEmitter, SlotOffset};
        use seismic_schedule::scratch::{
            LocalTempRequest, ParticipantKind, solve_launch_local_layout,
        };
        let eff_len = byte_len.max(1);
        let reqs = [LocalTempRequest {
            id: slot_id.to_string(),
            owner_origin: owner_origin.to_string(),
            scope: ValueReplicationScope::Cta,
            elem_bytes: 1,
            extents: vec![SymExpr::Const(i64::from(eff_len))],
            align_bytes,
            live_interval: (0, 0),
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: vec![],
        }];
        let remaining_cap = self.remaining_cta_smem_bytes();
        let solved = solve_launch_local_layout(&reqs, remaining_cap, &|_| None).map_err(|e| {
            format!(
                "{owner_origin}: dedicated CTA SMEM slot '{slot_id}' exceeds remaining budget ({remaining_cap} B remaining of {} B cap, {} B already allocated): {e}",
                self.effective_cta_smem_budget_bytes(),
                self.allocated_smem_bytes(),
            )
        })?;
        self.reserve_cta_smem_bytes(owner_origin, solved.layout.total_smem_bytes)?;
        let mut arena = PlannedSmemArena::from_layout(b, &solved.layout, &solved.derived_fences)?;
        let slot = arena.take_slot_by_id(slot_id)?;
        arena.begin_write(&slot, 0)?;
        arena.slot_addr_for_write(
            &slot,
            SlotOffset::Static { byte_offset: 0 },
            eff_len,
            align_bytes,
        )
    }

    pub(super) fn wait_status(&self, b: &B, repeated: bool) -> Result<(B::U32, bool), String> {
        use seismic_schedule::scratch::{DerivedFenceScope, WAIT_STATUS};
        let reusable = {
            let state = self.state.borrow();
            let (_, fences) = state.kernel_local_layout.as_ref()
                .ok_or("missing CTA wait status layout")?;
            let has_edge = |after| fences.iter().any(|f| {
                f.after_phase == after && f.before_phase == 0 && f.scope == DerivedFenceScope::Threadgroup
            });
            if !has_edge(0) || (repeated && !has_edge(1)) {
                return Err("missing CTA wait status publication or reuse fence".into());
            }
            has_edge(1)
        };
        let base = self.checkout_cta_smem_slots(b, WAIT_STATUS, &[(WAIT_STATUS, 4, 4)])?[0];
        Ok((base, reusable))
    }

    /// Fallible variant of [`Self::ensure_cta_reduce_smem_base`] that checks
    /// against the launch's real remaining CTA SMEM budget and fails closed on
    /// overrun.
    pub fn try_ensure_cta_reduce_smem_base(&self, b: &B, num_warps: u32) -> Result<B::U32, String> {
        if let Some(existing) = self.state.borrow().cta_reduce_smem_base {
            return Ok(existing);
        }
        let warp_count = num_warps.max(1);
        let bytes = warp_count.saturating_mul(4);
        let addrs = self.checkout_cta_smem_slots(
            b,
            "env_cta_coop_reduce_partials",
            &[(seismic_schedule::scratch::CTA_REDUCE_PARTIALS, 4, bytes)],
        )?;
        let base = addrs[0];
        self.state.borrow_mut().cta_reduce_smem_base = Some(base);
        Ok(base)
    }

    pub fn ensure_cta_reduce_smem_base(&self, b: &B, num_warps: u32) -> B::U32 {
        self.try_ensure_cta_reduce_smem_base(b, num_warps)
            .expect("ensure_cta_reduce_smem_base exceeds CTA SMEM budget")
    }

    /// Allocate a fresh dedicated [`crate::PlannedSmemArena`] shared-memory slot
    /// and bind it to a scheduled `ValueResidency::Shared { smem_offset, .. }`.
    ///
    /// Always allocates a distinct non-aliasing slot per invocation so coupled
    /// sibling MMA / AMX output tiles sharing `smem_offset == 0` receive strictly
    /// disjoint `PlannedSmemArena` addresses. Replaces legacy `shared_bases` /
    /// `get_or_alloc_shared`.
    pub fn alloc_planned_shared_slot(
        &self,
        b: &B,
        owner_origin: &str,
        slot_id: &str,
        smem_offset: u32,
        align_bytes: u32,
        byte_len: u32,
    ) -> Result<B::U32, String> {
        let base =
            self.alloc_dedicated_cta_smem_slot(b, owner_origin, slot_id, align_bytes, byte_len)?;
        let mut state = self.state.borrow_mut();
        if let Some(entry) = state
            .planned_shared_residency_slots
            .iter_mut()
            .find(|(off, _)| *off == smem_offset)
        {
            entry.1 = base;
        } else {
            state.planned_shared_residency_slots.push((smem_offset, base));
        }
        Ok(base)
    }

    /// Resolve a `ValueResidency::Shared { smem_offset, .. }` base address from
    /// either the opened kernel-level [`crate::PlannedSmemArena`] or a dedicated
    /// slot previously allocated by [`Self::alloc_planned_shared_slot`].
    ///
    /// Fails closed if no planned shared slot exists at `smem_offset` (never
    /// synthesizes an unbudgeted raw `shared_alloc`).
    pub fn resolve_planned_shared_slot(
        &self,
        b: &B,
        smem_offset: u32,
    ) -> Result<B::U32, String> {
        let state = self.state.borrow();
        if let Some(storage) = state.kernel_storage.as_ref() {
            if let Some(arena_base) = storage.arena_base_if_slot_at(smem_offset) {
                return Ok(if smem_offset == 0 {
                    arena_base
                } else {
                    b.add_u32(arena_base, b.const_u32(smem_offset))
                });
            }
        }
        if let Some(&(_, base)) = state
            .planned_shared_residency_slots
            .iter()
            .find(|&&(off, _)| off == smem_offset)
        {
            return Ok(base);
        }
        Err(format!(
            "missing planned shared slot at byte offset {smem_offset}"
        ))
    }

    /// A dedicated launch owns all of its slots and phase tokens. Transfer
    /// the bound storage once, retaining any disjoint prologue checkouts.
    pub(super) fn take_kernel_local_arena<'a>(
        &self,
        b: &'a B,
    ) -> Result<crate::PlannedSmemArena<'a, B>, String> {
        self.ensure_kernel_local_arena_opened(b)?;
        let mut state = self.state.borrow_mut();
        state.kernel_storage_taken = true;
        let storage = state.kernel_storage.take().expect("arena opened above");
        Ok(crate::PlannedSmemArena::bind_storage(b, storage))
    }

    pub(super) fn return_retired_kernel_arena(
        &self, arena: crate::PlannedSmemArena<'_, B>,
    ) -> Result<(), String> {
        let mut state = self.state.borrow_mut();
        assert!(state.kernel_storage_taken && state.kernel_storage.is_none());
        state.kernel_storage = Some(arena.retire()?);
        state.kernel_storage_taken = false;
        Ok(())
    }

    /// Resolve ONE single [`PlannedSmemArena`] from a solved
    /// [`LaunchLocalSmemLayout`] and its [`DerivedFence`] edges, reserving its
    /// `total_smem_bytes` monotonically against this launch's CTA SMEM budget.
    ///
    /// Preferred over legacy `dag_scratch_smem_base` / `ensure_cta_reduce_smem_base`
    /// for all new provider lowerers.
    pub fn open_planned_smem_arena<'a>(
        &self,
        b: &'a B,
        layout: &seismic_schedule::scratch::LaunchLocalSmemLayout,
        derived_fences: &[seismic_schedule::scratch::DerivedFence],
    ) -> Result<crate::PlannedSmemArena<'a, B>, String> {
        self.reserve_cta_smem_bytes("open_planned_smem_arena", layout.total_smem_bytes)?;
        crate::PlannedSmemArena::from_layout(b, layout, derived_fences)
    }

    /// Bind a pre-checked-out CTA shared-memory base address for `dag_scratch_smem`
    /// directly from a kernel's single [`PlannedSmemArena`] (avoiding opening a
    /// duplicate arena when `dag_scratch_smem` is already a slot in the kernel's
    /// `LaunchLocalSmemLayout`).
    pub(super) fn set_dag_scratch_smem_base(&self, base: B::U32) {
        self.state.borrow_mut().dag_scratch_smem_base = Some(base);
    }

    /// Fallible variant of [`Self::dag_scratch_smem_base`] that enforces the
    /// launch's real remaining CTA SMEM budget (never self-capping to
    /// `bytes + padding`) and fails closed on overrun.
    pub fn try_dag_scratch_smem_base(
        &self,
        b: &B,
        total_scratch_bytes: u32,
    ) -> Result<B::U32, String> {
        if let Some(existing) = self.state.borrow().dag_scratch_smem_base {
            return Ok(existing);
        }
        let bytes = total_scratch_bytes.max(16);
        let addrs = self.checkout_cta_smem_slots(
            b,
            "env_dag_scratch_smem",
            &[("dag_scratch_smem", 16, bytes)],
        )?;
        let base = addrs[0];
        self.state.borrow_mut().dag_scratch_smem_base = Some(base);
        Ok(base)
    }

    /// Allocate (once per kernel) the CTA shared-memory arena owned by
    /// [`LaunchScratchBinding`] and return its staging-disjoint base address.
    pub fn dag_scratch_smem_base(&self, b: &B, total_scratch_bytes: u32) -> B::U32 {
        self.try_dag_scratch_smem_base(b, total_scratch_bytes)
            .expect("dag_scratch_smem_base exceeds CTA SMEM budget")
    }

    /// Compute the exact CTA SMEM byte address for a [`SharedSlot`] at
    /// `slot_byte_offset + elem_byte_off` within the launch's `dag_scratch_smem`
    /// arena (disjoint from any staging SMEM allocations).
    pub fn dag_shared_slot_addr(
        &self,
        b: &B,
        total_scratch_bytes: u32,
        slot_byte_offset: u32,
        elem_byte_off: B::U32,
    ) -> B::U32 {
        let base = self.dag_scratch_smem_base(b, total_scratch_bytes);
        let slot_base = if slot_byte_offset == 0 {
            base
        } else {
            b.add_u32(base, b.const_u32(slot_byte_offset))
        };
        b.add_u32(slot_base, elem_byte_off)
    }

    /// Compute the exact 64-bit global base address for a [`GlobalSlot`] in
    /// `scratch_workspace`.
    ///
    /// When `apply_arena_base` is `true` (DAG plan slots), adds
    /// `layout.global_arena_base`; when `false` (intra-stage slots),
    /// `slot.byte_offset` is already workspace-absolute.
    ///
    /// Privatization (`PerCta`, `PerAxis`, or `Cta`-scoped `None`) is applied
    /// uniformly via 64-bit arithmetic; `PerAxis` fails closed if any enclosing
    /// parallel axis is unbound in [`LowerEnv`] and honors `start`, `step`, and
    /// `extra_axes` via [`ScratchPrivatizationMode::all_axes_byte_offset`].
    fn workspace_global_slot_base(
        &self,
        b: &B,
        slot: &GlobalSlot,
        scope: ValueReplicationScope,
        apply_arena_base: bool,
    ) -> Result<B::U64, String> {
        self.workspace_global_slot_base_memo(b, slot, scope, apply_arena_base, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn workspace_global_slot_base_memo(
        &self,
        b: &B,
        slot: &GlobalSlot,
        scope: ValueReplicationScope,
        apply_arena_base: bool,
        raw_buf_bases: Option<&mut HashMap<usize, B::U64>>,
        mut sym64_memo: Option<&mut HashMap<SymExpr, SimtVal64<B>>>,
        mut cta_id_memo: Option<&mut HashMap<[SymExpr; 3], B::U64>>,
    ) -> Result<B::U64, String> {
        let layout = self.launch_scratch.ok_or_else(|| {
            "LaunchScratchBinding missing when resolving GlobalSlot".to_string()
        })?;
        let workspace_ord = layout.workspace_buffer_ordinal.ok_or_else(|| {
            "LaunchScratchBinding missing workspace_buffer_ordinal for GlobalSlot".to_string()
        })?;
        let mut base = if let Some(cache) = raw_buf_bases {
            *cache
                .entry(workspace_ord)
                .or_insert_with(|| b.load_buf_base(workspace_ord))
        } else {
            b.load_buf_base(workspace_ord)
        };
        let arena_base = layout.global_arena_base();
        if apply_arena_base && !matches!(arena_base, SymExpr::Const(0)) {
            let arena_off = eval_sym_expr_u64_memo(
                b,
                &arena_base,
                self,
                sym64_memo.as_deref_mut(),
            )?;
            base = b.add_base_u64(base, arena_off);
        }
        if !matches!(slot.byte_offset, SymExpr::Const(0)) {
            let slot_off = eval_sym_expr_u64_memo(
                b,
                &slot.byte_offset,
                self,
                sym64_memo.as_deref_mut(),
            )?;
            base = b.add_base_u64(base, slot_off);
        }
        let get_cta_id = |grid: &[SymExpr; 3],
                          sym_memo: &mut Option<&mut HashMap<SymExpr, SimtVal64<B>>>,
                          cta_memo: &mut Option<&mut HashMap<[SymExpr; 3], B::U64>>|
         -> Result<B::U64, String> {
            if let Some(cache) = cta_memo.as_deref() {
                if let Some(&cached) = cache.get(grid) {
                    return Ok(cached);
                }
            }
            let id = eval_cta_linear_id_u64_memo(b, grid, self, sym_memo.as_deref_mut())?;
            if let Some(cache) = cta_memo.as_deref_mut() {
                cache.insert(grid.clone(), id);
            }
            Ok(id)
        };
        match &slot.privatization {
            ScratchPrivatizationMode::PerCta { grid } => {
                // When `Merge` is parallelized across `g = ctaid_z` (`grid = [KV, M, G]`),
                // cross-CTA split state (`m`, `l`, `acc`) is indexed by `(ctaid_x, ctaid_y, split=0)`
                // (never `ctaid_z = g`), and `lower_online_softmax_split_merge` strides across
                // splits explicitly via `s * slice_stride`.
                let merge_z0 = self.online_softmax_split().is_some_and(|sp| {
                    sp.role == seismic_schedule::OnlineSoftmaxSplitRole::Merge
                        && sp.decode_plan().is_some()
                        && [sp.m_tensor, sp.l_tensor, sp.acc_tensor].iter().any(|&t| {
                            layout
                                .intra_stage_slot_for_tensor(t)
                                .is_some_and(|s| s.byte_offset == slot.byte_offset)
                        })
                });
                let eff_grid = if merge_z0 {
                    [grid[0].clone(), grid[1].clone(), SymExpr::Const(1)]
                } else {
                    grid.clone()
                };
                let cta_id = get_cta_id(&eff_grid, &mut sym64_memo, &mut cta_id_memo)?;
                let slice_u64 = eval_sym_expr_u64_memo(
                    b,
                    &slot.slice_bytes,
                    self,
                    sym64_memo.as_deref_mut(),
                )?;
                let delta = mul_u64_exact(b, slice_u64, cta_id);
                base = b.add_base_u64(base, delta);
            }
            ScratchPrivatizationMode::PerAxis { .. } => {
                for ax in slot.privatization.enclosing_axes() {
                    if self.get_axis(ax.axis).is_none() {
                        return Err(format!(
                            "PerAxis privatized GlobalSlot requires bound axis {:?} in LowerEnv (launch {}, byte_offset={:?})",
                            ax.axis, layout.launch_idx, slot.byte_offset
                        ));
                    }
                }
                if let Some(delta_sym) = slot.privatization.all_axes_byte_offset(&slot.slice_bytes)
                {
                    if !matches!(delta_sym, SymExpr::Const(0)) {
                        let delta = eval_sym_expr_u64_memo(
                            b,
                            &delta_sym,
                            self,
                            sym64_memo.as_deref_mut(),
                        )?;
                        base = b.add_base_u64(base, delta);
                    }
                }
            }
            ScratchPrivatizationMode::None if scope == ValueReplicationScope::Cta => {
                match layout.cta_privatization() {
                    Some(([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)], _)) => {}
                    Some((grid, cta_stride)) => {
                        let cta_id = get_cta_id(grid, &mut sym64_memo, &mut cta_id_memo)?;
                        let stride_u64 = eval_sym_expr_u64_memo(
                            b,
                            cta_stride,
                            self,
                            sym64_memo.as_deref_mut(),
                        )?;
                        let delta = mul_u64_exact(b, stride_u64, cta_id);
                        base = b.add_base_u64(base, delta);
                    }
                    None => {
                        return Err(format!(
                            "LaunchScratchBinding launch {} missing cta_privatization for ValueReplicationScope::Cta GlobalSlot (byte_offset={:?})",
                            layout.effective_launch_idx(), slot.byte_offset
                        ));
                    }
                }
            }
            ScratchPrivatizationMode::None => {}
        }
        Ok(base)
    }

    /// Compute the exact 64-bit global base address for a [`DagScratchPlan`]
    /// [`GlobalSlot`] in `scratch_workspace`, adding 64-bit
    /// `cta_id * cta_stride_bytes` for [`ValueReplicationScope::Cta`] slots.
    pub fn dag_global_slot_base(
        &self,
        b: &B,
        slot: &GlobalSlot,
        scope: ValueReplicationScope,
    ) -> Result<B::U64, String> {
        let apply_arena_base =
            !matches!(slot.privatization, ScratchPrivatizationMode::PerAxis { .. });
        self.workspace_global_slot_base(b, slot, scope, apply_arena_base)
    }

    /// Load a tensor's 64-bit global base pointer at the current program point.
    ///
    /// When `tensor` is owned by [`LaunchScratchBinding`] with an explicit
    /// [`GlobalSlot`] (either inter-stage `val_placements` or intra-stage
    /// `intra_stage_slots`), derives its base directly from `LaunchScratchBinding`.
    ///
    /// Never caches across control-flow branches: caching a `load_buf_base`
    /// emitted inside an untaken `If` branch leaves an uninitialized register
    /// when a later dominating/sibling branch reads the same tensor.
    pub fn is_external_tensor(&self, tensor: TensorId) -> bool {
        if self.ctx.abi.slab_tensors.contains(&tensor)
            || self.ctx.abi.slab_rows_words.contains_key(&tensor)
            || self.ctx.abi.record_port_tensors.contains(&tensor)
        {
            return true;
        }
        if let Some(layout) = self.launch_scratch {
            if layout.intra_stage_shared_slot_for_tensor(tensor).is_some()
                || layout.placement_for_tensor(tensor).is_some()
            {
                return false;
            }
            if let Some(ws_ord) = layout.workspace_buffer_ordinal {
                if let Some(&ord) = self.ctx.abi.tensor_ordinals.get(&tensor) {
                    return ord != ws_ord;
                }
            }
        }
        false
    }

    pub(super) fn prequant_act_for(
        &self,
        src_tensor: TensorId,
        group_elems: u32,
    ) -> Option<seismic_schedule::CpuActPreQuantSpec> {
        self.state
            .borrow()
            .prequant_acts
            .iter()
            .find(|s| s.src_tensor == src_tensor && s.group_elems == group_elems)
            .cloned()
    }

    pub(super) fn set_cta_grid_strided_ordinal(
        &self,
        dim: seismic_schedule::GpuAxisDim,
        ord: Option<B::U64>,
    ) {
        let idx = match dim {
            seismic_schedule::GpuAxisDim::X => 0,
            seismic_schedule::GpuAxisDim::Y => 1,
            seismic_schedule::GpuAxisDim::Z => 2,
        };
        self.state.borrow_mut().cta_grid_strided_ordinals[idx] = ord;
    }

    pub(super) fn cta_grid_strided_ordinal(
        &self,
        dim: seismic_schedule::GpuAxisDim,
    ) -> Option<B::U64> {
        let idx = match dim {
            seismic_schedule::GpuAxisDim::X => 0,
            seismic_schedule::GpuAxisDim::Y => 1,
            seismic_schedule::GpuAxisDim::Z => 2,
        };
        self.state.borrow().cta_grid_strided_ordinals[idx]
    }

    pub fn buf_base(&self, b: &B, tensor: TensorId) -> Result<B::U64, String> {
        if let Some(&cached) = self.state.borrow().hoisted_buf_bases.get(&tensor) {
            return Ok(cached);
        }
        if !self.is_external_tensor(tensor) {
            if let Some(layout) = self.launch_scratch {
                if let Some(gslot) = layout.intra_stage_slot_for_tensor(tensor) {
                    return self.workspace_global_slot_base(
                        b,
                        &gslot,
                        ValueReplicationScope::Invocation,
                        false,
                    );
                }
                if let Some(alloc) = layout.placement_for_tensor(tensor) {
                    if let Some(gslot) = layout.external_slot_for_alloc(alloc) {
                        return self.workspace_global_slot_base(
                            b,
                            &gslot,
                            alloc.footprint.scope(),
                            true,
                        );
                    }
                }
            }
        }
        let mut base = b.load_buf_base(self.ctx.tensor_ordinal(tensor)?);
        if let Some(off) = self.ctx.abi.tensor_byte_offsets.get(&tensor) {
            if !matches!(off, SymExpr::Const(0)) {
                let off_u64 = eval_sym_expr_u64(b, off, self)?;
                base = b.add_base_u64(base, off_u64);
            }
        }
        Ok(base)
    }

    /// Hoist kernel-invariant tensor base addresses (buffer base + symbolic
    /// workspace byte offset + per-CTA privatization stride) into the entry
    /// basic block with `SymExpr` DAG memoization.
    ///
    /// Eliminates repeated 64-bit `eval_sym_expr_u64` and `div.u64` emission on
    /// every inner-loop Load/Store while preserving fail-closed semantics: any
    /// tensor whose base cannot be resolved in the entry block is left unhoisted
    /// so its use-site `buf_base` call still evaluates and fails closed if invalid.
    fn slot_is_prologue_invariant(
        layout: LaunchScratchBinding<'_>,
        slot: &GlobalSlot,
        scope: ValueReplicationScope,
        apply_arena_base: bool,
        ctx: &LoweringContext,
    ) -> bool {
        let arena_base = layout.global_arena_base();
        if apply_arena_base
            && !matches!(arena_base, SymExpr::Const(0))
            && !sym_is_prologue_invariant(&arena_base, ctx)
        {
            return false;
        }
        if !matches!(slot.byte_offset, SymExpr::Const(0))
            && !sym_is_prologue_invariant(&slot.byte_offset, ctx)
        {
            return false;
        }
        match &slot.privatization {
            ScratchPrivatizationMode::PerAxis { .. } => false,
            ScratchPrivatizationMode::PerCta { grid } => {
                sym_is_prologue_invariant(&slot.slice_bytes, ctx)
                    && grid.iter().all(|g| sym_is_prologue_invariant(g, ctx))
            }
            ScratchPrivatizationMode::None if scope == ValueReplicationScope::Cta => {
                match layout.cta_privatization() {
                    Some(([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)], _)) => true,
                    Some((grid, cta_stride)) => {
                        sym_is_prologue_invariant(cta_stride, ctx)
                            && grid.iter().all(|g| sym_is_prologue_invariant(g, ctx))
                    }
                    None => false,
                }
            }
            ScratchPrivatizationMode::None => true,
        }
    }

    /// Hoist prologue-invariant buffer base pointers to kernel entry (scope 0).
    ///
    /// Emits ONLY pure parameter/base-pointer arithmetic (ZERO global memory loads),
    /// so it is strictly legal inside `PdlPhase::PreWait` before `griddepcontrol.wait;`.
    pub(super) fn hoist_invariant_buf_bases(&self, b: &B, kernel: &ScheduledKernel) {
        {
            // Do NOT bind `cta_smem_budget_bytes` from `kernel.budget().smem_bytes`:
            // `ResourceBudget::smem_bytes` is the scheduler's planned/advisory SMEM
            // estimate (e.g. `EntryResourceEstimate` 512 B for `routed_route`), NOT
            // the device's hard per-CTA SMEM cap (`max_smem_bytes_per_cta`).
            // Real CTA SMEM caps are bound explicitly via `set_cta_smem_budget_bytes`
            // (falling back to `DEFAULT_CTA_SMEM_BUDGET_BYTES`, never self-capped),
            // and enforced per-target by the backend emitters.
            let mut st = self.state.borrow_mut();
            if st.kernel_local_layout.is_none() {
                if let Some(layout) = kernel.local_layout() {
                    st.kernel_local_layout =
                        Some((layout.clone(), kernel.derived_fences().to_vec()));
                }
            }
        }
        let ctx = self.ctx;
        let referenced = collect_kernel_referenced_tensors(kernel, ctx);
        let mut raw_buf_bases: HashMap<usize, B::U64> = HashMap::new();
        let mut sym64_memo: HashMap<SymExpr, SimtVal64<B>> = HashMap::new();
        let mut cta_id_memo: HashMap<[SymExpr; 3], B::U64> = HashMap::new();

        for tid in referenced {
            if ctx.abi.slab_tensors.contains(&tid)
                || ctx.abi.slab_rows_words.contains_key(&tid)
                || ctx.abi.record_port_tensors.contains(&tid)
            {
                continue;
            }
            if !self.is_external_tensor(tid) {
                if let Some(layout) = self.launch_scratch {
                    if let Some(alloc) = layout.placement_for_tensor(tid) {
                        if alloc.local_forwarding == Some(ScratchTier::Registers) {
                            continue;
                        }
                    }
                    // Pure CTA-local SMEM scratch tensor with no Global backing
                    // needs no hoisted Global base pointer.
                    if layout.intra_stage_shared_slot_for_tensor(tid).is_some()
                        && layout.intra_stage_slot_for_tensor(tid).is_none()
                    {
                        continue;
                    }
                    if let Some(gslot) = layout.intra_stage_slot_for_tensor(tid) {
                        if Self::slot_is_prologue_invariant(
                            layout,
                            &gslot,
                            ValueReplicationScope::Invocation,
                            false,
                            ctx,
                        ) {
                            if let Ok(base) = self.workspace_global_slot_base_memo(
                                b,
                                &gslot,
                                ValueReplicationScope::Invocation,
                                false,
                                Some(&mut raw_buf_bases),
                                Some(&mut sym64_memo),
                                Some(&mut cta_id_memo),
                            ) {
                                self.state.borrow_mut().hoisted_buf_bases.insert(tid, base);
                            }
                        }
                        continue;
                    }
                    if let Some(alloc) = layout.placement_for_tensor(tid) {
                        if let Some(gslot) = layout.external_slot_for_alloc(alloc) {
                            let scope = alloc.footprint.scope();
                            if Self::slot_is_prologue_invariant(layout, &gslot, scope, true, ctx) {
                                if let Ok(base) = self.workspace_global_slot_base_memo(
                                    b,
                                    &gslot,
                                    scope,
                                    true,
                                    Some(&mut raw_buf_bases),
                                    Some(&mut sym64_memo),
                                    Some(&mut cta_id_memo),
                                ) {
                                    self.state.borrow_mut().hoisted_buf_bases.insert(tid, base);
                                }
                            }
                            continue;
                        }
                    }
                }
            }
            let off_opt = ctx.abi.tensor_byte_offsets.get(&tid);
            if let Some(off) = off_opt {
                if !matches!(off, SymExpr::Const(0)) && !sym_is_prologue_invariant(off, ctx) {
                    continue;
                }
            }
            let Ok(ord) = ctx.tensor_ordinal(tid) else {
                continue;
            };
            let mut base = *raw_buf_bases
                .entry(ord)
                .or_insert_with(|| b.load_buf_base(ord));
            if let Some(off) = off_opt {
                if !matches!(off, SymExpr::Const(0)) {
                    let Ok(off_u64) =
                        eval_sym_expr_u64_memo(b, off, self, Some(&mut sym64_memo))
                    else {
                        continue;
                    };
                    base = b.add_base_u64(base, off_u64);
                }
            }
            self.state.borrow_mut().hoisted_buf_bases.insert(tid, base);
        }
    }

    /// Hoist prologue-invariant cross-launch SSA scalar inputs from Global
    /// workspace to kernel top-level (scope 0) so their loaded SSA/Pred values
    /// strictly dominate every nested branch/loop/unrolled scope in the kernel.
    ///
    /// MUST be called AFTER `b.pdl_wait()?` (`PdlPhase::PostWait`) because these
    /// global loads read values written by preceding launches (`producer_launch < eff_launch`).
    pub(super) fn hoist_cross_launch_ssa_scalars(&self, b: &B, kernel: &ScheduledKernel) {
        let Some(layout) = self.launch_scratch else {
            return;
        };
        let ctx = self.ctx;
        let mut raw_buf_bases: HashMap<usize, B::U64> = HashMap::new();
        let mut sym64_memo: HashMap<SymExpr, SimtVal64<B>> = HashMap::new();
        let mut cta_id_memo: HashMap<[SymExpr; 3], B::U64> = HashMap::new();
        let mut referenced_vals: HashSet<ValId> = HashSet::new();
        for node in &kernel.graph().nodes {
            match &node.kind {
                ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
                | ScheduledNodeKind::PartitionedReduce { stmts, .. } => {
                    for sid in stmts {
                        if let Some(stmt) = ctx.index.source_stmts().get(sid) {
                            seismic_loop_ir::collect_used_vals_in_stmt(stmt, &mut referenced_vals);
                        }
                    }
                }
                ScheduledNodeKind::ControlOrScalar { block } => {
                    for (_, stmt) in &block.stmts {
                        seismic_loop_ir::collect_used_vals_in_stmt(stmt, &mut referenced_vals);
                    }
                }
                ScheduledNodeKind::Contract { .. }
                | ScheduledNodeKind::ChunkedWy { .. }
                | ScheduledNodeKind::MatrixChunkedWy { .. }
                | ScheduledNodeKind::PreQuantizeActI8 { .. } => {}
            }
        }
        let eff_launch = layout.effective_launch_idx();
        let mut ext_ssa_vals: Vec<(ValId, &ValScratchAllocation)> = layout
            .dag_plan
            .into_iter()
            .flat_map(|p| p.allocations.iter())
            .filter_map(|(k, alloc)| match *k {
                ScratchValueKey::Ssa(vid)
                    if alloc.producer_launch < eff_launch
                        && alloc.external_slot.is_some()
                        && referenced_vals.contains(&vid) =>
                {
                    Some((vid, alloc))
                }
                _ => None,
            })
            .collect();
        ext_ssa_vals.sort_unstable_by_key(|(vid, _)| vid.0);
        for (vid, alloc) in ext_ssa_vals {
            if self.get_val(vid).is_some() {
                continue;
            }
            let Some(gslot) = layout.external_slot_for_alloc(alloc) else {
                continue;
            };
            let scope = alloc.footprint.scope();
            if !Self::slot_is_prologue_invariant(layout, &gslot, scope, true, ctx) {
                continue;
            }
            let dtype = self
                .ctx
                .index
                .val_dtypes
                .get(&vid)
                .copied()
                .unwrap_or(DType::F32);
            if let Ok(base) = self.workspace_global_slot_base_memo(
                b,
                &gslot,
                scope,
                true,
                Some(&mut raw_buf_bases),
                Some(&mut sym64_memo),
                Some(&mut cta_id_memo),
            ) {
                let loaded = load_global_typed(b, base, b.const_u32(0), dtype, None);
                self.insert_val(vid, loaded);
            }
        }
    }

    pub(super) fn resolve_val(&self, b: &B, vid: ValId) -> Result<TypedVal<B>, String> {
        if let Some(v) = self.get_val(vid) {
            return Ok(v);
        }
        if let Some(layout) = self.launch_scratch {
            if let Some(alloc) = layout.placement_for_val(vid) {
                let dtype = self.ctx.index.val_dtypes.get(&vid).copied().unwrap_or(DType::F32);
                if layout.effective_launch_idx() == alloc.producer_launch
                    && alloc.local_forwarding == Some(ScratchTier::Shared)
                {
                    if let Some(slot) = alloc.shared_slot {
                        let addr = self.dag_shared_slot_addr(
                            b,
                            layout.scratch_smem_bytes(),
                            slot.byte_offset,
                            b.const_u32(0),
                        );
                        let loaded = load_shared_typed(b, addr, dtype, None)?;
                        self.insert_val(vid, loaded);
                        return Ok(loaded);
                    }
                }
                if let Some(gslot) = layout.external_slot_for_alloc(alloc) {
                    let base = self.dag_global_slot_base(b, &gslot, alloc.footprint.scope())?;
                    let loaded = load_global_typed(b, base, b.const_u32(0), dtype, None);
                    self.insert_val(vid, loaded);
                    return Ok(loaded);
                }
            }
        }
        if !self.ctx.abi.param_words.contains_key(&vid) {
            if let Some(def_stmt) = self.ctx.index.val_defs.get(&vid) {
                lower_stmt(b, def_stmt, self)?;
                if let Some(v) = self.get_val(vid) {
                    return Ok(v);
                }
            } else if let Some(def_stmt @ Stmt::Load { tensor, .. }) =
                self.ctx.index.scratch_load_defs.get(&vid)
            {
                if self.state.borrow().read_only_scratch_tensors.contains(tensor) {
                    lower_stmt(b, def_stmt, self)?;
                    if let Some(v) = self.get_val(vid) {
                        return Ok(v);
                    }
                }
            }
        }
        let &w = self.ctx.abi.param_words.get(&vid).ok_or_else(|| {
            format!("missing scalar ABI parameter word for {vid:?} in LoweringContext::param_words")
        })?;
        let val = match self.ctx.index.val_dtypes.get(&vid).copied() {
            Some(DType::F32) => TypedVal::F32(b.load_param_f32(w)),
            Some(DType::U64) => TypedVal::U64(b.load_param_u64(w)),
            Some(DType::I32) => TypedVal::I32(b.load_param_u32(w)),
            Some(DType::Bool) => {
                let raw = b.load_param_u32(w);
                TypedVal::Pred(b.cmp_u32(SimtCmp::Ne, raw, b.const_u32(0)))
            }
            Some(DType::F16) => TypedVal::F16(b.cvt_f32_to_f16(b.load_param_f32(w))),
            Some(DType::BF16) => TypedVal::BF16(b.cvt_f32_to_bf16(b.load_param_f32(w))),
            Some(DType::U32) | None => TypedVal::U32(b.load_param_u32(w)),
        };
        self.insert_val(vid, val);
        Ok(val)
    }

    pub(super) fn resolve_val_u32(&self, b: &B, vid: ValId) -> Result<B::U32, String> {
        let resolved = self.resolve_val(b, vid)?;
        match resolved {
            TypedVal::U32(v) | TypedVal::I32(v) => Ok(v),
            TypedVal::U64(v) => Ok(b.cvt_u64_to_u32(v)),
            TypedVal::F32(v) => Ok(b.bitcast_f32_to_u32(v)),
            TypedVal::Pred(p) => Ok(pred_to_u32(b, p)),
            other => Err(format!("expected U32 for {vid:?}, found {other:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operand_staging_requires_collective_release_before_aliasing_epilogue() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::DirectLaunchAbi;
        use seismic_schedule::scratch::{
            DerivedFence, DerivedFenceScope, LaunchLocalSmemLayout, LocalTempAllocation, ParticipantKind,
        };
        let slot = |id: &str, byte_offset, byte_len| LocalTempAllocation {
            id: id.into(), byte_offset, byte_len, align_bytes: 16,
            participant: ParticipantKind::CrossLaneCollective,
        };
        let layout = LaunchLocalSmemLayout {
            total_smem_bytes: 64,
            allocations: vec![slot("a", 0, 32), slot("b", 32, 32), slot("out", 0, 64)],
        };
        for scope in [DerivedFenceScope::Subgroup, DerivedFenceScope::Threadgroup] {
            let ptx = PtxEmitter::new(PtxArch::Sm120, "handoff", DirectLaunchAbi::new(1, 0));
            let mut storage = crate::PlannedSmemArena::allocate_storage(&ptx, &layout, &[DerivedFence {
                after_phase: 1, before_phase: 2, scope, reason: String::new(),
            }]).unwrap();
            storage.slot_address(&ptx, "a").unwrap();
            storage.slot_address(&ptx, "b").unwrap();
            assert!(storage.slot_address(&ptx, "out").is_err());
            assert!(storage.finish_staging(&ptx, &["a"], "out", (1, 2), true).is_err());
            let result = storage.finish_staging(&ptx, &["a", "b"], "out", (1, 2), true);
            if scope == DerivedFenceScope::Threadgroup {
                result.unwrap();
                storage.slot_address(&ptx, "out").unwrap();
                assert!(storage.slot_address(&ptx, "a").is_err());
                assert_eq!(ptx.finish().matches("bar.sync ").count(), 1);
            } else {
                assert!(result.is_err());
                assert!(storage.slot_address(&ptx, "out").is_err());
            }
        }
    }

    #[test]
    fn dedicated_lowering_retains_prologue_storage_and_claims() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::{DirectLaunchAbi, PlannedSmemEmitter};
        use seismic_schedule::scratch::{LaunchLocalSmemLayout, LocalTempAllocation, ParticipantKind};
        let allocation = |id: &str, byte_offset| LocalTempAllocation {
            id: id.into(),
            byte_offset,
            byte_len: 32,
            align_bytes: 16,
            participant: ParticipantKind::CrossLaneCollective,
        };
        let ctx = LoweringContext::default();
        let ptx = PtxEmitter::new(PtxArch::Sm120, "dedicated", DirectLaunchAbi::new(1, 0));
        let env = LowerEnv::<PtxEmitter>::new(&ctx)
            .with_cta_smem_budget_bytes(64)
            .with_kernel_local_layout(LaunchLocalSmemLayout {
                total_smem_bytes: 64,
                allocations: vec![allocation("dag_scratch_smem", 32), allocation("tile", 0)],
            }, vec![]);
        env.try_dag_scratch_smem_base(&ptx, 32).unwrap();
        let mut arena = env.take_kernel_local_arena(&ptx).unwrap();
        assert!(arena.take_slot_by_id("dag_scratch_smem").is_err());
        arena.take_slot_by_id("tile").unwrap();
        assert_eq!(env.allocated_smem_bytes(), 64);
        assert!(env.take_kernel_local_arena(&ptx).is_err());
        assert!(env.checkout_cta_smem_slots(&ptx, "late", &[("tile", 16, 32)]).is_err());
        drop(arena);
        assert_eq!(ptx.finish().matches(".shared .align").count(), 1);
    }

    /// Astra `m4jhan`: when a `LaunchLocalSmemLayout` is bound on `LowerEnv`,
    /// a single renamed slot (0-match), multi-slot 0-match, partial match, or
    /// any slot request against a bound empty layout MUST fail closed and NEVER
    /// fall through to re-solving against remaining hardware SMEM cap.
    #[test]
    fn mzja96_m4jhan_renamed_slot_against_bound_local_layout_fails_closed() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::DirectLaunchAbi;
        use seismic_schedule::scratch::{
            LaunchLocalSmemLayout, LocalTempAllocation, ParticipantKind,
        };

        let bound_layout = LaunchLocalSmemLayout {
            total_smem_bytes: 512,
            allocations: vec![
                LocalTempAllocation {
                    id: "tile_a".to_string(),
                    byte_offset: 0,
                    byte_len: 256,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
                LocalTempAllocation {
                    id: "tile_b".to_string(),
                    byte_offset: 256,
                    byte_len: 256,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                },
            ],
        };

        // 1. Single renamed slot (0-match) must fail closed without allocating.
        let ctx = LoweringContext::default();
        let env = LowerEnv::<PtxEmitter>::new(&ctx)
            .with_cta_smem_budget_bytes(4096)
            .with_kernel_local_layout(bound_layout.clone(), vec![]);
        let ptx = PtxEmitter::new(PtxArch::Sm120, "m4jhan_single_renamed", DirectLaunchAbi::new(1, 0));
        let err = env
            .checkout_cta_smem_slots(&ptx, "m4jhan_test", &[("tile_a_renamed", 16, 256)])
            .expect_err("single renamed slot against bound LaunchLocalSmemLayout must fail closed");
        assert!(
            err.contains("tile_a_renamed")
                && err.contains("tile_a")
                && err.contains("tile_b"),
            "error must name missing and available slots; got: {err}"
        );
        assert_eq!(
            env.allocated_smem_bytes(),
            0,
            "0-match against bound layout must not fall through to re-solve/allocate SMEM"
        );

        // 2. Multi-slot 0-match must also fail closed without allocating.
        let err_multi = env
            .checkout_cta_smem_slots(
                &ptx,
                "m4jhan_test_multi",
                &[("ghost_a", 16, 64), ("ghost_b", 16, 64)],
            )
            .expect_err("multi-slot 0-match against bound layout must fail closed");
        assert!(
            err_multi.contains("ghost_a")
                && err_multi.contains("ghost_b")
                && err_multi.contains("tile_a")
                && err_multi.contains("tile_b"),
            "error must name all missing and available slots; got: {err_multi}"
        );
        assert_eq!(env.allocated_smem_bytes(), 0);

        // 3. Partial match still fails closed without allocating.
        let err_partial = env
            .checkout_cta_smem_slots(
                &ptx,
                "m4jhan_test_partial",
                &[("tile_a", 16, 256), ("tile_b_renamed", 16, 256)],
            )
            .expect_err("partial match against bound layout must fail closed");
        assert!(
            err_partial.contains("tile_b_renamed")
                && err_partial.contains("tile_a")
                && err_partial.contains("tile_b"),
            "error must name missing and available slots; got: {err_partial}"
        );
        assert_eq!(env.allocated_smem_bytes(), 0);

        // 4. Bound empty layout (0-SMEM kernel) must also fail closed on any SMEM request.
        let empty_env = LowerEnv::<PtxEmitter>::new(&ctx)
            .with_cta_smem_budget_bytes(4096)
            .with_kernel_local_layout(
                LaunchLocalSmemLayout {
                    total_smem_bytes: 0,
                    allocations: Vec::new(),
                },
                vec![],
            );
        let err_empty = empty_env
            .checkout_cta_smem_slots(&ptx, "m4jhan_empty_layout", &[("unexpected_slot", 16, 64)])
            .expect_err("SMEM request against bound empty LaunchLocalSmemLayout must fail closed");
        assert!(
            err_empty.contains("unexpected_slot") && err_empty.contains("[]"),
            "error must name missing slot and empty available list; got: {err_empty}"
        );
        assert_eq!(empty_env.allocated_smem_bytes(), 0);
    }
}

