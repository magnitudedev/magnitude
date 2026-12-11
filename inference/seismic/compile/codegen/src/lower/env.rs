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
    CoeffSemantics, ExecutableOperandRecipe, MmaElem, MmaSpec, NarrowCode, NibbleOrder,
    OperandFormat, OperandView, PackedFloat, PhysicalAddressPlan, ResidentCodeOrder,
    ResidentRowGeometry, ResidentScaleOrder, ScaleLayout,
};
#[allow(unused_imports)]
use seismic_schedule::{
    AxisBinding, CtaSwizzlePolicy, DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot,
    GpuAxisDim, IntraStageSharedAllocation, LaunchWorkspaceLayoutSpec,
    LinearRecurrenceFactorization, MultiRowWarpMapping, OnlineSoftmaxSplitSpec, PartialMergeSpec,
    ProtocolNode,
    RootExecutionMode, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind,
    ScratchPrivatizationMode, ScratchTier, ScratchValueKey, SharedSlot, TensorScratchAllocation,
    TileAsyncLoadKind, TilePipelineSpec, ValueReplicationScope, ValueResidency, WarpRoleSplit,
};

#[allow(unused_imports)]
use crate::{
    AtomicRmw, KernelMeta, MemScope, MmaFragRole, MmaOperand, MmaScaleOperand, PdlPolicy,
    SimtBuilder, SimtCmp,
};

#[allow(unused_imports)]
use super::*;

/// Executable per-launch scratch placement for a single intermediate
/// [`ScratchValueKey`] (SSA [`ValId`] or unbound [`TensorId`]), derived directly
/// from [`DagScratchPlan`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LaunchValPlacement {
    pub key: ScratchValueKey,
    /// Explicitly linked [`TensorId`] (either `key` itself when
    /// `ScratchValueKey::Tensor(tid)` or from [`DagScratchPlan::val_tensors`]).
    /// Never conflated with `ValId.0`.
    pub tensor: Option<TensorId>,
    /// Producer launch index in [`DagScratchPlan`].
    pub producer_launch: usize,
    /// On-chip local forwarding tier (`Registers` or `Shared`) for intra-group
    /// consumers in `producer_launch`.
    pub local_forwarding: Option<ScratchTier>,
    /// Exact CTA-local SMEM slot when `local_forwarding == Some(ScratchTier::Shared)`.
    pub shared_slot: Option<SharedSlot>,
    /// Exact static global workspace slot in `scratch_workspace` when published
    /// externally or spilled to `Global` (`None` for dynamic-extent tensors
    /// placed in the symbolic workspace tail).
    pub external_slot: Option<GlobalSlot>,
    /// Replication scope (`Lane`, `Cta`, or `Invocation`).
    pub scope: ValueReplicationScope,
}

/// Intra-stage `TensorRole::Scratch` CTA-local shared-memory placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct IntraStageSharedPlacement {
    pub slot: SharedSlot,
    /// When `true`, stores also write through to the Global `intra_stage_slots`
    /// entry so downstream launches can read it, while intra-launch loads read
    /// from SMEM directly.
    pub write_through_global: bool,
    pub cta_direct_prefix_dims: usize,
}

/// Complete executable scratch placement for one scheduled kernel launch,
/// derived directly from [`DagScratchPlan`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LaunchScratchLayout {
    pub launch_idx: usize,
    /// Required MMA / tile staging SMEM bytes reserved for this launch
    /// (`DagScratchPlan::launch_staging_smem_bytes[launch_idx]`).
    pub staging_smem_bytes: u32,
    /// Peak packed CTA shared scratch bytes for this launch
    /// (`DagScratchPlan::launch_smem_bytes[launch_idx]`).
    pub scratch_smem_bytes: u32,
    /// Bound ABI buffer ordinal of `scratch_workspace`, when allocated.
    pub workspace_buffer_ordinal: Option<usize>,
    /// Symbolic byte base of this plan's global scratch arena within
    /// `scratch_workspace` (`Const(0)` when constant offsets were folded into
    /// each `external_slot.byte_offset`).
    pub global_arena_base: SymExpr,
    /// Per-CTA privatization `(grid, cta_stride_bytes)` for
    /// [`ValueReplicationScope::Cta`] global slots in this launch, applied via
    /// 64-bit `mul_wide_u32(cta_id, cta_stride_bytes)` + `add_base_u64`.
    pub cta_privatization: Option<([SymExpr; 3], SymExpr)>,
    /// Explicit per-[`ScratchValueKey`] placements derived from
    /// [`DagScratchPlan::allocations`].
    pub val_placements: HashMap<ScratchValueKey, LaunchValPlacement>,
    /// Explicit `TensorId -> ScratchValueKey` mapping for values active in
    /// `launch_idx`, keeping SSA and tensor namespaces distinct.
    pub tensor_to_key: HashMap<TensorId, ScratchValueKey>,
    /// Intra-stage `TensorRole::Scratch` placements owned by
    /// [`ProgramScratchWorkspacePlan::intra_stage_allocations`] (workspace-absolute
    /// byte offsets + full [`ScratchPrivatizationMode`] including `PerCta` and
    /// multi-axis/strided `PerAxis`).
    pub intra_stage_slots: HashMap<TensorId, GlobalSlot>,
    /// Intra-stage `TensorRole::Scratch` placements promoted to CTA-local SMEM
    /// (`dag_scratch_smem`) for this launch.
    #[serde(default)]
    pub intra_stage_shared_slots: HashMap<TensorId, IntraStageSharedPlacement>,
}

impl Default for LaunchScratchLayout {
    fn default() -> Self {
        Self {
            launch_idx: 0,
            staging_smem_bytes: 0,
            scratch_smem_bytes: 0,
            workspace_buffer_ordinal: None,
            global_arena_base: SymExpr::Const(0),
            cta_privatization: None,
            val_placements: HashMap::new(),
            tensor_to_key: HashMap::new(),
            intra_stage_slots: HashMap::new(),
            intra_stage_shared_slots: HashMap::new(),
        }
    }
}

impl LaunchScratchLayout {
    /// Build an executable [`LaunchScratchLayout`] for `launch_idx` directly
    /// from a verified [`DagScratchPlan`].
    ///
    /// Fails closed if two distinct active keys in `launch_idx` map to the
    /// same `TensorId` with conflicting scratch placements.
    pub fn from_dag_scratch_plan(
        plan: &DagScratchPlan,
        launch_idx: usize,
        workspace_buffer_ordinal: Option<usize>,
        global_arena_base: SymExpr,
        cta_privatization: Option<([SymExpr; 3], SymExpr)>,
    ) -> Result<Self, String> {
        Self::from_dag_scratch_plan_with_offsets(
            plan,
            launch_idx,
            workspace_buffer_ordinal,
            global_arena_base,
            cta_privatization,
            &HashMap::new(),
        )
    }

    /// Build an executable [`LaunchScratchLayout`] directly from a verified
    /// [`DagScratchPlan`] and its [`LaunchWorkspaceLayoutSpec`], honoring any
    /// repacked `slot_byte_offsets` produced after `PerAxis` promotion.
    pub fn from_workspace_spec(
        plan: &DagScratchPlan,
        spec: &LaunchWorkspaceLayoutSpec,
        workspace_buffer_ordinal: Option<usize>,
    ) -> Result<Self, String> {
        Self::from_dag_scratch_plan_with_offsets(
            plan,
            spec.local_launch_idx,
            workspace_buffer_ordinal,
            spec.global_arena_base.clone(),
            spec.cta_privatization.clone(),
            &spec.slot_byte_offsets,
        )
    }

    fn from_dag_scratch_plan_with_offsets(
        plan: &DagScratchPlan,
        launch_idx: usize,
        workspace_buffer_ordinal: Option<usize>,
        global_arena_base: SymExpr,
        cta_privatization: Option<([SymExpr; 3], SymExpr)>,
        slot_byte_offsets: &HashMap<ScratchValueKey, SymExpr>,
    ) -> Result<Self, String> {
        let mut val_placements = HashMap::with_capacity(plan.allocations.len());
        let mut tensor_to_key: HashMap<TensorId, ScratchValueKey> = HashMap::new();
        let boundary = plan.boundary(launch_idx);

        let (const_base_offset, symbolic_arena_base) = match global_arena_base {
            SymExpr::Const(c) if c >= 0 => (c as u64, SymExpr::Const(0)),
            SymExpr::Const(c) => {
                return Err(format!(
                    "LaunchScratchLayout launch {launch_idx} has negative global_arena_base ({c})"
                ));
            }
            sym => (0u64, sym),
        };

        let mut sorted_keys: Vec<ScratchValueKey> = plan.allocations.keys().copied().collect();
        sorted_keys.sort_unstable();

        for key in sorted_keys {
            let alloc = &plan.allocations[&key];
            let tensor = plan.tensor_for_key(key);
            let external_slot = alloc.external_slot.as_ref().and_then(|g| {
                g.is_non_empty().then(|| {
                    let repacked = slot_byte_offsets
                        .get(&key)
                        .map_or_else(|| g.clone(), |off| g.with_byte_offset(off.clone()));
                    repacked.with_const_base(const_base_offset)
                })
            });
            let placement = LaunchValPlacement {
                key,
                tensor,
                producer_launch: alloc.producer_launch,
                local_forwarding: alloc.local_forwarding,
                shared_slot: alloc.shared_slot,
                external_slot,
                scope: alloc.footprint.scope(),
            };
            val_placements.insert(key, placement);

            if let Some(tid) = tensor {
                let active_in_launch = alloc.producer_launch == launch_idx
                    || boundary.is_none()
                    || boundary.is_some_and(|b| {
                        b.live_ins.contains(&key)
                            || b.live_outs.contains(&key)
                            || b.internal_vals.contains(&key)
                    });
                if active_in_launch {
                    if let Some(&prev_key_id) = tensor_to_key.get(&tid) {
                        let prev = &val_placements[&prev_key_id];
                        let cur = &val_placements[&key];
                        let prev_sig = (
                            prev.producer_launch == launch_idx,
                            if prev.producer_launch == launch_idx {
                                prev.local_forwarding
                            } else {
                                None
                            },
                            if prev.producer_launch == launch_idx {
                                prev.shared_slot
                            } else {
                                None
                            },
                            &prev.external_slot,
                            prev.scope,
                        );
                        let cur_sig = (
                            cur.producer_launch == launch_idx,
                            if cur.producer_launch == launch_idx {
                                cur.local_forwarding
                            } else {
                                None
                            },
                            if cur.producer_launch == launch_idx {
                                cur.shared_slot
                            } else {
                                None
                            },
                            &cur.external_slot,
                            cur.scope,
                        );
                        if prev_sig != cur_sig {
                            return Err(format!(
                                "conflicting DagScratchPlan placements for {tid:?} in launch {launch_idx}: {prev_key_id:?} ({prev_sig:?}) vs {key:?} ({cur_sig:?})"
                            ));
                        }
                    } else {
                        tensor_to_key.insert(tid, key);
                    }
                }
            }
        }

        Ok(Self {
            launch_idx,
            staging_smem_bytes: plan.staging_smem_bytes(launch_idx),
            scratch_smem_bytes: plan.scratch_smem_bytes(launch_idx),
            workspace_buffer_ordinal,
            global_arena_base: symbolic_arena_base,
            cta_privatization,
            val_placements,
            tensor_to_key,
            intra_stage_slots: HashMap::new(),
            intra_stage_shared_slots: HashMap::new(),
        })
    }

    /// Construct a [`LaunchScratchLayout`] for a launch that has no
    /// [`DagScratchPlan`] entries but still owns intra-stage scratch workspace
    /// allocations.
    pub fn for_intra_stage_only(
        launch_idx: usize,
        workspace_buffer_ordinal: Option<usize>,
        allocs: &[TensorScratchAllocation],
    ) -> Self {
        Self {
            launch_idx,
            workspace_buffer_ordinal,
            ..Self::default()
        }
        .with_intra_stage_allocations(allocs)
    }

    /// Attach intra-stage scratch allocations from
    /// [`ProgramScratchWorkspacePlan::intra_stage_allocations`] so
    /// [`LaunchScratchLayout`] is the single owner of both inter-stage and
    /// intra-stage scratch placements and privatization.
    pub fn with_intra_stage_allocations(mut self, allocs: &[TensorScratchAllocation]) -> Self {
        for alloc in allocs {
            let slot = GlobalSlot::symbolic_slot(
                alloc.byte_offset.clone(),
                alloc.slice_bytes.clone(),
                alloc.slice_bytes.clone(),
                alloc.privatization.clone(),
            );
            self.intra_stage_slots.insert(alloc.tensor, slot.clone());
            // When `plan_program_scratch_workspace` promotes a cross-launch or
            // non-CTA-only `DagScratchPlan` scratch tensor to logical-coordinate
            // `PerAxis` privatization, keep any matching `val_placements`
            // `external_slot` in sync so every lowering path (`buf_base`,
            // `dag_global_slot_base`, `hoist_invariant_buf_bases`,
            // `tensor_base_aligned_16b`, `Stmt::Store` / `Stmt::Load`) uses the
            // exact workspace-absolute `PerAxis` slot.
            for placement in self.val_placements.values_mut() {
                if placement.tensor == Some(alloc.tensor) && placement.external_slot.is_some() {
                    placement.external_slot = Some(slot.clone());
                }
            }
        }
        self
    }

    /// Attach CTA-local intra-stage SMEM placements for `launch_idx` from
    /// [`ProgramScratchWorkspacePlan::intra_stage_shared_allocations`].
    pub fn with_intra_stage_shared_allocations(
        mut self,
        launch_idx: usize,
        allocs: &[IntraStageSharedAllocation],
    ) -> Self {
        for alloc in allocs {
            if alloc.launch_idx != launch_idx {
                continue;
            }
            self.intra_stage_shared_slots.insert(
                alloc.tensor,
                IntraStageSharedPlacement {
                    slot: alloc.shared_slot,
                    write_through_global: alloc.write_through_global,
                    cta_direct_prefix_dims: alloc.cta_direct_prefix_dims,
                },
            );
            let end = alloc
                .shared_slot
                .byte_offset
                .saturating_add(alloc.shared_slot.byte_len);
            let aligned_end = (end + 15) & !15;
            self.scratch_smem_bytes = self.scratch_smem_bytes.max(aligned_end);
        }
        self
    }

    pub fn placement_for_val(&self, val: ValId) -> Option<&LaunchValPlacement> {
        self.val_placements.get(&ScratchValueKey::Ssa(val))
    }

    pub fn placement_for_tensor(&self, tid: TensorId) -> Option<&LaunchValPlacement> {
        self.tensor_to_key
            .get(&tid)
            .and_then(|key| self.val_placements.get(key))
            .or_else(|| self.val_placements.get(&ScratchValueKey::Tensor(tid)))
    }

    pub fn intra_stage_slot_for_tensor(&self, tid: TensorId) -> Option<&GlobalSlot> {
        self.intra_stage_slots.get(&tid)
    }

    pub fn intra_stage_shared_slot_for_tensor(
        &self,
        tid: TensorId,
    ) -> Option<IntraStageSharedPlacement> {
        self.intra_stage_shared_slots.get(&tid).copied()
    }

    pub fn has_shared_scratch(&self) -> bool {
        self.scratch_smem_bytes > 0 || !self.intra_stage_shared_slots.is_empty()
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
    /// (`QuantizeSubblockI8` + `dp4a_s32`) is admitted under `admit`.
    /// Never admitted under `AdmitContract::Exact` or `WideF32`.
    pub fn admits_i8_activation_quant(self, admit: seismic_loop_ir::AdmitContract) -> bool {
        admit != seismic_loop_ir::AdmitContract::Exact && matches!(self, Self::QuantizedActI8)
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
/// lookup and hashed directly into `FourLayerCacheKey`.
///
/// Single owner of precision contract (`precision`), transitional `admit`
/// projection, and quantized sub-group accumulation admission
/// (`quant_accum_admission`) — zero `Option` drift inside codegen and zero
/// duplicate `exact_mode` flags.
#[derive(Clone, Debug, PartialEq)]
pub struct LoweringPolicy {
    /// Single-owner precision contract from `seismic-lang::precision`.
    pub precision: seismic_lang::precision::PrecisionContract,
    /// Transitional 2-state projection of `precision` (`Exact` vs `Standard`).
    /// Always kept synchronized with `precision` by [`Self::resolve_for_target`]
    /// and [`Self::resolve_for_precision`].
    pub admit: seismic_loop_ir::AdmitContract,
    /// Resolved accumulator precision / activation range admission policy
    /// for quantized sub-group dot products (defaults to `WideF32`).
    pub quant_accum_admission: QuantAccumulationAdmission,
    /// Whether `quant_accum_admission` was explicitly chosen by the caller
    /// (so [`Self::resolve_for_target`] preserves an explicit `WideF32` instead
    /// of overriding it with CPU `Standard` `QuantizedActI8`).
    pub quant_accum_explicit: bool,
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
            admit: seismic_loop_ir::AdmitContract::Standard,
            quant_accum_admission: QuantAccumulationAdmission::WideF32,
            quant_accum_explicit: false,
            pdl_policy: PdlPolicy::default(),
            prefill_head_dim: None,
            use_tma_warp_spec: false,
            persistent_sm_count: None,
            supports_in_dispatch_host_poll: false,
        }
    }
}

impl LoweringPolicy {
    /// Attach an explicit [`PrecisionContract`](seismic_lang::precision::PrecisionContract),
    /// keeping `admit` synchronized by construction.
    pub fn with_precision(
        mut self,
        precision: seismic_lang::precision::PrecisionContract,
    ) -> Self {
        self.admit = seismic_loop_ir::AdmitContract::from(&precision);
        if precision.is_exact() {
            self.quant_accum_admission = QuantAccumulationAdmission::WideF32;
        }
        self.precision = precision;
        self
    }

    /// Explicitly override `quant_accum_admission`, preventing
    /// [`Self::resolve_for_target`] from replacing an explicit `WideF32` with a
    /// backend default.
    pub fn with_quant_accum_admission(
        mut self,
        admission: QuantAccumulationAdmission,
    ) -> Self {
        self.quant_accum_admission = admission;
        self.quant_accum_explicit = true;
        self
    }

    /// Resolve the final immutable [`LoweringPolicy`] for
    /// `(precision, backend, supports_in_dispatch_host_poll)` BEFORE compile
    /// cache lookup so cache key hashing and codegen consume the exact same
    /// resolved policy with zero post-keying mutation.
    pub fn resolve_for_precision(
        mut self,
        precision: seismic_lang::precision::PrecisionContract,
        backend: seismic_operand::BackendTarget,
        supports_in_dispatch_host_poll: bool,
    ) -> Self {
        let admit = seismic_loop_ir::AdmitContract::from(&precision);
        self.precision = precision;
        self.resolve_for_target(admit, backend, supports_in_dispatch_host_poll)
    }

    /// Resolve the final immutable [`LoweringPolicy`] for `(admit, backend, supports_in_dispatch_host_poll)`
    /// BEFORE compile cache lookup so cache key hashing and codegen consume the
    /// exact same resolved policy with zero post-keying mutation.
    pub fn resolve_for_target(
        mut self,
        admit: seismic_loop_ir::AdmitContract,
        _backend: seismic_operand::BackendTarget,
        supports_in_dispatch_host_poll: bool,
    ) -> Self {
        if admit == seismic_loop_ir::AdmitContract::Exact {
            self.precision = seismic_lang::precision::PrecisionContract::Exact;
        }
        let effective_admit = if self.precision.is_exact() {
            seismic_loop_ir::AdmitContract::Exact
        } else {
            admit
        };
        self.admit = effective_admit;
        self.supports_in_dispatch_host_poll = supports_in_dispatch_host_poll;
        self.quant_accum_admission = match effective_admit {
            seismic_loop_ir::AdmitContract::Exact => {
                QuantAccumulationAdmission::WideF32
            }
            seismic_loop_ir::AdmitContract::Standard => {
                if self.quant_accum_explicit {
                    if !self.precision.allows_i8_activation_quant()
                        && matches!(
                            self.quant_accum_admission,
                            QuantAccumulationAdmission::QuantizedActI8
                        )
                    {
                        QuantAccumulationAdmission::WideF32
                    } else {
                        self.quant_accum_admission
                    }
                } else if self.precision.allows_i8_activation_quant() {
                    QuantAccumulationAdmission::QuantizedActI8
                } else {
                    self.quant_accum_admission
                }
            }
        };
        self.quant_accum_explicit = true;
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
    /// Executable per-launch scratch placement derived directly from
    /// [`DagScratchPlan`] and [`ProgramScratchWorkspacePlan`].
    pub launch_scratch: Option<LaunchScratchLayout>,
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
    /// Derive the exact [`crate::DirectLaunchAbi`] (`buffer_count`, `word_count`)
    /// required by this ABI layout from its bound tensor ordinals, optional
    /// scratch workspace buffer ordinal, and scalar parameter word indices.
    pub fn direct_launch_abi(&self) -> crate::DirectLaunchAbi {
        let buffer_count = self
            .tensor_ordinals
            .values()
            .copied()
            .chain(
                self.launch_scratch
                    .as_ref()
                    .and_then(|s| s.workspace_buffer_ordinal),
            )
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
/// Never passed in by the runtime or hashed in `FourLayerCacheKey`.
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
    /// Enclosing top-level `Stmt::If` path guards `(cond, expected_bool)` for each
    /// `StmtId` and `WorkDomainId`.
    stmt_if_guards: HashMap<StmtId, Vec<(PureExpr, bool)>>,
    domain_if_guards: HashMap<WorkDomainId, Vec<(PureExpr, bool)>>,
    axis_bounds: HashMap<AxisId, (SymExpr, SymExpr)>,
    stmt_parallel_axes: HashMap<StmtId, Vec<AxisId>>,
    source_stmts: HashMap<StmtId, Stmt>,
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
        index_block_stmts(
            &program.body,
            &input_tensors,
            &mut idx.source_stmts,
            &mut idx.val_dtypes,
            &mut idx.val_defs,
            &mut idx.stmt_if_guards,
            &mut idx.domain_if_guards,
            &mut idx.axis_bounds,
            &mut idx.stmt_parallel_axes,
            &[],
            &[],
            false,
            false,
        );
        for decl in &program.tensors {
            idx.tensor_storages.insert(decl.id, decl.view.storage);
            idx.tensor_access.insert(decl.id, decl.view.access);
            idx.tensor_roles.insert(decl.id, decl.role);
        }
        idx
    }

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
        self.policy.admit = program.admit;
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

    /// Attach an executable per-launch [`LaunchScratchLayout`] derived from
    /// [`DagScratchPlan`].
    pub fn with_launch_scratch(mut self, layout: LaunchScratchLayout) -> Self {
        self.abi.launch_scratch = Some(layout);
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

pub(super) struct LowerEnvState<B: SimtBuilder> {
    pub(super) vals: HashMap<ValId, TypedVal<B>>,
    pub(super) multi_row_vals: HashMap<ValId, Vec<B::F32>>,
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
    pub(super) shared_bases: HashMap<u32, B::U32>,
    pub(super) hoisted_buf_bases: HashMap<TensorId, B::U64>,
    pub(super) slab_row_cache: HashMap<(TensorId, SlabRowKey), (B::U64, B::U32)>,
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
}

/// Lowering environment mapping IR IDs to [`SimtBuilder`] registers.
///
/// Uses interior mutability so structured control-flow closures (`if_else`,
/// `while_loop`) share one environment cleanly.
pub struct LowerEnv<'c, B: SimtBuilder> {
    pub ctx: &'c LoweringContext,
    pub launch_scratch: Option<&'c LaunchScratchLayout>,
    pub(super) state: RefCell<LowerEnvState<B>>,
}

impl<'c, B: SimtBuilder> LowerEnv<'c, B> {
    pub fn new(ctx: &'c LoweringContext) -> Self {
        Self::with_block_dim_x_and_scratch(ctx, ctx.abi.block_dim_x, ctx.abi.launch_scratch.as_ref())
    }

    pub fn with_block_dim_x(ctx: &'c LoweringContext, block_dim_x: Option<u32>) -> Self {
        Self::with_block_dim_x_and_scratch(ctx, block_dim_x, ctx.abi.launch_scratch.as_ref())
    }

    pub fn with_block_dim_x_and_scratch(
        ctx: &'c LoweringContext,
        block_dim_x: Option<u32>,
        launch_scratch: Option<&'c LaunchScratchLayout>,
    ) -> Self {
        Self {
            ctx,
            launch_scratch,
            state: RefCell::new(LowerEnvState {
                vals: HashMap::new(),
                multi_row_vals: HashMap::new(),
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
                shared_bases: HashMap::new(),
                hoisted_buf_bases: HashMap::new(),
                slab_row_cache: HashMap::new(),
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
    }

    /// Bind an SSA scalar `ValId` in this lowering environment and spill it to
    /// its scheduled [`LaunchScratchLayout`] shared/external slot when this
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
        if layout.launch_idx != alloc.producer_launch {
            return Ok(());
        }
        let storage_dtype = self.ctx.index.val_dtypes.get(&vid).copied();
        let multi_lane = self.block_dim_x(b) > 1;
        if alloc.local_forwarding == Some(ScratchTier::Shared) {
            if let Some(slot) = alloc.shared_slot {
                let smem_addr = self.dag_shared_slot_addr(
                    b,
                    layout.scratch_smem_bytes,
                    slot.byte_offset,
                    b.const_u32(0),
                );
                let guard_lane0 = multi_lane
                    && (matches!(
                        alloc.scope,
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
        if let Some(gslot) = &alloc.external_slot {
            let base = self.dag_global_slot_base(b, gslot, alloc.scope)?;
            let guard_lane0 = multi_lane
                && (self.is_cta_coop_active()
                    || (matches!(
                        gslot.privatization,
                        ScratchPrivatizationMode::None | ScratchPrivatizationMode::PerCta { .. }
                    ) && matches!(
                        alloc.scope,
                        ValueReplicationScope::Invocation | ValueReplicationScope::Cta
                    )));
            if guard_lane0 {
                let is_lane0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
                b.if_else(
                    is_lane0,
                    |b| {
                        store_global_typed(b, base, b.const_u32(0), val, storage_dtype);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
            } else {
                store_global_typed(b, base, b.const_u32(0), val, storage_dtype);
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
        // Evict cached slab pointers keyed by `aid` or by any `Val` (which may
        // have been derived from `aid`).
        s.slab_row_cache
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
            }
        }
        s.slab_row_cache
            .retain(|(_, rk), _| matches!(rk, SlabRowKey::Axis(other) if *other != aid));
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

    pub fn set_split_reduce(&self, spec: Option<seismic_schedule::SplitReduceSpec>) {
        self.state.borrow_mut().split_reduce = spec;
    }

    pub fn split_reduce(&self) -> Option<seismic_schedule::SplitReduceSpec> {
        self.state.borrow().split_reduce.clone()
    }

    pub fn ensure_cta_reduce_smem_base(&self, b: &B, num_warps: u32) -> B::U32 {
        if let Some(existing) = self.state.borrow().cta_reduce_smem_base {
            return existing;
        }
        let base = b.shared_alloc("cta_coop_reduce_partials", 4, num_warps.max(1) * 4);
        self.state.borrow_mut().cta_reduce_smem_base = Some(base);
        base
    }

    pub fn get_or_alloc_shared(&self, smem_offset: u32, alloc_fn: impl FnOnce() -> B::U32) -> B::U32 {
        if let Some(&existing) = self.state.borrow().shared_bases.get(&smem_offset) {
            return existing;
        }
        let base = alloc_fn();
        self.state.borrow_mut().shared_bases.insert(smem_offset, base);
        base
    }

    /// Allocate (once per kernel) the CTA shared-memory arena owned by
    /// [`LaunchScratchLayout`] and return its staging-disjoint base address.
    pub fn dag_scratch_smem_base(&self, b: &B, total_scratch_bytes: u32) -> B::U32 {
        if let Some(existing) = self.state.borrow().dag_scratch_smem_base {
            return existing;
        }
        let base = b.shared_alloc("dag_scratch_smem", 16, total_scratch_bytes.max(16));
        self.state.borrow_mut().dag_scratch_smem_base = Some(base);
        base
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
            "LaunchScratchLayout missing when resolving GlobalSlot".to_string()
        })?;
        let workspace_ord = layout.workspace_buffer_ordinal.ok_or_else(|| {
            "LaunchScratchLayout missing workspace_buffer_ordinal for GlobalSlot".to_string()
        })?;
        let mut base = if let Some(cache) = raw_buf_bases {
            *cache
                .entry(workspace_ord)
                .or_insert_with(|| b.load_buf_base(workspace_ord))
        } else {
            b.load_buf_base(workspace_ord)
        };
        if apply_arena_base && !matches!(layout.global_arena_base, SymExpr::Const(0)) {
            let arena_off = eval_sym_expr_u64_memo(
                b,
                &layout.global_arena_base,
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
                let cta_id = get_cta_id(grid, &mut sym64_memo, &mut cta_id_memo)?;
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
                match &layout.cta_privatization {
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
                            "LaunchScratchLayout launch {} missing cta_privatization for ValueReplicationScope::Cta GlobalSlot (byte_offset={:?})",
                            layout.launch_idx, slot.byte_offset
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
    /// When `tensor` is owned by [`LaunchScratchLayout`] with an explicit
    /// [`GlobalSlot`] (either inter-stage `val_placements` or intra-stage
    /// `intra_stage_slots`), derives its base directly from `LaunchScratchLayout`.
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
            if layout.intra_stage_shared_slots.contains_key(&tensor)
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
                        gslot,
                        ValueReplicationScope::Invocation,
                        false,
                    );
                }
                if let Some(alloc) = layout.placement_for_tensor(tensor) {
                    if let Some(gslot) = &alloc.external_slot {
                        return self.workspace_global_slot_base(b, gslot, alloc.scope, true);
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
    pub(super) fn hoist_invariant_buf_bases(&self, b: &B, kernel: &ScheduledKernel) {
        let ctx = self.ctx;
        let referenced = collect_kernel_referenced_tensors(kernel, ctx);
        let mut raw_buf_bases: HashMap<usize, B::U64> = HashMap::new();
        let mut sym64_memo: HashMap<SymExpr, SimtVal64<B>> = HashMap::new();
        let mut cta_id_memo: HashMap<[SymExpr; 3], B::U64> = HashMap::new();

        let slot_is_prologue_invariant =
            |layout: &LaunchScratchLayout,
             slot: &GlobalSlot,
             scope: ValueReplicationScope,
             apply_arena_base: bool|
             -> bool {
                if apply_arena_base
                    && !matches!(layout.global_arena_base, SymExpr::Const(0))
                    && !sym_is_prologue_invariant(&layout.global_arena_base, ctx)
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
                        match &layout.cta_privatization {
                            Some(([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)], _)) => {
                                true
                            }
                            Some((grid, cta_stride)) => {
                                sym_is_prologue_invariant(cta_stride, ctx)
                                    && grid.iter().all(|g| sym_is_prologue_invariant(g, ctx))
                            }
                            None => false,
                        }
                    }
                    ScratchPrivatizationMode::None => true,
                }
            };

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
                        if slot_is_prologue_invariant(
                            layout,
                            gslot,
                            ValueReplicationScope::Invocation,
                            false,
                        ) {
                            if let Ok(base) = self.workspace_global_slot_base_memo(
                                b,
                                gslot,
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
                        if let Some(gslot) = &alloc.external_slot {
                            if slot_is_prologue_invariant(layout, gslot, alloc.scope, true) {
                                if let Ok(base) = self.workspace_global_slot_base_memo(
                                    b,
                                    gslot,
                                    alloc.scope,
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

    pub(super) fn resolve_val(&self, b: &B, vid: ValId) -> Result<TypedVal<B>, String> {
        if let Some(v) = self.get_val(vid) {
            return Ok(v);
        }
        if let Some(layout) = self.launch_scratch {
            if let Some(alloc) = layout.placement_for_val(vid) {
                let dtype = self.ctx.index.val_dtypes.get(&vid).copied().unwrap_or(DType::F32);
                if layout.launch_idx == alloc.producer_launch
                    && alloc.local_forwarding == Some(ScratchTier::Shared)
                {
                    if let Some(slot) = alloc.shared_slot {
                        let addr = self.dag_shared_slot_addr(
                            b,
                            layout.scratch_smem_bytes,
                            slot.byte_offset,
                            b.const_u32(0),
                        );
                        let loaded = load_shared_typed(b, addr, dtype, None)?;
                        self.insert_val(vid, loaded);
                        return Ok(loaded);
                    }
                }
                if let Some(gslot) = &alloc.external_slot {
                    let base = self.dag_global_slot_base(b, gslot, alloc.scope)?;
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

