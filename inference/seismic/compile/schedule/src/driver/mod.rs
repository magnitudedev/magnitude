//! Automatic top-level schedule driver (`schedule_program`).
//!
//! Turns any lifted [`LoopProgram`] into a validated, immutable [`CompiledArtifact`]
//! without hand-wiring [`PlanBuilder`], delegating to the single-owner authorities:
//! - [`seismic_operand::derive_recipes`] for operand format & recipe derivation
//! - [`crate::plan_contraction`] for physics-and-format-derived `M`-crossover selection
//! - [`factorize_linear_recurrence`] for constructive WY linear-recurrence factorization
//! - [`partition_and_fuse_dag`] & [`plan_dag_scratch`] for full-DAG fusion, `split_k > 1` launch cuts, and unified 3-tier scratch placement
//! - [`estimate_kernel_resources`] & [`check_contraction_budget`] for pre-codegen budgets
//! - [`PlanBuilder`] for transactional validation, domain coverage, and DAG acyclicity.
//!
//! Structural invariants (EP2 / EP3):
//! - Zero op-name tables, zero AST family matchers, zero SKU-name tables.
//! - Zero silent fallbacks: mismatched admission contracts, unsupported operand recipes,
//!   resource budget violations, or invalid shapes fail closed with [`ScheduleError`].

mod extract;
#[cfg(test)]
mod boundary_oracle;
mod launch;
pub(crate) use launch::contract_recipes_support_mrw;
mod pipeline;
mod protocol;
mod regime;

pub use pipeline::{
    build_kernel_sync_protocol, compute_operand_stage_smem_layout, derive_tile_pipeline_spec,
    prove_scratch_and_pipeline_smem_disjoint, reconcile_cta_smem_placement, CtaSmemPlacement,
    PhysicalOperandSmemKind, PhysicalOperandSmemLayout, PhysicalOperandSmemQuery,
    SmemPlacementBuilder,
};
pub use regime::{
    artifacts_schedule_equivalent, derive_regime_cuts, derive_regime_ranges, DerivedRegime,
};

use std::collections::{HashMap, HashSet};
use std::fmt;

use seismic_loop_ir::{
    AdmitContract, LoopProgram, ScopeTree, TensorDecl, TensorId, WorkDomainId, WorkDomainRecord,
};
use seismic_operand::{BackendTarget, TargetCapabilities};

use crate::{
    CompiledArtifact, DispatchGrid, ExecutionMapping, MultiRowWarpMapping, PlanBuilder,
    PlanOptimality, ProtocolNode, ResourceBudget, ScheduledCoordinateMap, ScheduledGraph,
    SlotRingLayout, StepNodeId, TargetContext, TargetPhysics,
};

use extract::ExtractCtx;
use launch::emit_fused_stages;
use protocol::{detect_protocol_structure, schedule_protocol_program};

/// Structured, fail-closed error returned by [`schedule_program`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    /// Active row / token batch size `M` must be `>= 1`.
    InvalidBatchSize { batch_m: u32 },
    /// Program contains no work domains to schedule.
    EmptyProgram,
    /// Invalid option passed in [`ScheduleProgramOptions`].
    InvalidOption { detail: String },
    /// A tensor's representation could not be resolved in `seismic-operand`.
    UnsupportedOperandFormat {
        tensor: TensorId,
        repr: String,
        detail: String,
    },
    /// No target-supported [`ExecutableOperandRecipe`] exists for a contraction operand.
    NoSupportedOperandRecipe { tensor: TensorId, repr: String },
    /// Contraction strategy selection failed for `(batch_m, format, target)`.
    ContractionStrategy { detail: String },
    /// Kernel resource budget exceeded `TargetContext` or microarchitecture caps.
    ResourceBudget { detail: String },
    /// Structural fusion partitioning failed.
    Fusion { detail: String },
    /// Protocol / host-device wait step could not be constructed cleanly.
    Protocol { detail: String },
    /// Transactional [`PlanBuilder`] validation or finalization failed.
    PlanBuild { detail: String },
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBatchSize { batch_m } => {
                write!(f, "invalid batch size M={batch_m} (must be >= 1)")
            }
            Self::EmptyProgram => write!(f, "LoopProgram has zero work domains"),
            Self::InvalidOption { detail } => write!(f, "invalid schedule option: {detail}"),
            Self::UnsupportedOperandFormat {
                tensor,
                repr,
                detail,
            } => write!(
                f,
                "unsupported operand format '{repr}' on tensor {tensor:?}: {detail}"
            ),
            Self::NoSupportedOperandRecipe { tensor, repr } => write!(
                f,
                "no target-supported ExecutableOperandRecipe for tensor {tensor:?} (repr '{repr}')"
            ),
            Self::ContractionStrategy { detail } => {
                write!(f, "contraction strategy selection failed: {detail}")
            }
            Self::ResourceBudget { detail } => {
                write!(f, "kernel resource budget rejected: {detail}")
            }
            Self::Fusion { detail } => write!(f, "fusion partitioning failed: {detail}"),
            Self::Protocol { detail } => write!(f, "protocol scheduling failed: {detail}"),
            Self::PlanBuild { detail } => write!(f, "PlanBuilder validation failed: {detail}"),
        }
    }
}

impl std::error::Error for ScheduleError {}

/// Runtime row-count range served by a compiled kernel.
///
/// Owned by `seismic-schedule` so callers (such as the engine's ranged
/// specializer) forward their exact served row range without duplicating
/// scheduling heuristics outside the compiler.
///
/// - `min_rows`: inclusive lower bound (`>= 1`).
/// - `max_rows`: optional inclusive upper bound (`Some(max)` with
///   `max >= min_rows`, or `None` when the served range is open-ended,
///   e.g. `1..` or `9..`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ServedRowRange {
    pub min_rows: u64,
    pub max_rows: Option<u64>,
}

impl ServedRowRange {
    /// Construct a [`ServedRowRange`] from a half-open range `lo..hi_excl`.
    ///
    /// Returns `None` if the range is empty (`lo >= hi_excl`).
    /// `hi_excl == u64::MAX` is interpreted as an open-ended upper bound
    /// (`max_rows: None`).
    pub fn from_half_open(rows: std::ops::Range<u64>) -> Option<Self> {
        if rows.start >= rows.end {
            return None;
        }
        let max_rows = if rows.end == u64::MAX {
            None
        } else {
            Some(rows.end - 1)
        };
        Some(Self {
            min_rows: rows.start,
            max_rows,
        })
    }

    /// Convert this [`ServedRowRange`] into a half-open `lo..hi_excl` range
    /// (`max_rows: None` maps to `u64::MAX`).
    pub fn to_half_open(self) -> std::ops::Range<u64> {
        let end = self.max_rows.map_or(u64::MAX, |m| m.saturating_add(1));
        self.min_rows..end
    }

    /// Validate structural invariants (`min_rows >= 1`, and if bounded,
    /// `max_rows >= min_rows`).
    pub fn validate(self) -> Result<(), String> {
        if self.min_rows == 0 {
            return Err("ServedRowRange::min_rows must be >= 1".to_string());
        }
        if let Some(max_rows) = self.max_rows {
            if max_rows < self.min_rows {
                return Err(format!(
                    "ServedRowRange::max_rows ({max_rows}) must be >= min_rows ({})",
                    self.min_rows
                ));
            }
        }
        Ok(())
    }

    /// Representative batch size `M` chosen by `seismic-schedule` for this
    /// served row range:
    /// - Bounded range `min_rows..=max_rows`: `max_rows` (clamped to `1..=u32::MAX`).
    /// - Open-ended range (`max_rows: None`): `min_rows` (clamped to `1..=u32::MAX`).
    pub fn representative_batch_m(self) -> u32 {
        let representative = match self.max_rows {
            Some(max_rows) => max_rows.max(self.min_rows),
            None => self.min_rows,
        };
        u32::try_from(representative).unwrap_or(u32::MAX).max(1)
    }
}

/// Optional knobs governing [`schedule_program_with_options`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleProgramOptions {
    /// Minimum resident CTAs per SM enforced during occupancy budgeting.
    pub min_ctas_per_sm: u32,
    /// Contraction K-partition count (`1` = unsplit; `> 1` forces a launch cut
    /// before any post-contraction consumer via [`partition_and_fuse_dag`]).
    pub split_k: u32,
    /// Chunk size `C` for constructively factorized [`ScheduledNodeKind::ChunkedWy`] nodes.
    pub wy_chunk_size: u32,
    /// Authoritative runtime-probed hardware physics profile (bandwidth, throughput, launch overhead).
    pub physics: TargetPhysics,
    /// Optional multi-slot ring layout for in-dispatch host-device waits.
    pub slot_ring_layout: Option<SlotRingLayout>,
    /// Lookahead depth for split-phase `RequestPages`/`AwaitPages` prefetch when
    /// `StorageAccess::Slab` tensors are paired with an awaited protocol slot.
    pub page_lookahead_depth: u32,
    /// Optional runtime row-count range served by this compiled kernel.
    ///
    /// When present, `seismic-schedule` derives the effective scheduling batch
    /// size via [`Self::effective_batch_m`] instead of relying on caller-side
    /// range-to-scalar heuristics.
    pub row_range: Option<ServedRowRange>,
    /// Explicit admission for lossy per-subblock int8 activation quantization
    /// (`ExactSignedI8Scale2` / `MmaElem::S8` on dense float activations and
    /// CPU `PreQuantizeActI8` hoisting). Defaults to `false` (matching
    /// `QuantAccumulationAdmission::WideF32`); `compile_bridge` populates this
    /// from the resolved `LoweringPolicy`.
    pub admit_quantized_act_i8: bool,
    /// Single-owner precision contract governing recipe derivation, algebraic
    /// reassociation, and lossy narrowing across `seismic-schedule`.
    pub precision: seismic_lang::precision::PrecisionContract,
}

impl ScheduleProgramOptions {
    /// Construct [`ScheduleProgramOptions`] calibrated with an authoritative
    /// [`TargetPhysics`] profile (EP3: no uncalibrated default options).
    pub fn for_physics(physics: TargetPhysics) -> Self {
        let wy_chunk_size = ((physics.tc_tflops / physics.vec_fp32_tflops.max(1e-3)).ceil() as u32)
            .max(1)
            .next_power_of_two()
            .clamp(16, 64);
        let page_lookahead_depth = ((physics.mem_latency_ns * physics.stream_bw_gb_s)
            / (f64::from(physics.num_sms.max(1)) * 4096.0))
            .ceil()
            .max(1.0) as u32;
        Self {
            min_ctas_per_sm: 1,
            split_k: 1,
            wy_chunk_size,
            physics,
            slot_ring_layout: None,
            page_lookahead_depth,
            row_range: None,
            admit_quantized_act_i8: false,
            precision: seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
        }
    }

    /// Test-only convenience constructor using [`TargetPhysics::reference_for_tests`].
    pub fn for_tests() -> Self {
        Self::for_physics(TargetPhysics::reference_for_tests())
    }
    /// Attach an explicit [`PrecisionContract`](seismic_lang::precision::PrecisionContract)
    /// to these schedule options. When `precision.is_exact()` is true, also
    /// disables `admit_quantized_act_i8` by construction.
    pub fn with_precision(
        mut self,
        precision: seismic_lang::precision::PrecisionContract,
    ) -> Self {
        if precision.is_exact() {
            self.admit_quantized_act_i8 = false;
        }
        self.precision = precision;
        self
    }

    /// Resolve the effective [`PrecisionContract`](seismic_lang::precision::PrecisionContract)
    /// combining `self.precision` and the lifted program's transitional `program_admit`.
    /// `Exact` from either side wins (fail-closed, never loosening).
    pub fn effective_precision(
        &self,
        program_admit: AdmitContract,
    ) -> seismic_lang::precision::PrecisionContract {
        if program_admit == AdmitContract::Exact || self.precision.is_exact() {
            seismic_lang::precision::PrecisionContract::Exact
        } else {
            self.precision.clone()
        }
    }

    /// Resolve the effective transitional [`AdmitContract`] combining
    /// `self.precision` and `program_admit`.
    pub fn effective_admit(&self, program_admit: AdmitContract) -> AdmitContract {
        if program_admit == AdmitContract::Exact || self.precision.is_exact() {
            AdmitContract::Exact
        } else {
            AdmitContract::Standard
        }
    }

    /// Whether lossy `i8` activation quantization is admitted under both
    /// `self.admit_quantized_act_i8` and the effective precision contract.
    pub fn effective_admit_quantized_act_i8(&self, program_admit: AdmitContract) -> bool {
        self.admit_quantized_act_i8
            && self.effective_admit(program_admit) != AdmitContract::Exact
            && self.precision.allows_i8_activation_quant()
    }

    /// Explicitly opt into (or decline) lossy int8 activation quantization
    /// (`ExactSignedI8Scale2` / `MmaElem::S8` on dense float activations).
    pub const fn with_admit_quantized_act_i8(mut self, admit: bool) -> Self {
        self.admit_quantized_act_i8 = admit;
        self
    }
    /// Row regime cuts are derived per program and target via
    /// [`derive_regime_cuts`](crate::derive_regime_cuts) rather than hardcoded
    /// canonical cutoffs; returns an empty slice for callers expecting no
    /// hardcoded cuts.
    pub const fn canonical_row_regime_cuts() -> &'static [u64] {
        &[]
    }

    /// Attach a half-open served row range `lo..hi_excl` to these schedule
    /// options. Empty ranges (`lo >= hi_excl`) leave `row_range` as `None`.
    pub fn with_row_range(mut self, rows: std::ops::Range<u64>) -> Self {
        self.row_range = ServedRowRange::from_half_open(rows);
        self
    }

    /// Resolve the effective scheduling batch size `M` for these options.
    ///
    /// When `row_range` is `Some`, `seismic-schedule` derives the
    /// representative `batch_m` from `row_range`; otherwise returns
    /// `fallback_batch_m` (e.g. `TargetCapabilities::batch_m` or a statically
    /// fixed `"M"`).
    pub fn effective_batch_m(&self, fallback_batch_m: u32) -> u32 {
        match self.row_range {
            Some(range) => range.representative_batch_m(),
            None => fallback_batch_m,
        }
    }
}

/// Test/fixture convenience wrapper calling [`schedule_program_with_options`]
/// with [`ScheduleProgramOptions::for_tests`]. Production callers must call
/// [`schedule_program_with_options`] with measured [`TargetPhysics`].
pub fn schedule_program(
    program: &LoopProgram,
    target: &TargetContext,
    caps: TargetCapabilities,
) -> Result<CompiledArtifact, ScheduleError> {
    schedule_program_with_options(program, target, caps, &ScheduleProgramOptions::for_tests())
}

/// Automatically schedule a [`seismic_loop_ir::v2::LoopProgramV2`] directly into
/// our single production [`CompiledArtifact`] / [`TilePipelineSpec`] /
/// [`ScheduledKernel`] / [`DagScratchPlan`] pipeline.
pub fn schedule_program_v2_with_options(
    program_v2: &seismic_loop_ir::v2::LoopProgramV2,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> Result<CompiledArtifact, ScheduleError> {
    let (artifact, _, _) =
        schedule_program_v2_full(program_v2, target, caps, options)?;
    Ok(artifact)
}

/// Schedule a [`seismic_loop_ir::v2::LoopProgramV2`] directly into the production
/// [`CompiledArtifact`] pipeline while also returning the lowered [`LoopProgram`]
/// metadata and verified [`crate::v2::ProtocolGraphV2`] in a single pass.
pub fn schedule_program_v2_full(
    program_v2: &seismic_loop_ir::v2::LoopProgramV2,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> Result<
    (
        CompiledArtifact,
        seismic_loop_ir::v2::to_loop_ir::LoweredV2ToLoopIr,
        crate::v2::ProtocolGraphV2,
    ),
    ScheduleError,
> {
    seismic_loop_ir::v2::verify::verify_program_v2(program_v2).map_err(|e| {
        ScheduleError::PlanBuild {
            detail: format!("LoopProgramV2 verification failed: {e:?}"),
        }
    })?;
    let mut effective_options = options.clone();
    if program_v2.exact_floors.whole_entry || program_v2.precision.is_exact() {
        effective_options.precision = seismic_lang::precision::PrecisionContract::Exact;
    }

    let direct_v2 = crate::v2::dispatch_program_v2_direct(
        program_v2,
        caps.backend,
        target,
        &effective_options.precision,
        Some(effective_options.effective_batch_m(caps.batch_m)),
        None,
    )?;
    let protocol_graph = direct_v2.protocol_graph;

    let mut lowered =
        seismic_loop_ir::v2::to_loop_ir::lower_program_v2_to_loop_ir_with_meta(program_v2)
            .map_err(|e| ScheduleError::PlanBuild {
                detail: format!("LoopProgramV2 -> LoopProgram lowering failed: {e}"),
            })?;

    // On backends that split host waits at submission boundaries (`!supports_in_dispatch_host_poll`,
    // e.g. Vulkan SPIR-V where `MemScope::System` is forbidden), split ONLY verified ring-protocol
    // atomics onto the submission boundary (`SyncScope::Device` + `ProtocolNode::Wait`), and FAIL
    // CLOSED if any non-ring `SyncScope::System` atomic targets a backend that forbids it.
    if !target.supports_in_dispatch_host_poll {
        let ring_tensor_ids: HashSet<TensorId> =
            lowered.ring_tensors.values().copied().collect();
        split_ring_protocol_or_reject_system_atomics(
            &mut lowered.program.body,
            &ring_tensor_ids,
            &target.name,
        )?;
    }

    let artifact =
        schedule_program_with_options(&lowered.program, target, caps, &effective_options)?;
    Ok((artifact, lowered, protocol_graph))
}

/// On non-in-dispatch-host-poll targets (e.g. Vulkan SPIR-V), split verified
/// ring-protocol `SyncScope::System` atomics onto the submission boundary
/// (`SyncScope::Device`), and **fail closed** if any non-ring `SyncScope::System`
/// atomic is present (NEVER blindly demote arbitrary system-scope atomics).
pub(crate) fn split_ring_protocol_or_reject_system_atomics(
    block: &mut seismic_loop_ir::Block,
    ring_tensors: &HashSet<TensorId>,
    target_name: &str,
) -> Result<(), ScheduleError> {
    for (_, stmt) in &mut block.stmts {
        match stmt {
            seismic_loop_ir::Stmt::Atomic { tensor, scope, .. } => {
                if *scope == seismic_loop_ir::SyncScope::System {
                    if ring_tensors.contains(tensor) {
                        *scope = seismic_loop_ir::SyncScope::Device;
                    } else {
                        return Err(ScheduleError::Protocol {
                            detail: format!(
                                "non-ring SyncScope::System atomic on tensor {tensor:?} is forbidden on non-in-dispatch-host-poll target '{target_name}'"
                            ),
                        });
                    }
                }
            }
            seismic_loop_ir::Stmt::For { body, .. } => {
                split_ring_protocol_or_reject_system_atomics(body, ring_tensors, target_name)?;
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                split_ring_protocol_or_reject_system_atomics(then_block, ring_tensors, target_name)?;
                split_ring_protocol_or_reject_system_atomics(else_block, ring_tensors, target_name)?;
            }
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                split_ring_protocol_or_reject_system_atomics(cond_block, ring_tensors, target_name)?;
                split_ring_protocol_or_reject_system_atomics(body, ring_tensors, target_name)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Reject any non-`Awaited` (non-ring) `SyncScope::System` atomic when targeting a
/// backend that does not support in-dispatch host polling.
fn reject_non_ring_system_atomics(
    block: &seismic_loop_ir::Block,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    target_name: &str,
) -> Result<(), ScheduleError> {
    for (_, stmt) in &block.stmts {
        match stmt {
            seismic_loop_ir::Stmt::Atomic { tensor, scope, .. } => {
                if *scope == seismic_loop_ir::SyncScope::System {
                    let is_awaited_ring = tensor_map
                        .get(tensor)
                        .is_some_and(|t| t.view.access == seismic_loop_ir::StorageAccess::Awaited);
                    if !is_awaited_ring {
                        return Err(ScheduleError::Protocol {
                            detail: format!(
                                "non-ring SyncScope::System atomic on tensor {tensor:?} is forbidden on non-in-dispatch-host-poll target '{target_name}'"
                            ),
                        });
                    }
                }
            }
            seismic_loop_ir::Stmt::For { body, .. } => {
                reject_non_ring_system_atomics(body, tensor_map, target_name)?;
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                reject_non_ring_system_atomics(then_block, tensor_map, target_name)?;
                reject_non_ring_system_atomics(else_block, tensor_map, target_name)?;
            }
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                reject_non_ring_system_atomics(cond_block, tensor_map, target_name)?;
                reject_non_ring_system_atomics(body, tensor_map, target_name)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Automatically schedule a [`LoopProgram`] with explicit [`ScheduleProgramOptions`].
pub fn schedule_program_with_options(
    program: &LoopProgram,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> Result<CompiledArtifact, ScheduleError> {
    validate_inputs(program, caps, options)?;

    let mut caps = caps;
    caps.batch_m = options.effective_batch_m(caps.batch_m);

    let domain_map: HashMap<WorkDomainId, &WorkDomainRecord> =
        program.work_domains.iter().map(|d| (d.id, d)).collect();
    let tensor_map: HashMap<TensorId, &TensorDecl> =
        program.tensors.iter().map(|t| (t.id, t)).collect();

    if !target.supports_in_dispatch_host_poll {
        reject_non_ring_system_atomics(&program.body, &tensor_map, &target.name)?;
    }

    let mapping = execution_mapping(caps.backend);

    // Detect host-device protocol structure (StoreReleaseU64 / LoadAcquireU64 while-wait / Slab).
    if let Some(proto_split) =
        detect_protocol_structure(program, &tensor_map, options.slot_ring_layout)
    {
        return schedule_protocol_program(
            program,
            target,
            caps,
            options,
            mapping,
            &domain_map,
            &tensor_map,
            proto_split,
        );
    }

    // Standard compute program: extract structural stages, fuse, budget, and build.
    let scratch_owners = program.scratch_owner_scopes();
    let scope_tree = ScopeTree::build(&program.body);
    let mut ctx = ExtractCtx {
        program,
        target,
        caps,
        options,
        mapping,
        domain_map: &domain_map,
        tensor_map: &tensor_map,
        scratch_owners: &scratch_owners,
        scope_tree: &scope_tree,
        claimed_domains: HashSet::new(),
        eliminated_domains: Vec::new(),
        stages: Vec::new(),
    };
    ctx.extract_block_stages(&program.body, &[])?;
    ctx.claim_remaining_domains()?;

    // Prune standalone pure-scalar preamble stages (`ControlOrScalar` containing
    // only `Stmt::Let` / `Stmt::DivRem`, zero memory accesses, zero side effects)
    // when at least one compute stage exists: `codegen` re-materializes these
    // SSA definitions on demand via `LoweringContext::val_defs`.
    let is_dead_pure_scalar = |st: &extract::ExtractedStage| -> bool {
        if !st.writes_tensors.is_empty()
            || !st.reads_tensors.is_empty()
            || st.has_observable_effect
        {
            return false;
        }
        matches!(
            &st.fusion_stage.node.kind,
            crate::ScheduledNodeKind::ControlOrScalar { block }
                if block.stmts.iter().all(|(_, s)| {
                    matches!(s, seismic_loop_ir::Stmt::Let { .. } | seismic_loop_ir::Stmt::DivRem { .. })
                })
        )
    };
    if ctx.stages.iter().any(|st| !is_dead_pure_scalar(st)) {
        let mut orphaned_domains = Vec::new();
        ctx.stages.retain(|st| {
            if is_dead_pure_scalar(st) {
                orphaned_domains.extend(st.fusion_stage.node.work_domains.iter().copied());
                false
            } else {
                true
            }
        });
        if let Some(first) = ctx.stages.first_mut() {
            for wd in orphaned_domains {
                if !first.fusion_stage.node.work_domains.contains(&wd) {
                    first.fusion_stage.node.work_domains.push(wd);
                }
            }
        }
    }

    let mut builder = PlanBuilder::new(program, target.clone());
    let (launch_nodes, total_cuts) = emit_fused_stages(
        &mut builder,
        program,
        &tensor_map,
        &ctx.stages,
        target,
        caps,
        options,
    )?;
    for (wd, reason) in ctx.eliminated_domains {
        builder
            .mark_domain_eliminated(wd, reason)
            .map_err(|detail| ScheduleError::PlanBuild { detail })?;
    }

    let optimality = if total_cuts == 0 {
        PlanOptimality::AnalyticalHeuristic {
            stages: ctx.stages.len().max(1),
        }
    } else {
        PlanOptimality::CrossCutUnresolved { cuts: total_cuts }
    };

    let _ = launch_nodes;
    builder
        .finish(optimality)
        .map_err(|detail| ScheduleError::PlanBuild { detail })
}

fn validate_inputs(
    program: &LoopProgram,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> Result<(), ScheduleError> {
    if program.work_domains.is_empty() {
        return Err(ScheduleError::EmptyProgram);
    }
    if caps.batch_m == 0 {
        return Err(ScheduleError::InvalidBatchSize {
            batch_m: caps.batch_m,
        });
    }
    if options.min_ctas_per_sm == 0 {
        return Err(ScheduleError::InvalidOption {
            detail: "min_ctas_per_sm must be >= 1".to_string(),
        });
    }
    if options.split_k == 0 {
        return Err(ScheduleError::InvalidOption {
            detail: "split_k must be >= 1".to_string(),
        });
    }
    options
        .physics
        .validate()
        .map_err(|detail| ScheduleError::InvalidOption { detail })?;
    if options.wy_chunk_size == 0 {
        return Err(ScheduleError::InvalidOption {
            detail: "wy_chunk_size must be >= 1".to_string(),
        });
    }
    if let Some(layout) = options.slot_ring_layout {
        layout
            .validate()
            .map_err(|detail| ScheduleError::InvalidOption { detail })?;
    }
    if let Some(row_range) = options.row_range {
        row_range
            .validate()
            .map_err(|detail| ScheduleError::InvalidOption { detail })?;
    }
    Ok(())
}

fn execution_mapping(backend: BackendTarget) -> ExecutionMapping {
    match backend {
        BackendTarget::Cpu {
            has_sme2,
            has_avx512_vnni,
            has_neon_sdot,
        } => {
            let simd_lanes = if has_sme2 || has_avx512_vnni {
                16
            } else if has_neon_sdot {
                4
            } else {
                8
            };
            ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes,
            }
        }
        BackendTarget::Cuda { .. }
        | BackendTarget::Metal { .. }
        | BackendTarget::Vulkan { .. } => ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        },
    }
}



fn static_grid_cta_count(grid: &DispatchGrid) -> Option<u64> {
    let DispatchGrid::Direct(dims) = grid else {
        return None;
    };
    let mut total: u64 = 1;
    for d in dims {
        let seismic_loop_ir::SymExpr::Const(v) = d else {
            return None;
        };
        if *v <= 0 {
            return None;
        }
        total = total.checked_mul(*v as u64)?;
    }
    Some(total)
}

fn derive_pdl_kernel_contract(
    grid: &DispatchGrid,
    block: [u32; 3],
    budget: ResourceBudget,
    required_min_ctas_per_sm: u32,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> Option<crate::PdlKernelContract> {
    if !physics.has_pdl {
        return None;
    }
    let ctas = static_grid_cta_count(grid)?;
    let block_threads = block[0]
        .checked_mul(block[1])?
        .checked_mul(block[2])?;
    if block_threads == 0 {
        return None;
    }
    // Single-wave PDL admission MUST use the guaranteed residency floor
    // (`required_min_ctas_per_sm.max(1).min(budget.min_ctas_per_sm)`), never
    // opportunistic `budget.min_ctas_per_sm`, because post-lowering PTX register
    // capping (`cap_min_ctas_per_sm_for_regs`) can lower any opportunistic boost
    // back down to that floor.
    let guaranteed_floor = required_min_ctas_per_sm.max(1).min(budget.min_ctas_per_sm);
    let ctas_per_sm = guaranteed_floor
        .min(budget.max_feasible_ctas_per_sm(block_threads, target, physics));
    if ctas_per_sm == 0 {
        return None;
    }
    let wave_capacity = u64::from(physics.num_sms).saturating_mul(u64::from(ctas_per_sm));
    if ctas == 0 || ctas > wave_capacity {
        return None;
    }
    Some(crate::PdlKernelContract {
        role: crate::PdlRole::PrimaryAndSecondary,
        producer_waves: Some(1),
        launch_post_dominated_by_exit: true,
        wait_dominates_primary_reads: true,
        effects: vec![
            crate::MemoryEffect::PdlWait {
                has_device_barrier: true,
            },
            crate::MemoryEffect::PdlLaunchDependents {
                has_device_barrier: true,
            },
        ],
    })
}

/// Single-owner kernel-emission helper: derives [`TilePipelineSpec`], reconciles
/// the effective SMEM budget, builds [`KernelSyncProtocol`], and pushes the
/// kernel onto [`PlanBuilder`].
#[allow(clippy::too_many_arguments)]
pub(super) fn push_scheduled_kernel(
    builder: &mut PlanBuilder<'_>,
    graph: ScheduledGraph,
    grid: DispatchGrid,
    block: [u32; 3],
    budget: ResourceBudget,
    required_min_ctas_per_sm: u32,
    in_dispatch_wait: Option<ProtocolNode>,
    multi_row_warp_mapping: Option<MultiRowWarpMapping>,
    coordinate_map: ScheduledCoordinateMap,
    target: &TargetContext,
    caps: TargetCapabilities,
    physics: &TargetPhysics,
) -> Result<StepNodeId, ScheduleError> {
    push_scheduled_kernel_with_pipeline(
        builder,
        graph,
        grid,
        block,
        budget,
        required_min_ctas_per_sm,
        in_dispatch_wait,
        multi_row_warp_mapping,
        None,
        coordinate_map,
        target,
        caps,
        physics,
    )
}

/// Single-owner kernel-emission helper: consumes a pre-scored [`TilePipelineSpec`]
/// when committed by MMA block selection (or derives one for non-ranked callers),
/// reconciles the effective SMEM budget, builds [`KernelSyncProtocol`], and pushes
/// the kernel onto [`PlanBuilder`].
#[allow(clippy::too_many_arguments)]
pub(super) fn push_scheduled_kernel_with_pipeline(
    builder: &mut PlanBuilder<'_>,
    graph: ScheduledGraph,
    grid: DispatchGrid,
    block: [u32; 3],
    budget: ResourceBudget,
    required_min_ctas_per_sm: u32,
    in_dispatch_wait: Option<ProtocolNode>,
    multi_row_warp_mapping: Option<MultiRowWarpMapping>,
    committed_tile_pipeline: Option<crate::TilePipelineSpec>,
    coordinate_map: ScheduledCoordinateMap,
    target: &TargetContext,
    caps: TargetCapabilities,
    physics: &TargetPhysics,
) -> Result<StepNodeId, ScheduleError> {
    let coord_map = coordinate_map;
    // When `committed_tile_pipeline` is `Some(tp)` (from `launch.rs`),
    // `budget.smem_bytes` already includes `tp.smem_layout.total_bytes` from
    // `select_launch_participant_map`; extract the non-pipeline scratch portion
    // so `reconcile_cta_smem_placement` never double-counts pipeline SMEM.
    let scratch_smem_bytes = match &committed_tile_pipeline {
        Some(tp) => budget.smem_bytes.saturating_sub(tp.smem_layout.total_bytes),
        None => budget.smem_bytes,
    };
    let mut hints = pipeline::PipelineOperandHints::from_graph(
        builder.program(),
        &graph,
        budget.required_subgroup_size,
    );
    // Reserve concurrent CTA scratch SMEM upfront whenever scratch and pipeline
    // lifetimes are not strictly proved disjoint (S3.3), so pipeline stage
    // selection never exceeds `target.max_smem_bytes_per_cta` after reconciliation.
    if scratch_smem_bytes > 0
        && !prove_scratch_and_pipeline_smem_disjoint(
            &graph,
            scratch_smem_bytes,
            committed_tile_pipeline.as_ref(),
        )
    {
        hints.concurrent_scratch_smem_bytes = scratch_smem_bytes;
    }
    let has_mma_contract = graph.nodes.iter().any(|n| {
        matches!(
            &n.kind,
            crate::ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some())
        )
    });
    let committed_contract_map = hints.contract_map.clone();
    let tile_pipeline = if let Some(mut tp) = committed_tile_pipeline {
        if tp.contract_map.is_none() {
            tp.contract_map = committed_contract_map;
        }
        Some(tp).filter(|tp| {
            reconcile_cta_smem_placement(
                &graph,
                scratch_smem_bytes,
                Some(tp),
                target.max_smem_bytes_per_cta,
            )
            .is_ok()
        })
    } else {
        pipeline::derive_tile_pipeline_spec_with_hints(
            &graph,
            block,
            target,
            caps,
            physics,
            hints,
        )
        .filter(|tp| {
            reconcile_cta_smem_placement(
                &graph,
                scratch_smem_bytes,
                Some(tp),
                target.max_smem_bytes_per_cta,
            )
            .is_ok()
        })
    };
    if has_mma_contract && tile_pipeline.is_none() {
        return Err(ScheduleError::PlanBuild {
            detail: format!(
                "committed MMA Contract node has no legal priced TilePipelineSpec within CTA SMEM budget ({} B); refusing unpriced MMA fallback",
                target.max_smem_bytes_per_cta
            ),
        });
    }
    let mut eff_budget = budget;
    let smem_placement = reconcile_cta_smem_placement(
        &graph,
        scratch_smem_bytes,
        tile_pipeline.as_ref(),
        target.max_smem_bytes_per_cta,
    )
    .map_err(|detail| ScheduleError::PlanBuild { detail })?;
    eff_budget.smem_bytes = smem_placement.total_bytes;
    let block_threads = block[0].saturating_mul(block[1]).saturating_mul(block[2]);
    eff_budget
        .reconcile_min_ctas_per_sm(block_threads, required_min_ctas_per_sm, target, physics)
        .map_err(|detail| ScheduleError::PlanBuild { detail })?;
    let pdl_contract = derive_pdl_kernel_contract(
        &grid,
        block,
        eff_budget,
        required_min_ctas_per_sm,
        target,
        physics,
    );
    let sync_protocol = build_kernel_sync_protocol(
        &graph,
        block,
        eff_budget,
        target,
        tile_pipeline.as_ref(),
        pdl_contract,
    );
    builder
        .push_kernel_with_pipeline_and_floor(
            graph,
            grid,
            block,
            eff_budget,
            required_min_ctas_per_sm,
            in_dispatch_wait,
            sync_protocol,
            multi_row_warp_mapping,
            coord_map,
            tile_pipeline,
        )
        .map_err(|detail| ScheduleError::PlanBuild { detail })
}

#[cfg(test)]
mod mq4u84_tests {
    #[test]
    fn derive_pdl_kernel_contract_respects_warp_residency_for_1024_thread_cta() {
        use seismic_loop_ir::SymExpr;

        let target = crate::TargetContext {
            name: "cuda-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 24,
            max_smem_bytes_per_cta: 100 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let mut physics = crate::TargetPhysics::reference_for_tests();
        physics.has_pdl = true;
        physics.num_sms = 64;
        physics.max_warps_per_sm = 48;

        // 1024-thread CTA = 32 warps/CTA -> floor(48 / 32) = 1 CTA/SM, even if
        // min_ctas_per_sm requests 2. A grid of 2 * num_sms = 128 CTAs needs 2 waves!
        let budget = crate::ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        };
        let two_wave_grid = crate::DispatchGrid::Direct([
            SymExpr::Const(128),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]);
        assert!(
            super::derive_pdl_kernel_contract(
                &two_wave_grid,
                [1024, 1, 1],
                budget,
                2,
                &target,
                &physics,
            )
            .is_none(),
            "1024-thread CTA on 48 warps/SM can only run 1 CTA/SM; 2*num_sms grid must not claim single-wave PDL"
        );

        let one_wave_grid = crate::DispatchGrid::Direct([
            SymExpr::Const(64),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]);
        assert!(
            super::derive_pdl_kernel_contract(
                &one_wave_grid,
                [1024, 1, 1],
                budget,
                1,
                &target,
                &physics,
            )
            .is_some(),
            "1024-thread CTA with grid == num_sms fits in 1 wave and admits PDL"
        );
    }

    #[test]
    fn derive_pdl_kernel_contract_uses_guaranteed_required_min_ctas_floor() {
        use seismic_loop_ir::SymExpr;

        let target = crate::TargetContext {
            name: "cuda-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 24,
            max_smem_bytes_per_cta: 100 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let mut physics = crate::TargetPhysics::reference_for_tests();
        physics.has_pdl = true;
        physics.num_sms = 64;
        physics.max_warps_per_sm = 48;

        // 128-thread CTA (4 warps/CTA) can hardware-fit >= 2 CTAs/SM, and
        // budget.min_ctas_per_sm requests an opportunistic boost of 2.
        // Because post-lowering PTX register capping can reduce any opportunistic
        // boost back to required_min_ctas_per_sm, single-wave PDL admission for
        // 2 * num_sms CTAs MUST require required_min_ctas_per_sm >= 2.
        let budget = crate::ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 32,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        };
        let two_per_sm_grid = crate::DispatchGrid::Direct([
            SymExpr::Const(128),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]);
        assert!(
            super::derive_pdl_kernel_contract(
                &two_per_sm_grid,
                [128, 1, 1],
                budget,
                1,
                &target,
                &physics,
            )
            .is_none(),
            "mzvzjx #2: opportunistic min_ctas_per_sm=2 with required_min_ctas_per_sm=1 must NOT admit 2*num_sms single-wave PDL"
        );
        assert!(
            super::derive_pdl_kernel_contract(
                &two_per_sm_grid,
                [128, 1, 1],
                budget,
                2,
                &target,
                &physics,
            )
            .is_some(),
            "mzvzjx #2: guaranteed required_min_ctas_per_sm=2 must admit 2*num_sms single-wave PDL when feasible"
        );

        let one_per_sm_grid = crate::DispatchGrid::Direct([
            SymExpr::Const(64),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]);
        assert!(
            super::derive_pdl_kernel_contract(
                &one_per_sm_grid,
                [128, 1, 1],
                budget,
                1,
                &target,
                &physics,
            )
            .is_some(),
            "mzvzjx #2: grid == num_sms fits in guaranteed floor required_min_ctas_per_sm=1"
        );
    }
    use super::extract::{
        collect_fma_multiplicand_pair, is_valid_contraction_for, FmaMultiplicandPair,
        OuterParallelLoop,
    };
    use super::launch::{choose_block_and_budget, grid_from_parallel_axes};
    use super::*;
    use crate::{
        AxisBinding, ExecutionMapping, GpuAxisDim, RootExecutionMode, ScheduledNode,
        ScheduledNodeKind,
    };
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, PureBinaryOp, PureExpr, Stmt, StmtId, SymExpr, ValId,
    };

    #[test]
    fn fma_input_classifier_excludes_auxiliary_loads_and_ignores_encounter_order() {
        // Load order in body:
        //   1. aux_route (TensorId(0)) — auxiliary routing/index table
        //   2. aux_bias  (TensorId(1)) — additive term (not a multiplicative FMA input)
        //   3. weight    (TensorId(2)) — FMA input b
        //   4. act       (TensorId(3)) — FMA input a
        let acc = ValId(0);
        let v_route = ValId(1);
        let v_bias = ValId(2);
        let v_w = ValId(3);
        let v_a = ValId(4);
        let v_fma = ValId(5);
        let v_next = ValId(6);

        let body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (
                    StmtId(0),
                    Stmt::Load {
                        dst: v_route,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(AxisId(0))],
                        dtype: DType::I32,
                        scope: ControlScopeId(1),
                        component: None,
                    },
                ),
                (
                    StmtId(1),
                    Stmt::Load {
                        dst: v_bias,
                        tensor: TensorId(1),
                        indices: vec![PureExpr::Axis(AxisId(0))],
                        dtype: DType::F32,
                        scope: ControlScopeId(1),
                        component: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Load {
                        dst: v_w,
                        tensor: TensorId(2),
                        indices: vec![PureExpr::Val(v_route), PureExpr::Axis(AxisId(1))],
                        dtype: DType::F32,
                        scope: ControlScopeId(1),
                        component: None,
                    },
                ),
                (
                    StmtId(3),
                    Stmt::Load {
                        dst: v_a,
                        tensor: TensorId(3),
                        indices: vec![PureExpr::Axis(AxisId(1))],
                        dtype: DType::F32,
                        scope: ControlScopeId(1),
                        component: None,
                    },
                ),
                (
                    StmtId(4),
                    Stmt::Let {
                        dst: v_fma,
                        dtype: DType::F32,
                        expr: PureExpr::Fma {
                            a: Box::new(PureExpr::Val(v_a)),
                            b: Box::new(PureExpr::Val(v_w)),
                            c: Box::new(PureExpr::Val(acc)),
                            dtype: DType::F32,
                        },
                    },
                ),
                (
                    StmtId(5),
                    Stmt::Let {
                        dst: v_next,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(v_fma)),
                            rhs: Box::new(PureExpr::Val(v_bias)),
                            dtype: DType::F32,
                        },
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        let loop_stmt = Stmt::For {
            axis: AxisId(1),
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
            parallel: false,
            domain: WorkDomainId(1),
            carries: vec![(
                acc,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(v_next),
            )],
            body: body.clone(),
        };

        let pair = collect_fma_multiplicand_pair(&body, &loop_stmt)
            .expect("must resolve typed (lhs, rhs) FMA multiplicand pair");
        assert_eq!(
            pair,
            FmaMultiplicandPair {
                lhs: TensorId(3),
                rhs: TensorId(2),
            },
            "must extract exact FMA multiplicands and exclude auxiliary route/bias loads"
        );

        // Unresolved non-empty body (no FMA/Mul-Add, only auxiliary loads) must return None
        // so `emit_contraction_stage` falls back conservatively to F32 rather than classifying
        // from unrelated `operand_tensors`.
        let unresolved_body = Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(
                StmtId(10),
                Stmt::Load {
                    dst: v_bias,
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Axis(AxisId(1))],
                    dtype: DType::F32,
                    scope: ControlScopeId(2),
                    component: None,
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let unresolved_loop = Stmt::For {
            axis: AxisId(1),
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
            parallel: false,
            domain: WorkDomainId(2),
            carries: vec![(
                acc,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(acc),
            )],
            body: unresolved_body.clone(),
        };
        assert_eq!(
            collect_fma_multiplicand_pair(&unresolved_body, &unresolved_loop),
            None,
            "unresolved non-empty contraction body must return None (conservative fallback)"
        );
    }

    #[test]
    fn coordinate_map_forbids_u32_max_sentinel_and_checks_single_root_grid() {
        let bad_sentinel = ScheduledCoordinateMap {
            root_mode: RootExecutionMode::ParallelGrid,
            subgroup_size: 32,
            bindings: vec![(
                AxisId(u32::MAX),
                AxisBinding::CtaDirect {
                    dim: GpuAxisDim::X,
                    extent: SymExpr::Const(1),
                },
            )],
            grid_stride_domains: Vec::new(),
        };
        let unit_grid = DispatchGrid::Direct([
            SymExpr::Const(1),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]);
        assert!(
            bad_sentinel.validate(&unit_grid, [32, 1, 1]).is_err(),
            "AxisId(u32::MAX) sentinel must be rejected"
        );

        let bad_single_root = ScheduledCoordinateMap {
            root_mode: RootExecutionMode::SequentialSingleRoot,
            subgroup_size: 32,
            bindings: vec![],
            grid_stride_domains: Vec::new(),
        };
        let multi_grid = DispatchGrid::Direct([
            SymExpr::Const(8),
            SymExpr::Const(1),
            SymExpr::Const(1),
        ]);
        assert!(
            bad_single_root.validate(&multi_grid, [32, 1, 1]).is_err(),
            "SequentialSingleRoot must reject non-[1,1,1] grid"
        );
        assert!(
            bad_single_root.validate(&unit_grid, [32, 1, 1]).is_ok(),
            "SequentialSingleRoot must accept Direct([1,1,1]) grid"
        );
    }

    #[test]
    fn grid_from_parallel_axes_maps_nd_and_linearizes_overflow_into_z() {
        let ax = |id: u32, n: i64| OuterParallelLoop {
            axis: AxisId(id),
            start: SymExpr::Const(0),
            step: SymExpr::Const(1),
            extent: SymExpr::Const(n),
        };
        assert_eq!(
            grid_from_parallel_axes(&[], 1),
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
        );
        assert_eq!(
            grid_from_parallel_axes(&[ax(0, 64)], 1),
            DispatchGrid::Direct([SymExpr::Const(64), SymExpr::Const(1), SymExpr::Const(1)])
        );
        assert_eq!(
            grid_from_parallel_axes(&[ax(0, 64)], 16),
            DispatchGrid::Direct([
                SymExpr::CeilDiv(Box::new(SymExpr::Const(64)), Box::new(SymExpr::Const(16))),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ])
        );
        assert_eq!(
            grid_from_parallel_axes(&[ax(0, 8), ax(1, 32)], 1),
            DispatchGrid::Direct([SymExpr::Const(8), SymExpr::Const(32), SymExpr::Const(1)])
        );
        assert_eq!(
            grid_from_parallel_axes(&[ax(0, 8), ax(1, 32), ax(2, 4)], 1),
            DispatchGrid::Direct([SymExpr::Const(8), SymExpr::Const(32), SymExpr::Const(4)])
        );
        // 4D+ overflow axes (>= 3) are linearized into `grid.z`, skipping `Const(1)`.
        assert_eq!(
            grid_from_parallel_axes(&[ax(0, 8), ax(1, 32), ax(2, 4), ax(3, 1), ax(4, 6)], 1),
            DispatchGrid::Direct([
                SymExpr::Const(8),
                SymExpr::Const(32),
                SymExpr::Mul(Box::new(SymExpr::Const(4)), Box::new(SymExpr::Const(6))),
            ])
        );
    }

    #[test]
    fn choose_block_and_budget_derives_dynamic_block_x_above_128() {
        let target = TargetContext {
            name: "test-large-cta".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 96 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(0)],
                    parallel_output_axes: vec![0],
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        };

        let (block, _budget) =
            choose_block_and_budget(&graph, None, 1, None, &target).expect("dynamic block");
        assert_eq!(
            block,
            [512, 1, 1],
            "large-CTA target should select block_x > 128 dynamically up to 512"
        );

        // Respects explicit `max_block_x` cap (e.g. 256 or 32).
        let (capped, _) =
            choose_block_and_budget(&graph, None, 1, Some(256), &target).expect("capped 256");
        assert_eq!(capped, [256, 1, 1]);

        let (sg_capped, _) =
            choose_block_and_budget(&graph, None, 1, Some(32), &target).expect("capped 32");
        assert_eq!(sg_capped, [32, 1, 1]);
    }

    #[test]
    fn non_standard_reductions_are_not_classified_as_contractions() {
        let acc = ValId(0);
        let acc2 = ValId(1);
        let x = ValId(2);
        let x_alias = ValId(3);
        let y = ValId(4);
        let empty_body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        // 1. Zero carries -> invalid contraction.
        assert!(!is_valid_contraction_for(&[], &empty_body));

        // 2. Multi-carry (`carries.len() == 2`, e.g. online softmax or (sum, sum_sq)) -> invalid.
        let multi_carries = vec![
            (
                acc,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(acc),
            ),
            (
                acc2,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(acc2),
            ),
        ];
        assert!(!is_valid_contraction_for(&multi_carries, &empty_body));

        // 3. Direct self-product `fma(x, x, acc)` (RMSNorm sum-of-squares) -> invalid.
        let rms_carries = vec![(
            acc,
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Fma {
                a: Box::new(PureExpr::Val(x)),
                b: Box::new(PureExpr::Val(x)),
                c: Box::new(PureExpr::Val(acc)),
                dtype: DType::F32,
            },
        )];
        assert!(!is_valid_contraction_for(&rms_carries, &empty_body));

        // 4. `Let`-aliased self-product `x_alias = x; acc + x * x_alias` -> invalid.
        let alias_body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::Let {
                    dst: x_alias,
                    expr: PureExpr::Val(x),
                    dtype: DType::F32,
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let alias_carries = vec![(
            acc,
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(acc)),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(x)),
                    rhs: Box::new(PureExpr::Val(x_alias)),
                    dtype: DType::F32,
                }),
                dtype: DType::F32,
            },
        )];
        assert!(!is_valid_contraction_for(&alias_carries, &alias_body));

        // 5. Genuine bilinear contraction `fma(x, y, acc)` with 1 carry -> valid!
        let valid_carries = vec![(
            acc,
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Fma {
                a: Box::new(PureExpr::Val(x)),
                b: Box::new(PureExpr::Val(y)),
                c: Box::new(PureExpr::Val(acc)),
                dtype: DType::F32,
            },
        )];
        assert!(is_valid_contraction_for(&valid_carries, &empty_body));
    }

    #[test]
    fn served_row_range_resolves_effective_batch_m_and_validates() {
        // Bounded decode, small multi-row, and prefill ranges.
        assert_eq!(
            ScheduleProgramOptions::for_tests()
                .with_row_range(1..2)
                .effective_batch_m(1),
            1
        );
        assert_eq!(
            ScheduleProgramOptions::for_tests()
                .with_row_range(2..9)
                .effective_batch_m(1),
            8
        );
        assert_eq!(
            ScheduleProgramOptions::for_tests()
                .with_row_range(9..129)
                .effective_batch_m(1),
            128
        );
        assert_eq!(
            ScheduleProgramOptions::for_tests()
                .with_row_range(129..2049)
                .effective_batch_m(1),
            2048
        );

        // Open-ended ranges (hi_excl == u64::MAX -> max_rows: None).
        let open_prefill = ScheduleProgramOptions::for_tests().with_row_range(9..u64::MAX);
        assert_eq!(
            open_prefill.row_range,
            Some(ServedRowRange {
                min_rows: 9,
                max_rows: None,
            })
        );
        assert_eq!(open_prefill.effective_batch_m(1), 9);

        let open_multi = ScheduleProgramOptions::for_tests().with_row_range(2..u64::MAX);
        assert_eq!(open_multi.effective_batch_m(1), 2);

        let open_large = ScheduleProgramOptions::for_tests().with_row_range(512..u64::MAX);
        assert_eq!(open_large.effective_batch_m(1), 512);

        let every_row = ScheduleProgramOptions::for_tests().with_row_range(1..u64::MAX);
        assert_eq!(every_row.effective_batch_m(1), 1);

        // Empty range leaves row_range = None and falls back to caller batch_m.
        let empty = ScheduleProgramOptions::for_tests().with_row_range(4..4);
        assert_eq!(empty.row_range, None);
        assert_eq!(empty.effective_batch_m(64), 64);
        assert_eq!(ScheduleProgramOptions::for_tests().effective_batch_m(32), 32);

        // Validation rejects zero min_rows and inverted bounds.
        assert!(
            ServedRowRange {
                min_rows: 0,
                max_rows: Some(4),
            }
            .validate()
            .is_err()
        );
        assert!(
            ServedRowRange {
                min_rows: 8,
                max_rows: Some(4),
            }
            .validate()
            .is_err()
        );
        assert!(
            ServedRowRange {
                min_rows: 1,
                max_rows: Some(1),
            }
            .validate()
            .is_ok()
        );
        assert!(ScheduleProgramOptions::canonical_row_regime_cuts().is_empty());
    }

    #[test]
    fn project_rows_parallel_group_scalar_prefix_schedules_cleanly_on_metal() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::lift::try_lift_entry_with_statics;
        use seismic_loop_ir::AdmitContract;
        use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};

        let strip_native_blocks = |raw: &str| -> String {
            let mut stripped = String::with_capacity(raw.len());
            let mut skipping = false;
            for line in raw.lines() {
                if skipping {
                    if !line.starts_with(' ') && !line.starts_with('\t') && !line.trim().is_empty()
                    {
                        skipping = false;
                    } else {
                        continue;
                    }
                }
                if line.starts_with("native ") || line.starts_with("projection ") {
                    skipping = true;
                    continue;
                }
                stripped.push_str(line);
                stripped.push('\n');
            }
            stripped
        };

        let mut files = Vec::new();
        for (name, text) in [
            (
                "std_matmul.seismic",
                include_str!("../../../../../seismic-std/lib/constructs/matmul.seismic"),
            ),
            (
                "std_rms_norm.seismic",
                include_str!("../../../../../seismic-std/lib/kernels/rms_norm.seismic"),
            ),
            (
                "std_linear.seismic",
                include_str!("../../../../../seismic-std/lib/kernels/linear.seismic"),
            ),
            (
                "std_operand_rows.seismic",
                include_str!("../../../../../seismic-std/lib/kernels/operand_rows.seismic"),
            ),
            (
                "verify_rows.seismic",
                include_str!("../../../../../engine/kernels/kernels/verify_rows.seismic"),
            ),
            (
                "rounding.seismic",
                include_str!("../../../../../engine/kernels/kernels/rounding.seismic"),
            ),
            (
                "functions.seismic",
                include_str!("../../../../../engine/kernels/kernels/functions.seismic"),
            ),
            (
                "dense.seismic",
                include_str!("../../../../../engine/kernels/kernels/dense.seismic"),
            ),
        ] {
            files.push(SourceFile {
                path: name.to_string(),
                text: strip_native_blocks(text),
            });
        }
        let module = check_source(SourceSet::new(files)).expect("check project_rows sources");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "project_rows")
            .expect("project_rows entry");

        let bindings = ElementBindings::new()
            .bind("A", dense(DType::BF16))
            .bind("W", dense(DType::BF16))
            .bind("Y", dense(DType::F32));
        let entry = module
            .entry(info.id, &bindings)
            .expect("instantiate project_rows");

        let target = TargetContext {
            name: "metal".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32768,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_nax_int8: false,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let options = ScheduleProgramOptions::for_tests().with_row_range(1..2);

        let statics: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
            .expect("lift project_rows");
        let artifact = schedule_program_with_options(&prog, &target, caps, &options)
            .expect("project_rows (A=bf16, W=bf16, Y=f32, M=1..2, Metal) must schedule cleanly");
        // The pure-scalar `group * K` / `group * N` prefix inside `for group in 0..G`
        // must fuse into the contraction launch rather than stranding Lane SSA values.
        let kernel_count = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter(|s| matches!(s, crate::StepNode::Kernel(_)))
            .count();
        assert_eq!(
            kernel_count, 3,
            "project_rows (bf16/bf16/f32) must fuse group scalar prefix into contraction (3 kernels: copy, group-linear, scale_rows)"
        );
    }

    #[test]
    fn mftsy8_over_budget_mma_node_rejected_in_scheduler_and_verifier() {
        use seismic_operand::{derive_recipes, BackendTarget, MmaElem, MmaSpec, OperandFormat};

        let nax_bf16 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let metal_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 32,
        };
        let bf16_recipe = derive_recipes(
            &OperandFormat::from_registry_name("bf16").unwrap(),
            metal_caps,
        )
        .into_iter()
        .find(|r| r.mma() == Some(nax_bf16))
        .expect("Metal NAX BF16 recipe");

        let bf16_repr = seismic_lang::registry::dense(DType::BF16);
        let a_tid = seismic_loop_ir::TensorId(0);
        let b_tid = seismic_loop_ir::TensorId(1);
        let prog = seismic_loop_ir::LoopProgram {
            source_hash: 0,
            admit: seismic_loop_ir::AdmitContract::Standard,
            params: vec![],
            tensors: vec![
                seismic_loop_ir::TensorDecl {
                    id: a_tid,
                    role: seismic_loop_ir::TensorRole::Input,
                    view: seismic_loop_ir::PhysicalView {
                        storage: seismic_loop_ir::StorageId(0),
                        generation: 0,
                        extents: vec![SymExpr::Const(64), SymExpr::Const(128)],
                        strides: vec![SymExpr::Const(128), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        decoded_dtype: DType::BF16,
                        repr: bf16_repr,
                        access: seismic_loop_ir::StorageAccess::DeviceRead,
                        slab: None,
                    },
                },
                seismic_loop_ir::TensorDecl {
                    id: b_tid,
                    role: seismic_loop_ir::TensorRole::Input,
                    view: seismic_loop_ir::PhysicalView {
                        storage: seismic_loop_ir::StorageId(1),
                        generation: 0,
                        extents: vec![SymExpr::Const(64), SymExpr::Const(128)],
                        strides: vec![SymExpr::Const(128), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        decoded_dtype: DType::BF16,
                        repr: bf16_repr,
                        access: seismic_loop_ir::StorageAccess::DeviceRead,
                        slab: None,
                    },
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: crate::WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            result: seismic_loop_ir::RegionValue::Tuple(vec![]),
            use_edges: vec![],
            work_domains: vec![seismic_loop_ir::WorkDomainRecord {
                id: crate::WorkDomainId(0),
                kind: seismic_loop_ir::WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: seismic_loop_ir::WorkDomainStatus::Unassigned,
            }],
        };

        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![crate::WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    stmts: vec![],
                    recipes: vec![(a_tid, bf16_recipe.clone()), (b_tid, bf16_recipe)],
                    tile_m: 32,
                    tile_n: 32,
                    tile_k: 32,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![crate::ResultEdge {
                    val: ValId(0),
                    residency: crate::ValueResidency::Shared {
                        smem_offset: 0,
                        layout: seismic_operand::LinearLayoutF2::smem_xor_swizzle_32x4b(),
                    },
                    consumers: vec![],
                }],
            }],
        };
        let tiny_target = TargetContext {
            name: "metal-tiny-smem".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32 * 32 * 4 - 16, // 16 B below epilogue stage requirement
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32768,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![nax_bf16],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let budget = crate::ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(64),
        };
        let coord_map = crate::ScheduledCoordinateMap {
            root_mode: crate::RootExecutionMode::CooperativeTiled,
            subgroup_size: 64,
            bindings: vec![],
            grid_stride_domains: vec![],
        };
        let mut builder = crate::PlanBuilder::new(&prog, tiny_target.clone());
        let err = push_scheduled_kernel(
            &mut builder,
            graph.clone(),
            crate::DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(2), SymExpr::Const(1)]),
            [128, 1, 1],
            budget,
            1,
            None,
            None,
            coord_map.clone(),
            &tiny_target,
            metal_caps,
            &TargetPhysics::reference_for_tests(),
        )
        .expect_err("over-budget MMA Contract node must never be committed with tile_pipeline=None");
        assert!(
            format!("{err:?}").contains("priced TilePipelineSpec"),
            "expected priced TilePipelineSpec error, got: {err:?}"
        );

        // Also verify `PlanBuilder::finish` / `verify_artifact` rejects a committed MMA node with `tile_pipeline: None`.
        let mut builder2 = crate::PlanBuilder::new(&prog, tiny_target);
        builder2
            .push_kernel_with_pipeline(
                graph,
                crate::DispatchGrid::Direct([
                    SymExpr::Const(2),
                    SymExpr::Const(2),
                    SymExpr::Const(1),
                ]),
                [128, 1, 1],
                budget,
                None,
                crate::KernelSyncProtocol::default(),
                None,
                coord_map,
                None,
            )
            .expect("push raw unpriced kernel");
        let verr = builder2
            .finish(crate::PlanOptimality::AnalyticalHeuristic { stages: 1 })
            .expect_err("verify_artifact must reject committed MMA Contract without TilePipelineSpec");
        assert!(
            verr.contains("TilePipelineSpec"),
            "expected TilePipelineSpec verifier error, got: {verr}"
        );
    }

    #[test]
    fn push_scheduled_kernel_wires_pdl_contract_for_single_wave_only() {
        let dom = WorkDomainId(0);
        let empty_block = Block {
            scope: ControlScopeId(0),
            domain: dom,
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };
        let prog = seismic_loop_ir::LoopProgram {
            source_hash: 0,
            admit: seismic_loop_ir::AdmitContract::Standard,
            params: vec![],
            tensors: vec![],
            body: empty_block.clone(),
            result: seismic_loop_ir::RegionValue::Tuple(vec![]),
            use_edges: vec![],
            work_domains: vec![seismic_loop_ir::WorkDomainRecord {
                id: dom,
                kind: seismic_loop_ir::WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: seismic_loop_ir::WorkDomainStatus::Unassigned,
            }],
        };
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![dom],
                kind: ScheduledNodeKind::ControlOrScalar { block: empty_block },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        };
        let target = TargetContext {
            name: "cuda-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_bf16: true,
                has_dp4a: true,
                has_nvfp4_mma: true,
            },
            batch_m: 1,
        };
        let budget = crate::ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        };
        let coord_map = crate::ScheduledCoordinateMap {
            root_mode: crate::RootExecutionMode::CooperativeTiled,
            subgroup_size: 32,
            bindings: vec![],
            grid_stride_domains: vec![],
        };
        let mut physics_pdl = TargetPhysics::reference_for_tests();
        physics_pdl.has_pdl = true;
        physics_pdl.num_sms = 170;

        // 1. Single-wave grid (170 CTAs <= 170 SMs * 2 CTAs/SM) with has_pdl=true -> Some(PdlKernelContract).
        let mut b_single = crate::PlanBuilder::new(&prog, target.clone());
        let id_single = push_scheduled_kernel(
            &mut b_single,
            graph.clone(),
            crate::DispatchGrid::Direct([SymExpr::Const(170), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            budget,
            budget.min_ctas_per_sm,
            None,
            None,
            coord_map.clone(),
            &target,
            caps,
            &physics_pdl,
        )
        .expect("single-wave kernel push");
        let art_single = b_single
            .finish(crate::PlanOptimality::AnalyticalHeuristic { stages: 1 })
            .expect("single-wave artifact verifies");
        let crate::StepNode::Kernel(k_single) = &art_single.step_graph().nodes()[id_single.0] else {
            panic!("expected kernel node");
        };
        let pdl = k_single
            .sync_protocol()
            .pdl
            .as_ref()
            .expect("single-wave kernel on has_pdl=true must carry PdlKernelContract");
        assert_eq!(pdl.role, crate::PdlRole::PrimaryAndSecondary);
        assert_eq!(pdl.producer_waves, Some(1));
        assert!(pdl.launch_post_dominated_by_exit);
        assert!(pdl.wait_dominates_primary_reads);

        // 2. Multi-wave grid (341 CTAs > 170 * 2) with has_pdl=true -> None.
        let mut b_multi = crate::PlanBuilder::new(&prog, target.clone());
        let id_multi = push_scheduled_kernel(
            &mut b_multi,
            graph.clone(),
            crate::DispatchGrid::Direct([SymExpr::Const(341), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            budget,
            budget.min_ctas_per_sm,
            None,
            None,
            coord_map.clone(),
            &target,
            caps,
            &physics_pdl,
        )
        .expect("multi-wave kernel push");
        let art_multi = b_multi
            .finish(crate::PlanOptimality::AnalyticalHeuristic { stages: 1 })
            .expect("multi-wave artifact verifies");
        let crate::StepNode::Kernel(k_multi) = &art_multi.step_graph().nodes()[id_multi.0] else {
            panic!("expected kernel node");
        };
        assert!(
            k_multi.sync_protocol().pdl.is_none(),
            "multi-wave grid must not attach PdlKernelContract"
        );

        // 3. Single-wave grid with has_pdl=false -> None.
        let mut physics_no_pdl = physics_pdl;
        physics_no_pdl.has_pdl = false;
        let mut b_off = crate::PlanBuilder::new(&prog, target.clone());
        let id_off = push_scheduled_kernel(
            &mut b_off,
            graph,
            crate::DispatchGrid::Direct([SymExpr::Const(64), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            budget,
            budget.min_ctas_per_sm,
            None,
            None,
            coord_map,
            &target,
            caps,
            &physics_no_pdl,
        )
        .expect("no-pdl kernel push");
        let art_off = b_off
            .finish(crate::PlanOptimality::AnalyticalHeuristic { stages: 1 })
            .expect("no-pdl artifact verifies");
        let crate::StepNode::Kernel(k_off) = &art_off.step_graph().nodes()[id_off.0] else {
            panic!("expected kernel node");
        };
        assert!(
            k_off.sync_protocol().pdl.is_none(),
            "has_pdl=false must not attach PdlKernelContract"
        );
    }

    #[test]
    fn precision_gate_forbids_i8_activation_quant_under_exact_and_admits_fidelity_margin() {
        use seismic_lang::precision::{Limit, PrecisionContract, PrecisionPolicy, Tolerance};

        assert!(!PrecisionPolicy::Exact.allows_i8_activation_quant());
        assert!(PrecisionPolicy::Unconstrained.allows_i8_activation_quant());
        assert!(PrecisionPolicy::bounded(Tolerance {
            absolute: Limit::new(1e-3).unwrap(),
            relative: Limit::new(2e-2).unwrap(),
            relative_floor: Limit::ZERO,
            ulps: None,
        })
        .allows_i8_activation_quant());

        let std_opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
        assert!(std_opts.effective_admit_quantized_act_i8(AdmitContract::Standard));
        assert!(!std_opts.effective_admit_quantized_act_i8(AdmitContract::Exact));

        let exact_opts = ScheduleProgramOptions::for_tests()
            .with_admit_quantized_act_i8(true)
            .with_precision(PrecisionContract::Exact);
        assert!(!exact_opts.effective_admit_quantized_act_i8(AdmitContract::Standard));
        assert!(!exact_opts.effective_admit_quantized_act_i8(AdmitContract::Exact));
    }

    #[test]
    fn md548w5_infeasible_required_min_ctas_is_rejected_while_opportunistic_boost_clamps() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_loop_ir::{lift_entry, AdmitContract, SymExpr};
        use seismic_operand::{BackendTarget, TargetCapabilities};

        let target = crate::TargetContext {
            name: "cuda-sm120-md548w5".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };

        let physics = TargetPhysics::reference_for_tests();

        // 1. Direct ResourceBudget::reconcile_min_ctas_per_sm check:
        //    48 KiB SMEM allows at most floor(96 / 48) = 2 CTAs/SM.
        //    An explicit required floor of 4 MUST be rejected (never silently lowered to 2).
        let mut infeasible = crate::ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 48 * 1024,
            min_ctas_per_sm: 4,
            required_subgroup_size: Some(32),
        };
        let err = infeasible
            .reconcile_min_ctas_per_sm(128, 4, &target, &physics)
            .expect_err("infeasible explicit required_min_ctas_per_sm=4 must be rejected");
        assert!(
            err.contains("required min_ctas_per_sm 4 is infeasible"),
            "unexpected error: {err}"
        );
        assert_eq!(
            infeasible.min_ctas_per_sm, 4,
            "failed reconciliation must not silently mutate min_ctas_per_sm"
        );

        //    32 KiB SMEM allows at most floor(96 / 32) = 3 CTAs/SM.
        //    An opportunistic occupancy boost (6 CTAs/SM) above explicit floor 2
        //    clamps cleanly to 3.
        let mut boosted = crate::ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 32 * 1024,
            min_ctas_per_sm: 6,
            required_subgroup_size: Some(32),
        };
        boosted
            .reconcile_min_ctas_per_sm(128, 2, &target, &physics)
            .expect("opportunistic boost above feasible required floor must clamp cleanly");
        assert_eq!(boosted.min_ctas_per_sm, 3);

        //    mk2vs4 #1: 1024-thread (32-warp) CTA on a 48-warp SM can fit at most
        //    floor(48 / 32) = 1 resident CTA/SM even when SMEM and registers allow 2+.
        let mut warp_bound = crate::ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        };
        assert_eq!(
            warp_bound.max_feasible_ctas_per_sm(1024, &target, &physics),
            1,
            "1024-thread CTA on 48-warp SM must report max_feasible_ctas_per_sm == 1"
        );
        warp_bound
            .reconcile_min_ctas_per_sm(1024, 2, &target, &physics)
            .expect_err("1024-thread CTA on 48-warp SM must reject required_min_ctas_per_sm == 2");
        warp_bound
            .reconcile_min_ctas_per_sm(1024, 1, &target, &physics)
            .expect("opportunistic boost of 2 on 1024-thread CTA must clamp to 1");
        assert_eq!(warp_bound.min_ctas_per_sm, 1);

        // 2. End-to-end push_scheduled_kernel check (the driver/mod.rs:817 path that
        //    previously passed floor=1 and silently lowered explicit options.min_ctas_per_sm):
        let src = r#"
fn md548w5_noop[N](x: &tensor[N] f32, y: &mut tensor[N] f32):
    parallel for i in 0..N:
        y[i] = x[i]
"#;
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "md548w5_noop.seismic".into(),
            text: src.to_string(),
        }]))
        .expect("check md548w5_noop");
        let entry = module
            .entry(module.entries()[0].id, &ElementBindings::new())
            .expect("instantiate md548w5_noop");
        let prog = lift_entry(&entry, AdmitContract::Standard);
        let graph = crate::ScheduledGraph {
            nodes: vec![crate::ScheduledNode {
                work_domains: prog.work_domains.iter().map(|wd| wd.id).collect(),
                kind: crate::ScheduledNodeKind::ControlOrScalar {
                    block: seismic_loop_ir::Block {
                        scope: seismic_loop_ir::ControlScopeId(0),
                        domain: crate::WorkDomainId(0),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
                mapping: crate::ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        };
        let coord_map = crate::ScheduledCoordinateMap {
            root_mode: crate::RootExecutionMode::CooperativeTiled,
            subgroup_size: 32,
            bindings: vec![],
            grid_stride_domains: vec![],
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let physics = TargetPhysics::reference_for_tests();

        let mut b_reject = crate::PlanBuilder::new(&prog, target.clone());
        let push_err = push_scheduled_kernel(
            &mut b_reject,
            graph.clone(),
            crate::DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            infeasible,
            4,
            None,
            None,
            coord_map.clone(),
            &target,
            caps,
            &physics,
        )
        .expect_err("push_scheduled_kernel must reject infeasible explicit required_min_ctas_per_sm=4");
        assert!(
            format!("{push_err:?}").contains("required min_ctas_per_sm 4 is infeasible"),
            "unexpected push error: {push_err:?}"
        );

        let mut b_clamp = crate::PlanBuilder::new(&prog, target.clone());
        let id = push_scheduled_kernel(
            &mut b_clamp,
            graph,
            crate::DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)]),
            [128, 1, 1],
            crate::ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 32 * 1024,
                min_ctas_per_sm: 6,
                required_subgroup_size: Some(32),
            },
            2,
            None,
            None,
            coord_map,
            &target,
            caps,
            &physics,
        )
        .expect("opportunistic boost must clamp cleanly to 3 CTAs/SM");
        let art = b_clamp
            .finish(crate::PlanOptimality::AnalyticalHeuristic { stages: 1 })
            .expect("clamped artifact verifies");
        let crate::StepNode::Kernel(k) = &art.step_graph().nodes()[id.0] else {
            panic!("expected kernel node");
        };
        assert_eq!(k.budget().min_ctas_per_sm, 3);
        assert_eq!(
            k.required_min_ctas_per_sm(),
            2,
            "ScheduledKernel must retain explicit required_min_ctas_per_sm floor separately from opportunistic min_ctas_per_sm"
        );
    }
}

