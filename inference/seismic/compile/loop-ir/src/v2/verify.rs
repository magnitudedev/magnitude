//! Structural invariant verifier for Seismic v2 [`LoopProgramV2`].
//!
//! Zero heuristics: every check enforces a hard structural, lexical-scoping,
//! typestate-linearity, or algebraic-certificate invariant. Malformed IR is
//! rejected with structured [`VerifyError`] diagnostics before any scheduling,
//! codegen, or interpretation pass runs.

use std::collections::{HashMap, HashSet};
use std::fmt;

use seismic_lang::precision::ObservableTarget;
use seismic_lang::types::DType;
use seismic_lang::v2::contract::PruneRule as LangPruneRule;

use crate::{
    AxisId, PureBinaryOp, PureExpr, RegionParam, RegionValue, StmtId, SymExpr, TensorId, ValId,
    WorkDomainId,
};

use super::{
    BlockV2, CertifiedLaw, ContractSpec, IterationDomain, LeaseValId, LoopProgramV2, MemoryEffect,
    MemoryScope, PruneCert, RecurrenceLaw, ReduceOutput, RingDrainingArm, RingId, RingReadyArm,
    StmtV2, ViewDeclV2,
};

/// Structural IR invariant violation detected by [`verify_program_v2`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    DuplicateView(TensorId),
    DuplicateRing(RingId),
    DuplicateWorkDomain(WorkDomainId),
    DuplicateStmtId(StmtId),
    UnknownWorkDomain {
        context: String,
        domain: WorkDomainId,
    },
    UnknownTensor {
        context: String,
        tensor: TensorId,
    },
    UnknownVal {
        context: String,
        val: ValId,
    },
    UnknownAxis {
        context: String,
        axis: AxisId,
    },
    UnknownRing {
        stmt: StmtId,
        ring: RingId,
    },
    /// A `ready_views` or `item_views` tensor escaped its owning `RingReadyArm` or `RingStream::item_body`.
    ReadyViewEscaped {
        context: String,
        tensor: TensorId,
    },
    /// `RingPeek` must always carry `MemoryEffect::AcquireRead`.
    RingPeekNotAcquireRead {
        stmt: StmtId,
        actual: MemoryEffect,
    },
    /// A linear `LeaseValId` was referenced when unbound or already consumed.
    LeaseNotAvailable {
        stmt: StmtId,
        lease: LeaseValId,
        reason: String,
    },
    /// A linear `LeaseValId` was used with the wrong `RingId`.
    LeaseRingMismatch {
        stmt: StmtId,
        lease: LeaseValId,
        expected: RingId,
        actual: RingId,
    },
    /// A linear `LeaseValId` was in the wrong typestate for this ring operation.
    LeaseWrongState {
        stmt: StmtId,
        lease: LeaseValId,
        expected: &'static str,
        actual: &'static str,
    },
    /// A `Draining` lease was not consumed by `RingDrain` before its arm exited.
    UnconsumedDrainingLease {
        stmt: StmtId,
        lease: LeaseValId,
    },
    /// A linear `InFlight` / `Ready` / `Draining` lease exited scope without being consumed.
    UnconsumedLease {
        context: String,
        lease: LeaseValId,
        state: &'static str,
    },
    /// A `LeaseValId` was bound while an active binding with the same ID was already in scope.
    LeaseShadowed {
        context: String,
        lease: LeaseValId,
    },
    /// An outer linear lease was consumed inside a loop body (which may run 0 or N times).
    LeaseConsumedInLoop {
        stmt: StmtId,
        lease: LeaseValId,
    },
    /// `If` or ring-branch arms disagreed on whether an outer linear lease was consumed.
    AsymmetricLeaseConsumption {
        stmt: StmtId,
        lease: LeaseValId,
    },
    /// Write to a read-only view (`DeviceRead`, `HostRead`, read-only `Slab`, or `LazyTable`).
    WriteToReadOnlyView {
        context: String,
        tensor: TensorId,
    },
    /// Tensor access rank did not match the declared physical view rank.
    RankMismatch {
        context: String,
        tensor: TensorId,
        expected: usize,
        actual: usize,
    },
    /// Scalar dtype incompatible with declared tensor/expression dtype.
    DTypeMismatch {
        context: String,
        expected: DType,
        actual: DType,
    },
    /// Parallel `Store` inside `ParFor` is not provably disjoint across enclosing parallel axes.
    ParForNonDisjointWrite {
        stmt: StmtId,
        tensor: TensorId,
        missing_axis: AxisId,
    },
    /// Parallel `Store` collides within a packed view's `WriteGranularity`.
    WriteGranularityViolation {
        stmt: StmtId,
        tensor: TensorId,
        packed_axis: usize,
    },
    /// `ContractSpec.outputs` must be non-empty.
    ContractEmptyOutputs {
        stmt: StmtId,
    },
    /// `ContractSpec.k_axes` must be non-empty.
    ContractEmptyKAxes {
        stmt: StmtId,
    },
    /// `ContractOperand.input_transform` has invalid `group_size == 0` or unknown source view.
    ContractInvalidInputTransform {
        stmt: StmtId,
        reason: String,
    },
    /// `Reduce.outputs` must be non-empty and match the reduction law.
    ReduceInvalidOutputs {
        stmt: StmtId,
        reason: String,
    },
    /// `Reduce` with `PruneCert` violated pre-prune or component-coverage invariants.
    ReduceInvalidPrune {
        stmt: StmtId,
        reason: String,
    },
    /// `Publish.tensors` must be non-empty.
    PublishEmptyTensors {
        stmt: StmtId,
    },
    /// `Collective` violated peer-rank, scope, or rank-set invariants.
    InvalidCollective {
        stmt: StmtId,
        reason: String,
    },
    /// `ExactFloorSet` referenced an `ObservableTarget` that does not exist in the program.
    InvalidExactFloorTarget {
        target: ObservableTarget,
        reason: String,
    },
    /// `UseEdge` referenced a non-existent consumer `StmtId` or undefined `ValId`.
    InvalidUseEdge {
        consumer: StmtId,
        val: ValId,
        reason: String,
    },
    /// `RingReadyArm` or `RingStream` attempted to rebind a globally visible view as a ring-scoped view.
    RingViewShadowsGlobal {
        stmt: StmtId,
        tensor: TensorId,
    },
    /// `ParFor` or `SeqFor` has an empty axes list.
    EmptyLoopAxes {
        stmt: StmtId,
    },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VerifyError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeaseTypestate {
    InFlight,
    Ready,
    Draining,
    Consumed,
}

impl LeaseTypestate {
    const fn name(self) -> &'static str {
        match self {
            Self::InFlight => "InFlight",
            Self::Ready => "Ready",
            Self::Draining => "Draining",
            Self::Consumed => "Consumed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LeaseBinding {
    ring: RingId,
    state: LeaseTypestate,
    loop_depth: usize,
}

#[derive(Clone)]
struct VerifyScope {
    vals: HashSet<ValId>,
    val_dtypes: HashMap<ValId, DType>,
    /// Values derived from `DivRem` (non-injective for `ParFor` disjointness).
    non_injective_vals: HashSet<ValId>,
    /// Injective `ParFor` axes propagated through `Let` and `Load` (e.g. certified unique lookup
    /// tables `dst = destinations[row]`).
    val_injective_axes: HashMap<ValId, HashSet<AxisId>>,
    /// Injective `ParFor` axes inherited by inner loop axes over disjoint per-lane domains
    /// (e.g. `for row in segments[slot]` where `disjoint_segments(segments)`).
    axis_injective_axes: HashMap<AxisId, HashSet<AxisId>>,
    /// All axes referenced in the definition of each `ValId` (used for `If`-owner guards).
    val_all_axes: HashMap<ValId, HashSet<AxisId>>,
    /// `DivRem` definitions `(is_rem, lhs, rhs)` so bijective `(x / D, x % D)` pairs recover `x`.
    divrem_defs: HashMap<ValId, (bool, PureExpr, PureExpr)>,
    axes: HashSet<AxisId>,
    /// Active enclosing `ParFor` axes (outermost to innermost).
    par_axes: Vec<AxisId>,
    /// Local scratches allocated inside the innermost `ParFor` (thread-private).
    par_local_scratches: HashSet<TensorId>,
    tensors: HashSet<TensorId>,
    leases: HashMap<LeaseValId, LeaseBinding>,
    loop_depth: usize,
}

struct Verifier<'a> {
    program: &'a LoopProgramV2,
    declared_views: HashMap<TensorId, &'a ViewDeclV2>,
    declared_rings: HashSet<RingId>,
    declared_domains: HashSet<WorkDomainId>,
    lease_returns: HashSet<LeaseValId>,
    /// All tensors ever introduced as `ready_views` or `item_views` anywhere in the program.
    all_ring_scoped_views: HashSet<TensorId>,
    seen_stmts: HashSet<StmtId>,
    all_defined_vals: HashSet<ValId>,
    seen_checkpoints: HashSet<ObservableTarget>,
    errors: Vec<VerifyError>,
}

/// Verify all structural, SSA-scoping, linear-lease, and pruning invariants of `program`.
pub fn verify_program_v2(program: &LoopProgramV2) -> Result<(), Vec<VerifyError>> {
    let mut v = Verifier {
        program,
        declared_views: HashMap::new(),
        declared_rings: HashSet::new(),
        declared_domains: HashSet::new(),
        lease_returns: program.lease_returns.iter().copied().collect(),
        all_ring_scoped_views: HashSet::new(),
        seen_stmts: HashSet::new(),
        all_defined_vals: HashSet::new(),
        seen_checkpoints: HashSet::new(),
        errors: Vec::new(),
    };

    // 1. Collect declarations and check uniqueness.
    for decl in &program.views {
        let id = match decl {
            ViewDeclV2::Physical { id, .. } | ViewDeclV2::LazyTable { id, .. } => *id,
        };
        if v.declared_views.insert(id, decl).is_some() {
            v.errors.push(VerifyError::DuplicateView(id));
        }
    }
    for (ring_id, _) in &program.rings {
        if !v.declared_rings.insert(*ring_id) {
            v.errors.push(VerifyError::DuplicateRing(*ring_id));
        }
    }
    for wd in &program.work_domains {
        if !v.declared_domains.insert(wd.id) {
            v.errors.push(VerifyError::DuplicateWorkDomain(wd.id));
        }
    }

    // Pre-pass: collect all ring-scoped views (`ready_views` / `item_views`) so any
    // out-of-scope reference is classified specifically as `ReadyViewEscaped`.
    v.collect_ring_scoped_views(&program.body);

    // 2. Initialize root scope from `program.params` and declared views.
    let mut root_scope = VerifyScope {
        vals: HashSet::new(),
        val_dtypes: HashMap::new(),
        non_injective_vals: HashSet::new(),
        val_injective_axes: HashMap::new(),
        axis_injective_axes: HashMap::new(),
        val_all_axes: HashMap::new(),
        divrem_defs: HashMap::new(),
        axes: HashSet::new(),
        par_axes: Vec::new(),
        par_local_scratches: HashSet::new(),
        tensors: HashSet::new(),
        leases: HashMap::new(),
        loop_depth: 0,
    };

    for &tid in v.declared_views.keys() {
        // A tensor declared in `program.views` that is also a ring-scoped view
        // is NOT globally accessible outside its owning `Ready`/`Stream` arm.
        if !v.all_ring_scoped_views.contains(&tid) {
            root_scope.tensors.insert(tid);
        }
    }

    for param in &program.params {
        match param {
            RegionParam::Scalar(val, dt) => {
                root_scope.vals.insert(*val);
                root_scope.val_dtypes.insert(*val, *dt);
                v.all_defined_vals.insert(*val);
            }
            RegionParam::Tensor(tid) => {
                if !v.declared_views.contains_key(tid) {
                    v.errors.push(VerifyError::UnknownTensor {
                        context: "program.params".into(),
                        tensor: *tid,
                    });
                } else if v.all_ring_scoped_views.contains(tid) {
                    v.errors.push(VerifyError::ReadyViewEscaped {
                        context: "program.params".into(),
                        tensor: *tid,
                    });
                } else {
                    root_scope.tensors.insert(*tid);
                }
            }
        }
    }

    for &(lease_id, ring_id, state) in &program.lease_params {
        let ts = match state {
            seismic_lang::v2::LeaseState::InFlight | seismic_lang::v2::LeaseState::Streaming => {
                LeaseTypestate::InFlight
            }
            seismic_lang::v2::LeaseState::Ready => LeaseTypestate::Ready,
            seismic_lang::v2::LeaseState::Draining => LeaseTypestate::Draining,
            seismic_lang::v2::LeaseState::Retired => LeaseTypestate::Consumed,
        };
        if root_scope.leases.contains_key(&lease_id) {
            v.errors.push(VerifyError::LeaseShadowed {
                context: "program.lease_params".into(),
                lease: lease_id,
            });
        }
        root_scope.leases.insert(
            lease_id,
            LeaseBinding {
                ring: ring_id,
                state: ts,
                loop_depth: 0,
            },
        );
    }

    // 3. Verify body block.
    v.verify_block(&program.body, &mut root_scope, "program.body");

    // 3b. Enforce linear consumption of ALL leases at program exit (except declared `lease_returns`).
    for (&lease_id, binding) in &root_scope.leases {
        if binding.state != LeaseTypestate::Consumed {
            let is_returned_inflight =
                binding.state == LeaseTypestate::InFlight && v.lease_returns.contains(&lease_id);
            if !is_returned_inflight {
                v.errors.push(VerifyError::UnconsumedLease {
                    context: "program.body".into(),
                    lease: lease_id,
                    state: binding.state.name(),
                });
            }
        }
    }

    // 4. Verify program result references only in-scope values/tensors (no escaped ready views).
    v.check_region_value(&program.result, &root_scope, "program.result");

    // 5. Verify `ExactFloorSet` referenced targets exist.
    for target in &program.exact_floors.exact_targets {
        v.verify_exact_floor_target(target);
    }

    // 6. Verify `use_edges` reference valid consumers and defined values.
    for edge in &program.use_edges {
        if !v.seen_stmts.contains(&edge.consumer) {
            v.errors.push(VerifyError::InvalidUseEdge {
                consumer: edge.consumer,
                val: edge.val,
                reason: "consumer StmtId not found in program".into(),
            });
        }
        if !v.all_defined_vals.contains(&edge.val) {
            v.errors.push(VerifyError::InvalidUseEdge {
                consumer: edge.consumer,
                val: edge.val,
                reason: "ValId never defined in program".into(),
            });
        }
    }

    if v.errors.is_empty() {
        Ok(())
    } else {
        Err(v.errors)
    }
}

impl<'a> Verifier<'a> {
    fn collect_ring_scoped_views(&mut self, block: &BlockV2) {
        for (_, stmt) in &block.stmts {
            match stmt {
                StmtV2::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    self.collect_ring_scoped_views(then_block);
                    self.collect_ring_scoped_views(else_block);
                }
                StmtV2::While {
                    cond_block, body, ..
                } => {
                    self.collect_ring_scoped_views(cond_block);
                    self.collect_ring_scoped_views(body);
                }
                StmtV2::ParFor { body, .. }
                | StmtV2::SeqFor { body, .. }
                | StmtV2::ReduceByIndex { body, .. } => {
                    self.collect_ring_scoped_views(body);
                }
                StmtV2::Contract(spec) => {
                    if let Some(ep) = &spec.epilogue {
                        self.collect_ring_scoped_views(&ep.body);
                    }
                }
                StmtV2::Reduce {
                    pre_prune_body,
                    element_body,
                    ..
                } => {
                    if let Some(pre) = pre_prune_body {
                        self.collect_ring_scoped_views(pre);
                    }
                    self.collect_ring_scoped_views(element_body);
                }
                StmtV2::Scan { law, .. } => {
                    if let RecurrenceLaw::OrderedStep { step_body, .. } = law {
                        self.collect_ring_scoped_views(step_body);
                    }
                }
                StmtV2::RingAwait {
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    ..
                } => {
                    for &t in &ready_arm.ready_views {
                        self.all_ring_scoped_views.insert(t);
                    }
                    self.collect_ring_scoped_views(&ready_arm.body);
                    self.collect_ring_scoped_views(&timed_out_arm.body);
                    self.collect_ring_scoped_views(&cancelled_arm.body);
                }
                StmtV2::RingStream {
                    item_views,
                    item_body,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    ..
                } => {
                    for &t in item_views {
                        self.all_ring_scoped_views.insert(t);
                    }
                    for &t in &ready_arm.ready_views {
                        self.all_ring_scoped_views.insert(t);
                    }
                    self.collect_ring_scoped_views(item_body);
                    self.collect_ring_scoped_views(&ready_arm.body);
                    self.collect_ring_scoped_views(&timed_out_arm.body);
                    self.collect_ring_scoped_views(&cancelled_arm.body);
                }
                _ => {}
            }
        }
    }

    fn check_work_domain(&mut self, domain: WorkDomainId, context: &str) {
        if !self.declared_domains.contains(&domain) {
            self.errors.push(VerifyError::UnknownWorkDomain {
                context: context.to_string(),
                domain,
            });
        }
    }

    fn check_writable_tensor(&mut self, tensor: TensorId, context: &str) {
        if let Some(decl) = self.declared_views.get(&tensor) {
            let writable = match decl {
                ViewDeclV2::Physical { view, .. } => view.access.is_mutable(),
                ViewDeclV2::LazyTable { .. } => false,
            };
            if !writable {
                self.errors.push(VerifyError::WriteToReadOnlyView {
                    context: context.to_string(),
                    tensor,
                });
            }
        }
    }

    fn check_tensor_rank(&mut self, tensor: TensorId, indices_len: usize, context: &str) {
        if let Some(ViewDeclV2::Physical { view, .. }) = self.declared_views.get(&tensor) {
            if !view.extents.is_empty() && indices_len != view.extents.len() {
                self.errors.push(VerifyError::RankMismatch {
                    context: context.to_string(),
                    tensor,
                    expected: view.extents.len(),
                    actual: indices_len,
                });
            }
        }
    }

    fn check_dtype_compat(&mut self, expected: DType, actual: DType, context: &str) {
        let ok = match (expected, actual) {
            (DType::Bool, DType::Bool) => true,
            (DType::Bool, _) | (_, DType::Bool) => false,
            (a, b) if a.is_float() == b.is_float() => true,
            _ => false,
        };
        if !ok {
            self.errors.push(VerifyError::DTypeMismatch {
                context: context.to_string(),
                expected,
                actual,
            });
        }
    }

    fn infer_pure_dtype(&self, expr: &PureExpr, scope: &VerifyScope) -> Option<DType> {
        match expr {
            PureExpr::Const(c) => Some(c.dtype()),
            PureExpr::Val(v) => scope.val_dtypes.get(v).copied(),
            PureExpr::Axis(_) | PureExpr::Extent { .. } => Some(DType::I32),
            PureExpr::Unary { dtype, .. }
            | PureExpr::Binary { dtype, .. }
            | PureExpr::Math { dtype, .. }
            | PureExpr::Fma { dtype, .. }
            | PureExpr::RoundTo { dtype, .. }
            | PureExpr::Select { dtype, .. } => Some(*dtype),
            PureExpr::Cast { to, .. } | PureExpr::Bitcast { to, .. } => Some(*to),
        }
    }

    fn bind_lease(
        &mut self,
        lease: LeaseValId,
        ring: RingId,
        state: LeaseTypestate,
        scope: &mut VerifyScope,
        context: &str,
    ) {
        if let Some(existing) = scope.leases.get(&lease) {
            if existing.state != LeaseTypestate::Consumed {
                self.errors.push(VerifyError::LeaseShadowed {
                    context: context.to_string(),
                    lease,
                });
            }
        }
        scope.leases.insert(
            lease,
            LeaseBinding {
                ring,
                state,
                loop_depth: scope.loop_depth,
            },
        );
    }

    fn check_inner_leases_consumed(
        &mut self,
        outer_leases: &HashMap<LeaseValId, LeaseBinding>,
        inner_scope: &VerifyScope,
        context: &str,
    ) {
        for (&lease, binding) in &inner_scope.leases {
            if !outer_leases.contains_key(&lease) && binding.state != LeaseTypestate::Consumed {
                let is_returned_inflight = binding.state == LeaseTypestate::InFlight
                    && self.lease_returns.contains(&lease);
                if !is_returned_inflight {
                    self.errors.push(VerifyError::UnconsumedLease {
                        context: context.to_string(),
                        lease,
                        state: binding.state.name(),
                    });
                }
            }
        }
    }

    fn check_par_store_disjoint_and_granularity(
        &mut self,
        stmt_id: StmtId,
        tensor: TensorId,
        indices: &[PureExpr],
        scope: &VerifyScope,
    ) {
        if scope.par_axes.is_empty() || scope.par_local_scratches.contains(&tensor) {
            return;
        }
        // Collect all axes appearing injectively across `indices` (i.e. NOT multiplied by 0
        // and NOT derived from standalone `DivRem`). Also recover bijective `(x / D, x % D)`
        // quotient-remainder pairs on the same `(lhs, rhs)`.
        let mut injective_axes = HashSet::new();
        let mut seen_divs: Vec<(&PureExpr, &PureExpr)> = Vec::new();
        let mut seen_rems: Vec<(&PureExpr, &PureExpr)> = Vec::new();
        for idx in indices {
            collect_injective_axes(
                idx,
                &scope.non_injective_vals,
                &scope.val_injective_axes,
                &scope.axis_injective_axes,
                &mut injective_axes,
            );
            if let PureExpr::Val(v) = idx {
                if let Some((is_rem, lhs, rhs)) = scope.divrem_defs.get(v) {
                    if *is_rem {
                        seen_rems.push((lhs, rhs));
                    } else {
                        seen_divs.push((lhs, rhs));
                    }
                }
            }
        }
        for (dl, dr) in &seen_divs {
            if seen_rems.iter().any(|(rl, rr)| rl == dl && rr == dr) {
                collect_injective_axes(
                    dl,
                    &scope.non_injective_vals,
                    &scope.val_injective_axes,
                    &scope.axis_injective_axes,
                    &mut injective_axes,
                );
            }
        }
        for &par_ax in &scope.par_axes {
            if !injective_axes.contains(&par_ax) {
                self.errors.push(VerifyError::ParForNonDisjointWrite {
                    stmt: stmt_id,
                    tensor,
                    missing_axis: par_ax,
                });
            }
        }
        // Check `WriteGranularity` packed-axis collision: if a parallel thread writes with
        // a bare `ParFor` axis on a packed axis (`data_word_elems > 1` or `scale_block_elems > 1`),
        // adjacent parallel threads collide on the same physical word/block.
        if let Some(ViewDeclV2::Physical { granularity, .. }) = self.declared_views.get(&tensor) {
            if let Some(pa) = granularity.packed_axis {
                let packed_width = granularity
                    .data_word_elems
                    .max(granularity.scale_block_elems.unwrap_or(1));
                if packed_width > 1 {
                    if let Some(PureExpr::Axis(ax)) = indices.get(pa) {
                        if scope.par_axes.contains(ax) {
                            self.errors.push(VerifyError::WriteGranularityViolation {
                                stmt: stmt_id,
                                tensor,
                                packed_axis: pa,
                            });
                        }
                    }
                }
            }
        }
    }

    fn check_tensor(&mut self, tensor: TensorId, scope: &VerifyScope, context: &str) {
        if scope.tensors.contains(&tensor) {
            return;
        }
        if self.all_ring_scoped_views.contains(&tensor) {
            self.errors.push(VerifyError::ReadyViewEscaped {
                context: context.to_string(),
                tensor,
            });
        } else {
            self.errors.push(VerifyError::UnknownTensor {
                context: context.to_string(),
                tensor,
            });
        }
    }

    fn check_sym_expr(&mut self, expr: &SymExpr, scope: &VerifyScope, context: &str) {
        match expr {
            SymExpr::Const(_) => {}
            SymExpr::Param(v) => {
                if !scope.vals.contains(v) {
                    self.errors.push(VerifyError::UnknownVal {
                        context: context.to_string(),
                        val: *v,
                    });
                }
            }
            SymExpr::Axis(a) => {
                if !scope.axes.contains(a) {
                    self.errors.push(VerifyError::UnknownAxis {
                        context: context.to_string(),
                        axis: *a,
                    });
                }
            }
            SymExpr::Extent { tensor, .. } => self.check_tensor(*tensor, scope, context),
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                self.check_sym_expr(a, scope, context);
                self.check_sym_expr(b, scope, context);
            }
        }
    }

    fn check_pure_expr(&mut self, expr: &PureExpr, scope: &VerifyScope, context: &str) {
        match expr {
            PureExpr::Const(_) => {}
            PureExpr::Val(v) => {
                if !scope.vals.contains(v) {
                    self.errors.push(VerifyError::UnknownVal {
                        context: context.to_string(),
                        val: *v,
                    });
                }
            }
            PureExpr::Axis(a) => {
                if !scope.axes.contains(a) {
                    self.errors.push(VerifyError::UnknownAxis {
                        context: context.to_string(),
                        axis: *a,
                    });
                }
            }
            PureExpr::Extent { tensor, .. } => self.check_tensor(*tensor, scope, context),
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => self.check_pure_expr(arg, scope, context),
            PureExpr::Math { args, .. } => {
                for a in args {
                    self.check_pure_expr(a, scope, context);
                }
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                self.check_pure_expr(lhs, scope, context);
                self.check_pure_expr(rhs, scope, context);
            }
            PureExpr::Fma { a, b, c, .. } => {
                self.check_pure_expr(a, scope, context);
                self.check_pure_expr(b, scope, context);
                self.check_pure_expr(c, scope, context);
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                self.check_pure_expr(cond, scope, context);
                self.check_pure_expr(then_val, scope, context);
                self.check_pure_expr(else_val, scope, context);
            }
        }
    }

    fn check_region_value(&mut self, rv: &RegionValue, scope: &VerifyScope, context: &str) {
        match rv {
            RegionValue::Scalar(e, _) => self.check_pure_expr(e, scope, context),
            RegionValue::Tensor(t) => self.check_tensor(*t, scope, context),
            RegionValue::Tuple(items) => {
                for item in items {
                    self.check_region_value(item, scope, context);
                }
            }
        }
    }

    fn bind_domain(&mut self, dom: &IterationDomain, scope: &mut VerifyScope, context: &str) {
        match dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } => {
                self.check_sym_expr(start, scope, context);
                self.check_sym_expr(end, scope, context);
                self.check_sym_expr(step, scope, context);
                scope.axes.insert(*axis);
            }
            IterationDomain::RaggedRange { axis, start, end } => {
                self.check_pure_expr(start, scope, context);
                self.check_pure_expr(end, scope, context);
                let mut inj = HashSet::new();
                collect_injective_axes(
                    start,
                    &scope.non_injective_vals,
                    &scope.val_injective_axes,
                    &scope.axis_injective_axes,
                    &mut inj,
                );
                collect_injective_axes(
                    end,
                    &scope.non_injective_vals,
                    &scope.val_injective_axes,
                    &scope.axis_injective_axes,
                    &mut inj,
                );
                if !inj.is_empty() {
                    scope.axis_injective_axes.insert(*axis, inj);
                }
                scope.axes.insert(*axis);
            }
            IterationDomain::SpanList {
                axis,
                ranges_tensor,
                outer_indices,
                span_count,
            } => {
                self.check_tensor(*ranges_tensor, scope, context);
                let mut inj = HashSet::new();
                for idx in outer_indices {
                    self.check_pure_expr(idx, scope, context);
                    collect_injective_axes(
                        idx,
                        &scope.non_injective_vals,
                        &scope.val_injective_axes,
                        &scope.axis_injective_axes,
                        &mut inj,
                    );
                }
                if !inj.is_empty() {
                    scope.axis_injective_axes.insert(*axis, inj);
                }
                self.check_sym_expr(span_count, scope, context);
                scope.axes.insert(*axis);
            }
            IterationDomain::Chained {
                ordinal_axis,
                elem_axis,
                source_tag_val,
                segments,
            } => {
                for seg in segments {
                    self.bind_domain(seg, scope, context);
                }
                scope.axes.insert(*ordinal_axis);
                scope.axes.insert(*elem_axis);
                scope.vals.insert(*source_tag_val);
                scope.val_dtypes.insert(*source_tag_val, DType::I32);
                self.all_defined_vals.insert(*source_tag_val);
            }
        }
    }

    fn bind_region_param(&mut self, param: &RegionParam, scope: &mut VerifyScope) {
        match param {
            RegionParam::Scalar(v, dt) => {
                scope.vals.insert(*v);
                scope.val_dtypes.insert(*v, *dt);
                self.all_defined_vals.insert(*v);
            }
            RegionParam::Tensor(t) => {
                scope.tensors.insert(*t);
            }
        }
    }

    fn verify_block(&mut self, block: &BlockV2, scope: &mut VerifyScope, context: &str) {
        self.check_work_domain(block.domain, context);
        for p in &block.params {
            self.bind_region_param(p, scope);
        }
        for &scratch in &block.local_scratches {
            // Close the `local_scratches` bypass of `ReadyViewEscaped` and undeclared tensors!
            if self.all_ring_scoped_views.contains(&scratch) {
                self.errors.push(VerifyError::ReadyViewEscaped {
                    context: format!("{context}.local_scratches"),
                    tensor: scratch,
                });
            } else if !self.declared_views.contains_key(&scratch) {
                self.errors.push(VerifyError::UnknownTensor {
                    context: format!("{context}.local_scratches"),
                    tensor: scratch,
                });
            } else {
                scope.tensors.insert(scratch);
                if !scope.par_axes.is_empty() {
                    scope.par_local_scratches.insert(scratch);
                }
            }
        }
        for (stmt_id, stmt) in &block.stmts {
            if !self.seen_stmts.insert(*stmt_id) {
                self.errors.push(VerifyError::DuplicateStmtId(*stmt_id));
            }
            self.verify_stmt(*stmt_id, stmt, scope);
        }
        for y in &block.yields {
            self.check_region_value(y, scope, &format!("{context}.yields"));
        }
    }

    fn verify_stmt(&mut self, stmt_id: StmtId, stmt: &StmtV2, scope: &mut VerifyScope) {
        let ctx = format!("stmt({stmt_id:?})");
        match stmt {
            StmtV2::Let { dst, dtype, expr } => {
                self.check_pure_expr(expr, scope, &ctx);
                let mut inj = HashSet::new();
                collect_injective_axes(
                    expr,
                    &scope.non_injective_vals,
                    &scope.val_injective_axes,
                    &scope.axis_injective_axes,
                    &mut inj,
                );
                scope.vals.insert(*dst);
                scope.val_dtypes.insert(*dst, *dtype);
                if !inj.is_empty() {
                    scope.val_injective_axes.insert(*dst, inj);
                }
                let mut all_ax = HashSet::new();
                collect_expr_axes(expr, &scope.val_all_axes, &mut all_ax);
                if !all_ax.is_empty() {
                    scope.val_all_axes.insert(*dst, all_ax);
                }
                self.all_defined_vals.insert(*dst);
            }
            StmtV2::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
            } => {
                self.check_pure_expr(lhs, scope, &ctx);
                self.check_pure_expr(rhs, scope, &ctx);
                let mut all_ax = HashSet::new();
                collect_expr_axes(lhs, &scope.val_all_axes, &mut all_ax);
                collect_expr_axes(rhs, &scope.val_all_axes, &mut all_ax);
                if !all_ax.is_empty() {
                    scope.val_all_axes.insert(*dst, all_ax);
                }
                scope
                    .divrem_defs
                    .insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
                scope.vals.insert(*dst);
                scope.val_dtypes.insert(*dst, *dtype);
                scope.non_injective_vals.insert(*dst);
                self.all_defined_vals.insert(*dst);
            }
            StmtV2::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                self.check_tensor(*tensor, scope, &ctx);
                self.check_tensor_rank(*tensor, indices.len(), &ctx);
                if component.is_none() {
                    if let Some(ViewDeclV2::Physical { view, .. }) = self.declared_views.get(tensor)
                    {
                        self.check_dtype_compat(view.decoded_dtype, *dtype, &ctx);
                    }
                }
                let mut inj = HashSet::new();
                for idx in indices {
                    self.check_pure_expr(idx, scope, &ctx);
                    collect_injective_axes(
                        idx,
                        &scope.non_injective_vals,
                        &scope.val_injective_axes,
                        &scope.axis_injective_axes,
                        &mut inj,
                    );
                }
                scope.vals.insert(*dst);
                scope.val_dtypes.insert(*dst, *dtype);
                if !inj.is_empty() {
                    scope.val_injective_axes.insert(*dst, inj);
                }
                self.all_defined_vals.insert(*dst);
            }
            StmtV2::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                self.check_tensor(*tensor, scope, &ctx);
                self.check_writable_tensor(*tensor, &ctx);
                self.check_tensor_rank(*tensor, indices.len(), &ctx);
                if let Some(ViewDeclV2::Physical { view, .. }) = self.declared_views.get(tensor) {
                    if let Some(val_dt) = self.infer_pure_dtype(value, scope) {
                        self.check_dtype_compat(view.decoded_dtype, val_dt, &ctx);
                    }
                }
                for idx in indices {
                    self.check_pure_expr(idx, scope, &ctx);
                }
                self.check_pure_expr(value, scope, &ctx);
                self.check_par_store_disjoint_and_granularity(stmt_id, *tensor, indices, scope);
            }
            StmtV2::Repack {
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                self.check_tensor(*src, scope, &ctx);
                self.check_tensor(*dst, scope, &ctx);
                self.check_writable_tensor(*dst, &format!("{ctx}.dst"));
                for idx in src_batch_indices {
                    self.check_pure_expr(idx, scope, &ctx);
                }
                if let Some(off) = src_byte_offset {
                    self.check_pure_expr(off, scope, &ctx);
                }
                for idx in dst_batch_indices {
                    self.check_pure_expr(idx, scope, &ctx);
                }
                if let Some(ru) = row_unit {
                    self.check_pure_expr(ru, scope, &ctx);
                }
                self.check_pure_expr(k_unit, scope, &ctx);
            }
            StmtV2::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                self.check_pure_expr(cond, scope, &ctx);
                let mut cond_axes = HashSet::new();
                collect_expr_axes(cond, &scope.val_all_axes, &mut cond_axes);
                let mut then_scope = scope.clone();
                then_scope.par_axes.retain(|ax| !cond_axes.contains(ax));
                self.verify_block(then_block, &mut then_scope, &format!("{ctx}.then"));
                self.check_inner_leases_consumed(&scope.leases, &then_scope, &format!("{ctx}.then"));

                let mut else_scope = scope.clone();
                self.verify_block(else_block, &mut else_scope, &format!("{ctx}.else"));
                self.check_inner_leases_consumed(&scope.leases, &else_scope, &format!("{ctx}.else"));

                // Require symmetric consumption of all outer leases across `then` and `else`,
                // and propagate the resulting lease state back into `scope.leases`.
                for (&lease_id, outer_b) in scope.leases.iter_mut() {
                    let then_st = then_scope
                        .leases
                        .get(&lease_id)
                        .map(|b| b.state)
                        .unwrap_or(outer_b.state);
                    let else_st = else_scope
                        .leases
                        .get(&lease_id)
                        .map(|b| b.state)
                        .unwrap_or(outer_b.state);
                    if then_st != else_st {
                        self.errors.push(VerifyError::AsymmetricLeaseConsumption {
                            stmt: stmt_id,
                            lease: lease_id,
                        });
                    }
                    if then_st == LeaseTypestate::Consumed || else_st == LeaseTypestate::Consumed {
                        outer_b.state = LeaseTypestate::Consumed;
                    }
                }

                for (param, then_val, else_val) in joins {
                    self.check_region_value(then_val, &then_scope, &format!("{ctx}.join.then"));
                    self.check_region_value(else_val, &else_scope, &format!("{ctx}.join.else"));
                    self.bind_region_param(param, scope);
                }
            }
            StmtV2::While {
                domain,
                cond_block,
                cond,
                carries,
                body,
            } => {
                self.check_work_domain(*domain, &ctx);
                let mut loop_scope = scope.clone();
                loop_scope.loop_depth += 1;
                for (cid, dt, init, _) in carries {
                    self.check_pure_expr(init, scope, &format!("{ctx}.carry.init"));
                    loop_scope.vals.insert(*cid);
                    loop_scope.val_dtypes.insert(*cid, *dt);
                    self.all_defined_vals.insert(*cid);
                }
                self.verify_block(cond_block, &mut loop_scope, &format!("{ctx}.cond"));
                self.check_pure_expr(cond, &loop_scope, &format!("{ctx}.cond_expr"));
                self.verify_block(body, &mut loop_scope, &format!("{ctx}.body"));
                self.check_inner_leases_consumed(&scope.leases, &loop_scope, &format!("{ctx}.body"));
                for (cid, dt, _, next) in carries {
                    self.check_pure_expr(next, &loop_scope, &format!("{ctx}.carry.next"));
                    scope.vals.insert(*cid);
                    scope.val_dtypes.insert(*cid, *dt);
                }
            }
            StmtV2::Check { cond, .. } => {
                self.check_pure_expr(cond, scope, &ctx);
            }
            StmtV2::Return { value } => {
                self.check_region_value(value, scope, &ctx);
            }
            StmtV2::ParFor { domain, axes, body } => {
                self.check_work_domain(*domain, &ctx);
                if axes.is_empty() {
                    self.errors.push(VerifyError::EmptyLoopAxes { stmt: stmt_id });
                }
                let mut loop_scope = scope.clone();
                loop_scope.loop_depth += 1;
                for ax in axes {
                    self.bind_domain(ax, &mut loop_scope, &ctx);
                    collect_domain_axes(ax, &mut loop_scope.par_axes);
                }
                self.verify_block(body, &mut loop_scope, &format!("{ctx}.body"));
                self.check_inner_leases_consumed(&scope.leases, &loop_scope, &format!("{ctx}.body"));
            }
            StmtV2::SeqFor { domain, axes, body } => {
                self.check_work_domain(*domain, &ctx);
                if axes.is_empty() {
                    self.errors.push(VerifyError::EmptyLoopAxes { stmt: stmt_id });
                }
                let mut loop_scope = scope.clone();
                loop_scope.loop_depth += 1;
                for ax in axes {
                    self.bind_domain(ax, &mut loop_scope, &ctx);
                }
                self.verify_block(body, &mut loop_scope, &format!("{ctx}.body"));
                self.check_inner_leases_consumed(&scope.leases, &loop_scope, &format!("{ctx}.body"));
            }
            StmtV2::ReduceByIndex {
                domain,
                iter_domain,
                dst,
                body,
                ..
            } => {
                self.check_work_domain(*domain, &ctx);
                self.check_tensor(*dst, scope, &ctx);
                self.check_writable_tensor(*dst, &format!("{ctx}.dst"));
                let mut loop_scope = scope.clone();
                loop_scope.loop_depth += 1;
                self.bind_domain(iter_domain, &mut loop_scope, &ctx);
                self.verify_block(body, &mut loop_scope, &format!("{ctx}.body"));
                self.check_inner_leases_consumed(&scope.leases, &loop_scope, &format!("{ctx}.body"));
            }
            StmtV2::Contract(spec) => {
                self.verify_contract(stmt_id, spec, scope);
            }
            StmtV2::Reduce {
                domain,
                iter_domain,
                law,
                pre_prune_body,
                prune,
                element_body,
                outputs,
                ..
            } => {
                self.verify_reduce(
                    stmt_id,
                    *domain,
                    iter_domain,
                    law,
                    pre_prune_body.as_ref(),
                    prune.as_ref(),
                    element_body,
                    outputs,
                    scope,
                );
            }
            StmtV2::Scan {
                domain,
                iter_domain,
                law,
                segment_reset,
                state_in,
                state_out,
                tape_outputs,
                checkpoints,
                ..
            } => {
                self.check_work_domain(*domain, &ctx);
                for s in state_in {
                    self.check_region_value(s, scope, &format!("{ctx}.state_in"));
                }
                let mut scan_scope = scope.clone();
                scan_scope.loop_depth += 1;
                self.bind_domain(iter_domain, &mut scan_scope, &ctx);
                if let Some(reset) = segment_reset {
                    self.check_pure_expr(reset, &scan_scope, &format!("{ctx}.segment_reset"));
                }
                match law {
                    RecurrenceLaw::Rank1Affine {
                        key_dim,
                        value_dim,
                        q,
                        k,
                        v,
                        decay,
                        beta,
                        ..
                    } => {
                        self.check_sym_expr(key_dim, &scan_scope, &ctx);
                        self.check_sym_expr(value_dim, &scan_scope, &ctx);
                        for &t in &[*q, *k, *v, *decay, *beta] {
                            self.check_tensor(t, &scan_scope, &ctx);
                        }
                    }
                    RecurrenceLaw::DiagonalAffine {
                        state_dim,
                        channel_dim,
                        decay,
                        input_proj,
                        output_proj,
                        input,
                        ..
                    } => {
                        self.check_sym_expr(state_dim, &scan_scope, &ctx);
                        self.check_sym_expr(channel_dim, &scan_scope, &ctx);
                        for &t in &[*decay, *input_proj, *output_proj, *input] {
                            self.check_tensor(t, &scan_scope, &ctx);
                        }
                    }
                    RecurrenceLaw::OrderedStep { step_body, .. } => {
                        self.verify_block(step_body, &mut scan_scope, &format!("{ctx}.step_body"));
                        self.check_inner_leases_consumed(
                            &scope.leases,
                            &scan_scope,
                            &format!("{ctx}.step_body"),
                        );
                    }
                }
                for tape in tape_outputs {
                    self.check_tensor(tape.tensor, &scan_scope, &format!("{ctx}.tape"));
                    self.check_writable_tensor(tape.tensor, &format!("{ctx}.tape"));
                    for idx in &tape.indices {
                        self.check_pure_expr(idx, &scan_scope, &format!("{ctx}.tape.idx"));
                    }
                }
                for cp in checkpoints {
                    self.check_tensor(cp.tensor, &scan_scope, &format!("{ctx}.checkpoint"));
                    self.check_writable_tensor(cp.tensor, &format!("{ctx}.checkpoint"));
                    if let Some(stride) = &cp.stride_steps {
                        self.check_sym_expr(stride, &scan_scope, &format!("{ctx}.checkpoint.stride"));
                    }
                    self.seen_checkpoints.insert(cp.target.clone());
                }
                for out_param in state_out {
                    self.bind_region_param(out_param, scope);
                }
            }
            StmtV2::Publish { tensors, .. } => {
                if tensors.is_empty() {
                    self.errors
                        .push(VerifyError::PublishEmptyTensors { stmt: stmt_id });
                }
                for &t in tensors {
                    self.check_tensor(t, scope, &ctx);
                }
            }
            StmtV2::Collective {
                op,
                src,
                dst,
                elem_count,
                ranks,
                peer_rank,
                memory_scope,
                ..
            } => {
                self.check_tensor(*src, scope, &format!("{ctx}.src"));
                self.check_tensor(*dst, scope, &format!("{ctx}.dst"));
                self.check_writable_tensor(*dst, &format!("{ctx}.dst"));
                self.check_sym_expr(elem_count, scope, &format!("{ctx}.elem_count"));
                if op.requires_peer_rank() {
                    if peer_rank.is_none() {
                        self.errors.push(VerifyError::InvalidCollective {
                            stmt: stmt_id,
                            reason: "SendRecv requires peer_rank".into(),
                        });
                    }
                    if matches!(memory_scope, MemoryScope::Cta | MemoryScope::Device) {
                        self.errors.push(VerifyError::InvalidCollective {
                            stmt: stmt_id,
                            reason: format!(
                                "SendRecv requires MultiGpu or System scope, found {memory_scope:?}"
                            ),
                        });
                    }
                } else if peer_rank.is_some() {
                    self.errors.push(VerifyError::InvalidCollective {
                        stmt: stmt_id,
                        reason: format!("group collective {op:?} must not specify peer_rank"),
                    });
                }
                if let Some(peer) = peer_rank {
                    self.check_pure_expr(peer, scope, &format!("{ctx}.peer_rank"));
                }
                let mut seen_ranks = HashSet::new();
                for &r in ranks {
                    if !seen_ranks.insert(r) {
                        self.errors.push(VerifyError::InvalidCollective {
                            stmt: stmt_id,
                            reason: format!("duplicate rank {r:?} in collective rank set"),
                        });
                    }
                }
            }
            StmtV2::RingSignal {
                ring,
                record,
                lane,
                epoch,
                payload_tensors,
                lease_out,
                ..
            } => {
                if !self.declared_rings.contains(ring) {
                    self.errors.push(VerifyError::UnknownRing {
                        stmt: stmt_id,
                        ring: *ring,
                    });
                }
                self.check_pure_expr(record, scope, &format!("{ctx}.record"));
                self.check_pure_expr(lane, scope, &format!("{ctx}.lane"));
                self.check_pure_expr(epoch, scope, &format!("{ctx}.epoch"));
                for &t in payload_tensors {
                    self.check_tensor(t, scope, &format!("{ctx}.payload"));
                }
                self.bind_lease(*lease_out, *ring, LeaseTypestate::InFlight, scope, &ctx);
            }
            StmtV2::RingAwait {
                ring,
                lease_in,
                timeout_cycles,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                if !self.declared_rings.contains(ring) {
                    self.errors.push(VerifyError::UnknownRing {
                        stmt: stmt_id,
                        ring: *ring,
                    });
                }
                if let Some(tc) = timeout_cycles {
                    self.check_pure_expr(tc, scope, &format!("{ctx}.timeout_cycles"));
                }
                self.consume_lease(stmt_id, *ring, *lease_in, LeaseTypestate::InFlight, scope);
                self.verify_ring_arms(
                    stmt_id,
                    *ring,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    joins,
                    scope,
                );
            }
            StmtV2::RingStream {
                domain,
                ring,
                lease_in,
                item_axis,
                item_count,
                item_views,
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                self.check_work_domain(*domain, &ctx);
                if !self.declared_rings.contains(ring) {
                    self.errors.push(VerifyError::UnknownRing {
                        stmt: stmt_id,
                        ring: *ring,
                    });
                }
                self.check_sym_expr(item_count, scope, &format!("{ctx}.item_count"));
                self.consume_lease(stmt_id, *ring, *lease_in, LeaseTypestate::InFlight, scope);

                // Item body has exclusive lexical scope over `item_views` and `item_axis`.
                let mut item_scope = scope.clone();
                item_scope.loop_depth += 1;
                item_scope.axes.insert(*item_axis);
                for &iv in item_views {
                    if scope.tensors.contains(&iv) {
                        self.errors.push(VerifyError::RingViewShadowsGlobal {
                            stmt: stmt_id,
                            tensor: iv,
                        });
                    }
                    item_scope.tensors.insert(iv);
                }
                self.verify_block(item_body, &mut item_scope, &format!("{ctx}.item_body"));
                self.check_inner_leases_consumed(
                    &scope.leases,
                    &item_scope,
                    &format!("{ctx}.item_body"),
                );

                self.verify_ring_arms(
                    stmt_id,
                    *ring,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    joins,
                    scope,
                );
            }
            StmtV2::RingPeek {
                ring,
                record,
                lane,
                epoch,
                status_out,
                ..
            } => {
                let actual = stmt.side_effect();
                if actual != MemoryEffect::AcquireRead {
                    self.errors.push(VerifyError::RingPeekNotAcquireRead {
                        stmt: stmt_id,
                        actual,
                    });
                }
                if !self.declared_rings.contains(ring) {
                    self.errors.push(VerifyError::UnknownRing {
                        stmt: stmt_id,
                        ring: *ring,
                    });
                }
                self.check_pure_expr(record, scope, &format!("{ctx}.record"));
                self.check_pure_expr(lane, scope, &format!("{ctx}.lane"));
                self.check_pure_expr(epoch, scope, &format!("{ctx}.epoch"));
                scope.vals.insert(*status_out);
                scope.val_dtypes.insert(*status_out, DType::U64);
                self.all_defined_vals.insert(*status_out);
            }
            StmtV2::RingRetire { ring, lease_in, .. } => {
                if !self.declared_rings.contains(ring) {
                    self.errors.push(VerifyError::UnknownRing {
                        stmt: stmt_id,
                        ring: *ring,
                    });
                }
                self.consume_lease(stmt_id, *ring, *lease_in, LeaseTypestate::Ready, scope);
            }
            StmtV2::RingDrain { ring, lease_in, .. } => {
                if !self.declared_rings.contains(ring) {
                    self.errors.push(VerifyError::UnknownRing {
                        stmt: stmt_id,
                        ring: *ring,
                    });
                }
                self.consume_lease(stmt_id, *ring, *lease_in, LeaseTypestate::Draining, scope);
            }
        }
    }

    fn consume_lease(
        &mut self,
        stmt_id: StmtId,
        ring: RingId,
        lease: LeaseValId,
        expected: LeaseTypestate,
        scope: &mut VerifyScope,
    ) {
        let Some(binding) = scope.leases.get_mut(&lease) else {
            self.errors.push(VerifyError::LeaseNotAvailable {
                stmt: stmt_id,
                lease,
                reason: "lease is not in scope".into(),
            });
            return;
        };
        if binding.state == LeaseTypestate::Consumed {
            self.errors.push(VerifyError::LeaseNotAvailable {
                stmt: stmt_id,
                lease,
                reason: "linear lease already consumed".into(),
            });
            return;
        }
        if binding.ring != ring {
            self.errors.push(VerifyError::LeaseRingMismatch {
                stmt: stmt_id,
                lease,
                expected: binding.ring,
                actual: ring,
            });
            return;
        }
        if binding.state != expected {
            self.errors.push(VerifyError::LeaseWrongState {
                stmt: stmt_id,
                lease,
                expected: expected.name(),
                actual: binding.state.name(),
            });
            return;
        }
        if binding.loop_depth < scope.loop_depth {
            self.errors.push(VerifyError::LeaseConsumedInLoop {
                stmt: stmt_id,
                lease,
            });
            return;
        }
        binding.state = LeaseTypestate::Consumed;
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_ring_arms(
        &mut self,
        stmt_id: StmtId,
        ring: RingId,
        ready_arm: &RingReadyArm,
        timed_out_arm: &RingDrainingArm,
        cancelled_arm: &RingDrainingArm,
        joins: &[(RegionParam, RegionValue, RegionValue, RegionValue)],
        scope: &mut VerifyScope,
    ) {
        let ctx = format!("stmt({stmt_id:?})");

        // Ready arm: binds `ready_arm.lease_out` as `Ready` and scopes `ready_views` exclusively here.
        let mut ready_scope = scope.clone();
        self.bind_lease(
            ready_arm.lease_out,
            ring,
            LeaseTypestate::Ready,
            &mut ready_scope,
            &format!("{ctx}.ready"),
        );
        let ready_view_set: HashSet<TensorId> = ready_arm.ready_views.iter().copied().collect();
        for &rv in &ready_arm.ready_views {
            if scope.tensors.contains(&rv) {
                self.errors.push(VerifyError::RingViewShadowsGlobal {
                    stmt: stmt_id,
                    tensor: rv,
                });
            }
            ready_scope.tensors.insert(rv);
        }
        self.verify_block(&ready_arm.body, &mut ready_scope, &format!("{ctx}.ready"));
        self.check_inner_leases_consumed(&scope.leases, &ready_scope, &format!("{ctx}.ready"));

        // TimedOut arm: receives `Draining` lease and ZERO `ready_views`.
        let mut timeout_scope = scope.clone();
        self.bind_lease(
            timed_out_arm.lease_out,
            ring,
            LeaseTypestate::Draining,
            &mut timeout_scope,
            &format!("{ctx}.timed_out"),
        );
        self.verify_block(
            &timed_out_arm.body,
            &mut timeout_scope,
            &format!("{ctx}.timed_out"),
        );
        if timeout_scope
            .leases
            .get(&timed_out_arm.lease_out)
            .is_some_and(|b| b.state != LeaseTypestate::Consumed)
        {
            self.errors.push(VerifyError::UnconsumedDrainingLease {
                stmt: stmt_id,
                lease: timed_out_arm.lease_out,
            });
        }
        for (&lease, binding) in &timeout_scope.leases {
            if lease != timed_out_arm.lease_out
                && !scope.leases.contains_key(&lease)
                && binding.state != LeaseTypestate::Consumed
            {
                self.errors.push(VerifyError::UnconsumedLease {
                    context: format!("{ctx}.timed_out"),
                    lease,
                    state: binding.state.name(),
                });
            }
        }

        // Cancelled arm: receives `Draining` lease and ZERO `ready_views`.
        let mut cancel_scope = scope.clone();
        self.bind_lease(
            cancelled_arm.lease_out,
            ring,
            LeaseTypestate::Draining,
            &mut cancel_scope,
            &format!("{ctx}.cancelled"),
        );
        self.verify_block(
            &cancelled_arm.body,
            &mut cancel_scope,
            &format!("{ctx}.cancelled"),
        );
        if cancel_scope
            .leases
            .get(&cancelled_arm.lease_out)
            .is_some_and(|b| b.state != LeaseTypestate::Consumed)
        {
            self.errors.push(VerifyError::UnconsumedDrainingLease {
                stmt: stmt_id,
                lease: cancelled_arm.lease_out,
            });
        }
        for (&lease, binding) in &cancel_scope.leases {
            if lease != cancelled_arm.lease_out
                && !scope.leases.contains_key(&lease)
                && binding.state != LeaseTypestate::Consumed
            {
                self.errors.push(VerifyError::UnconsumedLease {
                    context: format!("{ctx}.cancelled"),
                    lease,
                    state: binding.state.name(),
                });
            }
        }

        // Require symmetric consumption of all outer leases across all 3 arms and propagate.
        for (&lease_id, outer_b) in scope.leases.iter_mut() {
            let r_st = ready_scope
                .leases
                .get(&lease_id)
                .map(|b| b.state)
                .unwrap_or(outer_b.state);
            let t_st = timeout_scope
                .leases
                .get(&lease_id)
                .map(|b| b.state)
                .unwrap_or(outer_b.state);
            let c_st = cancel_scope
                .leases
                .get(&lease_id)
                .map(|b| b.state)
                .unwrap_or(outer_b.state);
            if r_st != t_st || t_st != c_st {
                self.errors.push(VerifyError::AsymmetricLeaseConsumption {
                    stmt: stmt_id,
                    lease: lease_id,
                });
            }
            if r_st == LeaseTypestate::Consumed
                || t_st == LeaseTypestate::Consumed
                || c_st == LeaseTypestate::Consumed
            {
                outer_b.state = LeaseTypestate::Consumed;
            }
        }

        // Joins: `ready_views` MUST NOT escape via join yields either!
        let mut ready_join_scope = ready_scope.clone();
        for rv in &ready_view_set {
            ready_join_scope.tensors.remove(rv);
        }
        for (param, r_val, t_val, c_val) in joins {
            self.check_region_value(r_val, &ready_join_scope, &format!("{ctx}.join.ready"));
            self.check_region_value(t_val, &timeout_scope, &format!("{ctx}.join.timed_out"));
            self.check_region_value(c_val, &cancel_scope, &format!("{ctx}.join.cancelled"));
            self.bind_region_param(param, scope);
        }
    }

    fn verify_contract(&mut self, stmt_id: StmtId, spec: &ContractSpec, scope: &mut VerifyScope) {
        let ctx = format!("contract({stmt_id:?})");
        self.check_work_domain(spec.domain, &ctx);

        if spec.outputs.is_empty() {
            self.errors
                .push(VerifyError::ContractEmptyOutputs { stmt: stmt_id });
        }
        if spec.k_axes.is_empty() {
            self.errors
                .push(VerifyError::ContractEmptyKAxes { stmt: stmt_id });
        }

        let mut contract_scope = scope.clone();
        for ax in spec
            .batch_axes
            .iter()
            .chain(&spec.m_axes)
            .chain(&spec.n_axes)
            .chain(&spec.k_axes)
        {
            self.check_sym_expr(&ax.extent, scope, &ctx);
            contract_scope.axes.insert(ax.axis);
        }

        for (label, op) in [("lhs", &spec.lhs), ("rhs", &spec.rhs)] {
            let op_ctx = format!("{ctx}.{label}");
            self.check_tensor(op.tensor, scope, &op_ctx);
            for &aux in &op.aux_planes {
                self.check_tensor(aux, scope, &format!("{op_ctx}.aux"));
            }
            for idx in &op.access_map {
                self.check_pure_expr(idx, &contract_scope, &format!("{op_ctx}.access_map"));
            }
            if let Some(tr) = op.input_transform {
                if tr.group_size == 0 {
                    self.errors.push(VerifyError::ContractInvalidInputTransform {
                        stmt: stmt_id,
                        reason: format!("{label} input_transform group_size must be > 0"),
                    });
                }
                if !scope.tensors.contains(&tr.source_view) {
                    self.errors.push(VerifyError::ContractInvalidInputTransform {
                        stmt: stmt_id,
                        reason: format!("{label} input_transform source_view {:?} not in scope", tr.source_view),
                    });
                }
            }
        }

        if let Some(ep) = &spec.epilogue {
            let mut ep_scope = contract_scope.clone();
            ep_scope.vals.insert(ep.accum_val);
            self.all_defined_vals.insert(ep.accum_val);
            if let Some(out_t) = ep.output_tensor {
                self.check_tensor(out_t, scope, &format!("{ctx}.epilogue.output_tensor"));
                self.check_writable_tensor(out_t, &format!("{ctx}.epilogue.output_tensor"));
            }
            self.verify_block(&ep.body, &mut ep_scope, &format!("{ctx}.epilogue"));
        }

        for &(val, dt) in &spec.outputs {
            scope.vals.insert(val);
            scope.val_dtypes.insert(val, dt);
            self.all_defined_vals.insert(val);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_reduce(
        &mut self,
        stmt_id: StmtId,
        domain: WorkDomainId,
        iter_domain: &IterationDomain,
        law: &CertifiedLaw,
        pre_prune_body: Option<&BlockV2>,
        prune: Option<&PruneCert>,
        element_body: &BlockV2,
        outputs: &[ReduceOutput],
        scope: &mut VerifyScope,
    ) {
        let ctx = format!("reduce({stmt_id:?})");
        self.check_work_domain(domain, &ctx);

        if outputs.is_empty() {
            self.errors.push(VerifyError::ReduceInvalidOutputs {
                stmt: stmt_id,
                reason: "Reduce.outputs must be non-empty".into(),
            });
        }

        // Law-specific structural checks on `law` operands.
        let mut iter_scope = scope.clone();
        iter_scope.loop_depth += 1;
        self.bind_domain(iter_domain, &mut iter_scope, &ctx);

        self.check_law_references(stmt_id, law, &iter_scope, &ctx);

        // Execute pre_prune_body scope BEFORE prune gate.
        let mut post_pre_scope = iter_scope.clone();
        if let Some(pre) = pre_prune_body {
            self.verify_block(pre, &mut post_pre_scope, &format!("{ctx}.pre_prune"));
            self.check_inner_leases_consumed(
                &scope.leases,
                &post_pre_scope,
                &format!("{ctx}.pre_prune"),
            );
        }

        // Element body runs in `post_pre_scope`.
        let mut elem_scope = post_pre_scope.clone();
        self.verify_block(element_body, &mut elem_scope, &format!("{ctx}.element_body"));
        self.check_inner_leases_consumed(
            &scope.leases,
            &elem_scope,
            &format!("{ctx}.element_body"),
        );

        // Verify PruneCert invariants.
        if let Some(cert) = prune {
            if pre_prune_body.is_none() {
                self.errors.push(VerifyError::ReduceInvalidPrune {
                    stmt: stmt_id,
                    reason: "Reduce with PruneCert requires pre_prune_body to run unconditionally before prune gate".into(),
                });
            }

            if let CertifiedLaw::ProductMonoid { components } = law {
                let n = components.len();
                let mut covered = vec![false; n];
                let mut pre_set = HashSet::new();
                for &idx in &cert.pre_prune_components {
                    if idx >= n {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!("pre_prune_components index {idx} out of bounds for ProductMonoid len {n}"),
                        });
                    } else if !pre_set.insert(idx) {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!("duplicate index {idx} in pre_prune_components"),
                        });
                    } else {
                        covered[idx] = true;
                    }
                }
                let mut id_set = HashSet::new();
                for &idx in &cert.identity_pruned_components {
                    if idx >= n {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!("identity_pruned_components index {idx} out of bounds for ProductMonoid len {n}"),
                        });
                    } else if !id_set.insert(idx) {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!("duplicate index {idx} in identity_pruned_components"),
                        });
                    } else if pre_set.contains(&idx) {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!("component {idx} listed in both pre_prune_components and identity_pruned_components"),
                        });
                    } else {
                        covered[idx] = true;
                    }
                }
                for (idx, is_cov) in covered.iter().enumerate() {
                    if !is_cov {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!(
                                "ProductMonoid component {idx} is not covered by pre_prune_components or identity_pruned_components"
                            ),
                        });
                    }
                }
            }

            match cert.rule {
                LangPruneRule::GumbelPhiloxUpperBound {
                    max_noise_bits,
                    incumbent_component,
                    base_value,
                    bounded_score,
                } => {
                    let max_noise = f32::from_bits(max_noise_bits);
                    if !max_noise.is_finite() {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!(
                                "GumbelPhiloxUpperBound max_noise must be finite, got {max_noise}"
                            ),
                        });
                    }
                    if !post_pre_scope.vals.contains(&base_value) {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!(
                                "GumbelPhiloxUpperBound base_value {base_value:?} must be defined before prune gate (in pre_prune_body or enclosing scope)"
                            ),
                        });
                    }
                    if !elem_scope.vals.contains(&bounded_score) {
                        self.errors.push(VerifyError::ReduceInvalidPrune {
                            stmt: stmt_id,
                            reason: format!(
                                "GumbelPhiloxUpperBound bounded_score {bounded_score:?} not defined in element_body"
                            ),
                        });
                    }
                    if let CertifiedLaw::ProductMonoid { components } = law {
                        if incumbent_component >= components.len() {
                            self.errors.push(VerifyError::ReduceInvalidPrune {
                                stmt: stmt_id,
                                reason: format!(
                                    "incumbent_component {incumbent_component} out of bounds for ProductMonoid len {}",
                                    components.len()
                                ),
                            });
                        } else if !cert.identity_pruned_components.contains(&incumbent_component) {
                            self.errors.push(VerifyError::ReduceInvalidPrune {
                                stmt: stmt_id,
                                reason: format!(
                                    "incumbent_component {incumbent_component} must be in identity_pruned_components"
                                ),
                            });
                        }
                    }
                }
            }
        }

        // Bind outputs into enclosing scope.
        for out in outputs {
            match out {
                ReduceOutput::Scalar { dst, dtype } => {
                    scope.vals.insert(*dst);
                    scope.val_dtypes.insert(*dst, *dtype);
                    self.all_defined_vals.insert(*dst);
                }
                ReduceOutput::Tensor { dst, .. } => {
                    // Tensor outputs can either be pre-declared tensors in scope or newly bound view outputs.
                    if self.all_ring_scoped_views.contains(dst) && !scope.tensors.contains(dst) {
                        self.errors.push(VerifyError::ReadyViewEscaped {
                            context: format!("{ctx}.outputs"),
                            tensor: *dst,
                        });
                    } else {
                        scope.tensors.insert(*dst);
                    }
                }
            }
        }
    }

    fn check_law_references(
        &mut self,
        stmt_id: StmtId,
        law: &CertifiedLaw,
        scope: &VerifyScope,
        ctx: &str,
    ) {
        match law {
            CertifiedLaw::OnlineSoftmaxMerge {
                value_extents,
                pv_value_map,
                sink,
                ..
            } => {
                for ext in value_extents {
                    self.check_sym_expr(ext, scope, ctx);
                }
                if let Some(pv) = pv_value_map {
                    self.check_tensor(pv.value_tensor, scope, ctx);
                    for &aux in &pv.aux_planes {
                        self.check_tensor(aux, scope, ctx);
                    }
                    for idx in &pv.value_access_map {
                        self.check_pure_expr(idx, scope, ctx);
                    }
                    self.check_sym_expr(&pv.head_dim, scope, ctx);
                }
                if let Some(s) = sink {
                    self.check_pure_expr(s, scope, ctx);
                }
            }
            CertifiedLaw::ScatterReduce { dst, indices, .. } => {
                self.check_tensor(*dst, scope, ctx);
                self.check_writable_tensor(*dst, ctx);
                self.check_tensor_rank(*dst, indices.len(), ctx);
                for idx in indices {
                    self.check_pure_expr(idx, scope, ctx);
                }
            }
            CertifiedLaw::ProductMonoid { components } => {
                if components.is_empty() {
                    self.errors.push(VerifyError::ReduceInvalidOutputs {
                        stmt: stmt_id,
                        reason: "ProductMonoid must have at least one component".into(),
                    });
                }
                for c in components {
                    self.check_law_references(stmt_id, c, scope, ctx);
                }
            }
            CertifiedLaw::TopK { k, .. } => {
                if *k == 0 {
                    self.errors.push(VerifyError::ReduceInvalidOutputs {
                        stmt: stmt_id,
                        reason: "TopK k must be >= 1".into(),
                    });
                }
            }
            _ => {}
        }
    }

    fn verify_exact_floor_target(&mut self, target: &ObservableTarget) {
        match target {
            ObservableTarget::MutableParam(idx) => {
                if (*idx as usize) >= self.program.params.len() {
                    self.errors.push(VerifyError::InvalidExactFloorTarget {
                        target: target.clone(),
                        reason: format!(
                            "MutableParam({idx}) out of bounds for {} params",
                            self.program.params.len()
                        ),
                    });
                }
            }
            ObservableTarget::ResultLeaf(path) => {
                let mut cur = &self.program.result;
                for (depth, &idx) in path.iter().enumerate() {
                    match cur {
                        RegionValue::Tuple(items) => {
                            if let Some(next) = items.get(idx as usize) {
                                cur = next;
                            } else {
                                self.errors.push(VerifyError::InvalidExactFloorTarget {
                                    target: target.clone(),
                                    reason: format!(
                                        "ResultLeaf path {path:?} index {idx} at depth {depth} out of bounds for tuple len {}",
                                        items.len()
                                    ),
                                });
                                return;
                            }
                        }
                        RegionValue::Scalar(_, _) | RegionValue::Tensor(_) => {
                            // Top-level single-leaf convention: `ObservableTarget::result(0)` -> `[0]`.
                            if depth == 0 && path.len() == 1 && idx == 0 {
                                return;
                            }
                            self.errors.push(VerifyError::InvalidExactFloorTarget {
                                target: target.clone(),
                                reason: format!(
                                    "ResultLeaf path {path:?} indexes into non-tuple leaf at depth {depth}"
                                ),
                            });
                            return;
                        }
                    }
                }
            }
            ObservableTarget::Checkpoint(_) => {
                if !self.seen_checkpoints.contains(target) {
                    self.errors.push(VerifyError::InvalidExactFloorTarget {
                        target: target.clone(),
                        reason: "Checkpoint target not emitted by any Scan statement".into(),
                    });
                }
            }
        }
    }
}

fn collect_domain_axes(dom: &IterationDomain, out: &mut Vec<AxisId>) {
    match dom {
        IterationDomain::Range { axis, .. }
        | IterationDomain::RaggedRange { axis, .. }
        | IterationDomain::SpanList { axis, .. } => out.push(*axis),
        IterationDomain::Chained {
            ordinal_axis,
            elem_axis,
            ..
        } => {
            out.push(*ordinal_axis);
            out.push(*elem_axis);
        }
    }
}

fn collect_expr_axes(
    expr: &PureExpr,
    val_all_axes: &HashMap<ValId, HashSet<AxisId>>,
    out: &mut HashSet<AxisId>,
) {
    match expr {
        PureExpr::Axis(a) => {
            out.insert(*a);
        }
        PureExpr::Val(v) => {
            if let Some(axes) = val_all_axes.get(v) {
                out.extend(axes.iter().copied());
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => {
            collect_expr_axes(arg, val_all_axes, out);
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_expr_axes(lhs, val_all_axes, out);
            collect_expr_axes(rhs, val_all_axes, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_expr_axes(a, val_all_axes, out);
            collect_expr_axes(b, val_all_axes, out);
            collect_expr_axes(c, val_all_axes, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_expr_axes(a, val_all_axes, out);
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_expr_axes(cond, val_all_axes, out);
            collect_expr_axes(then_val, val_all_axes, out);
            collect_expr_axes(else_val, val_all_axes, out);
        }
        PureExpr::Const(_) | PureExpr::Extent { .. } => {}
    }
}

fn collect_injective_axes(
    expr: &PureExpr,
    non_injective_vals: &HashSet<ValId>,
    val_injective_axes: &HashMap<ValId, HashSet<AxisId>>,
    axis_injective_axes: &HashMap<AxisId, HashSet<AxisId>>,
    out: &mut HashSet<AxisId>,
) {
    match expr {
        PureExpr::Axis(a) => {
            out.insert(*a);
            if let Some(inherited) = axis_injective_axes.get(a) {
                out.extend(inherited.iter().copied());
            }
        }
        PureExpr::Val(v) => {
            if !non_injective_vals.contains(v) {
                if let Some(axes) = val_injective_axes.get(v) {
                    out.extend(axes.iter().copied());
                }
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            collect_injective_axes(arg, non_injective_vals, val_injective_axes, axis_injective_axes, out);
        }
        PureExpr::Binary { op, lhs, rhs, .. } => match op {
            PureBinaryOp::Mul => {
                let lhs_zero = matches!(
                    lhs.as_ref(),
                    PureExpr::Const(c) if c.bits() == 0
                );
                let rhs_zero = matches!(
                    rhs.as_ref(),
                    PureExpr::Const(c) if c.bits() == 0
                );
                if !lhs_zero && !rhs_zero {
                    collect_injective_axes(lhs, non_injective_vals, val_injective_axes, axis_injective_axes, out);
                    collect_injective_axes(rhs, non_injective_vals, val_injective_axes, axis_injective_axes, out);
                }
            }
            PureBinaryOp::Add | PureBinaryOp::Sub => {
                collect_injective_axes(lhs, non_injective_vals, val_injective_axes, axis_injective_axes, out);
                collect_injective_axes(rhs, non_injective_vals, val_injective_axes, axis_injective_axes, out);
            }
            _ => {}
        },
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_injective_axes(a, non_injective_vals, val_injective_axes, axis_injective_axes, out);
            }
        }
        PureExpr::Select {
            then_val, else_val, ..
        } => {
            collect_injective_axes(then_val, non_injective_vals, val_injective_axes, axis_injective_axes, out);
            collect_injective_axes(else_val, non_injective_vals, val_injective_axes, axis_injective_axes, out);
        }
        _ => {}
    }
}
