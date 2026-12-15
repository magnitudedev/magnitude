//! Structural invariant verifier for Seismic [`Computation`].
//!
//! Zero heuristics: every check enforces a hard structural, lexical-scoping,
//! typestate-linearity, or algebraic-certificate invariant. Malformed IR is
//! rejected with structured [`VerifyError`] diagnostics before any scheduling,
//! codegen, or interpretation pass runs.

use std::collections::{HashMap, HashSet};
use std::fmt;

use seismic_lang::precision::ObservableTarget;
use seismic_lang::program::contract::PruneRule as LangPruneRule;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::syntax::ast::UnaryOp;
use seismic_lang::types::DType;

use crate::{
    AxisId, PureBinaryOp, PureExpr, RegionParam, RegionValue, StmtId, SymExpr, TensorId, ValId,
    WorkDomainId,
};

use super::{
    ComputationBlock, CertifiedLaw, ContractSpec, IterationDomain, LeaseValId, Computation, MemoryEffect,
    MemoryScope, PruneCert, RecurrenceLaw, ReduceOutput, RingDrainingArm, RingId, RingReadyArm,
    Statement, ViewDecl,
};

/// Structural IR invariant violation detected by [`verify_computation`].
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
    /// Each outgoing lease must transfer one live InFlight or Ready binding.
    InvalidLeaseReturn(LeaseValId),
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
    /// Write to a read-only view (`DeviceRead`, `HostRead`, or read-only `Slab`).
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

/// Proof-carrying injectivity classification for parallel store disjointness.
#[derive(Clone, Debug)]
enum InjectiveForm {
    /// Contains no enclosing parallel axes.
    Invariant,
    /// Bijective on `axes`; optionally carries the `0..bound step 1` upper bound
    /// (for mixed-radix composition) or a non-wrapping span requirement `(base_bound, factors, dtype)`
    /// verified against `view.extents[dim]` or constant integer bounds at the `Store` site.
    Injective {
        axes: HashSet<AxisId>,
        bound: Option<SymExpr>,
        required_span: Option<(SymExpr, Vec<SymExpr>, DType)>,
    },
    /// Affine scaling `base * stride + inv` by positive/nonzero parallel-invariant factors.
    Scaled {
        axes: HashSet<AxisId>,
        base_bound: Option<SymExpr>,
        dtype: DType,
        const_stride: u128,
        sym_factors: Vec<SymExpr>,
        all_const_factors: bool,
    },
    /// Not provably injective.
    NonInjective,
}

#[derive(Clone)]
struct VerifyScope {
    vals: HashSet<ValId>,
    val_dtypes: HashMap<ValId, DType>,
    /// Pure RHS definitions of `Statement::Let` bindings (for exact `If` axis pinning,
    /// packed-range unpacking, and `WriteGranularity` packet alignment).
    val_defs: HashMap<ValId, PureExpr>,
    /// Values derived from `DivRem` (non-injective unless paired as `(x / D, x % D)`).
    non_injective_vals: HashSet<ValId>,
    /// Injective forms propagated through `Let` and certified `unique_indices` `Load`s.
    val_injective_forms: HashMap<ValId, InjectiveForm>,
    /// Packed `Range` values originating from certified `disjoint_segments` tables
    /// (and `split_at` sub-ranges thereof).
    val_disjoint_range_axes: HashMap<ValId, HashSet<AxisId>>,
    /// Injective `ParFor` axes inherited by inner loop axes over certified disjoint domains
    /// (e.g. `for row in segments[slot]` where `disjoint_segments(segments)`).
    axis_injective_axes: HashMap<AxisId, HashSet<AxisId>>,
    /// Upper bound `end` for canonical `0..end step 1` `IterationDomain::Range` axes.
    axis_bounds: HashMap<AxisId, SymExpr>,
    /// All axes referenced in the definition of each `ValId`.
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
    program: &'a Computation,
    declared_views: HashMap<TensorId, &'a ViewDecl>,
    declared_rings: HashSet<RingId>,
    declared_domains: HashSet<WorkDomainId>,
    pending_lease_returns: HashSet<LeaseValId>,
    /// All tensors ever introduced as `ready_views` or `item_views` anywhere in the program.
    all_ring_scoped_views: HashSet<TensorId>,
    seen_stmts: HashSet<StmtId>,
    all_defined_vals: HashSet<ValId>,
    seen_checkpoints: HashSet<ObservableTarget>,
    errors: Vec<VerifyError>,
}

/// Verify all structural, SSA-scoping, linear-lease, and pruning invariants of `program`.
pub fn verify_computation(program: &Computation) -> Result<(), Vec<VerifyError>> {
    let mut v = Verifier {
        program,
        declared_views: HashMap::new(),
        declared_rings: HashSet::new(),
        declared_domains: HashSet::new(),
        pending_lease_returns: HashSet::new(),
        all_ring_scoped_views: HashSet::new(),
        seen_stmts: HashSet::new(),
        all_defined_vals: HashSet::new(),
        seen_checkpoints: HashSet::new(),
        errors: Vec::new(),
    };

    // 1. Collect declarations and check uniqueness.
    for &lease in &program.lease_returns {
        if !v.pending_lease_returns.insert(lease) {
            v.errors.push(VerifyError::InvalidLeaseReturn(lease));
        }
    }
    for decl in &program.views {
        let ViewDecl::Physical { id, .. } = decl;
        let id = *id;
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
        val_defs: HashMap::new(),
        non_injective_vals: HashSet::new(),
        val_injective_forms: HashMap::new(),
        val_disjoint_range_axes: HashMap::new(),
        axis_injective_axes: HashMap::new(),
        axis_bounds: HashMap::new(),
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
            seismic_lang::program::LeaseState::InFlight | seismic_lang::program::LeaseState::Streaming => {
                LeaseTypestate::InFlight
            }
            seismic_lang::program::LeaseState::Ready => LeaseTypestate::Ready,
            seismic_lang::program::LeaseState::Draining => LeaseTypestate::Draining,
            seismic_lang::program::LeaseState::Retired => LeaseTypestate::Consumed,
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

    // Each live transfer discharges exactly one declaration at its owning
    // scope exit. A consumed or nonexistent lease cannot be returned.
    v.check_inner_leases_consumed(&HashMap::new(), &root_scope, "program.body");
    for &lease in &v.pending_lease_returns {
        v.errors.push(VerifyError::InvalidLeaseReturn(lease));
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
    fn collect_ring_scoped_views(&mut self, block: &ComputationBlock) {
        for (_, stmt) in &block.stmts {
            match stmt {
                Statement::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    self.collect_ring_scoped_views(then_block);
                    self.collect_ring_scoped_views(else_block);
                }
                Statement::While {
                    cond_block, body, ..
                } => {
                    self.collect_ring_scoped_views(cond_block);
                    self.collect_ring_scoped_views(body);
                }
                Statement::ParFor { body, .. }
                | Statement::SeqFor { body, .. }
                | Statement::ReduceByIndex { body, .. } => {
                    self.collect_ring_scoped_views(body);
                }
                Statement::Contract(spec) => {
                    if let Some(ep) = &spec.epilogue {
                        self.collect_ring_scoped_views(&ep.body);
                    }
                }
                Statement::Reduce {
                    pre_prune_body,
                    element_body,
                    ..
                } => {
                    if let Some(pre) = pre_prune_body {
                        self.collect_ring_scoped_views(pre);
                    }
                    self.collect_ring_scoped_views(element_body);
                }
                Statement::Scan { law, .. } => {
                    if let RecurrenceLaw::OrderedStep { step_body, .. } = law {
                        self.collect_ring_scoped_views(step_body);
                    }
                }
                Statement::RingAwait {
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
                Statement::RingStream {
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
                Statement::Let { .. }
                | Statement::DivRem { .. }
                | Statement::Load { .. }
                | Statement::Store { .. }
                | Statement::Repack { .. }
                | Statement::Check { .. }
                | Statement::Return { .. }
                | Statement::Publish { .. }
                | Statement::Collective { .. }
                | Statement::RingSignal { .. }
                | Statement::RingPeek { .. }
                | Statement::RingRetire { .. }
                | Statement::RingDrain { .. } => {}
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
            let ViewDecl::Physical { view, .. } = decl;
            let writable = view.access.is_mutable();
            if !writable {
                self.errors.push(VerifyError::WriteToReadOnlyView {
                    context: context.to_string(),
                    tensor,
                });
            }
        }
    }

    fn check_tensor_rank(&mut self, tensor: TensorId, indices_len: usize, context: &str) {
        if let Some(ViewDecl::Physical { view, .. }) = self.declared_views.get(&tensor) {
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
            if outer_leases.contains_key(&lease) || binding.state == LeaseTypestate::Consumed {
                continue;
            }
            if binding.loop_depth == 0
                && matches!(binding.state, LeaseTypestate::InFlight | LeaseTypestate::Ready)
                && self.pending_lease_returns.remove(&lease)
            {
                continue;
            }
            self.errors.push(VerifyError::UnconsumedLease {
                context: context.to_string(),
                lease,
                state: binding.state.name(),
            });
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
        let view_extents = self.declared_views.get(&tensor).map(|decl| {
            let ViewDecl::Physical { view, .. } = decl;
            view.extents.as_slice()
        });
        let mut injective_axes = HashSet::new();
        collect_injective_axes_from_slice(indices, view_extents, scope, &mut injective_axes);
        for &par_ax in &scope.par_axes {
            if !injective_axes.contains(&par_ax) {
                self.errors.push(VerifyError::ParForNonDisjointWrite {
                    stmt: stmt_id,
                    tensor,
                    missing_axis: par_ax,
                });
            }
        }
        // Check `WriteGranularity` packet-alignment on the packed axis: if the
        // index along `packed_axis` depends on any enclosing parallel axis,
        // every parallel-varying additive term must have stride divisible by
        // every physical granule (`data_word_elems` and `scale_block_elems`)
        // AND the remaining base/sequential offset must not allow two lanes
        // to share a physical granule word.
        if let Some(ViewDecl::Physical { granularity, .. }) = self.declared_views.get(&tensor) {
            if let Some(pa) = granularity.packed_axis {
                let granules = [
                    granularity.data_word_elems,
                    granularity.scale_block_elems.unwrap_or(1),
                ];
                if granules.iter().any(|&g| g > 1) {
                    if let Some(idx) = indices.get(pa) {
                        let mut idx_axes = HashSet::new();
                        collect_expr_axes(idx, &scope.val_all_axes, &mut idx_axes);
                        let depends_on_par = idx_axes.iter().any(|a| scope.par_axes.contains(a));
                        if depends_on_par
                            && !granules
                                .into_iter()
                                .all(|g| is_packet_aligned(idx, g, scope, &self.program.dim_facts))
                        {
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
                if start.simplify() == SymExpr::Const(0) && step.simplify() == SymExpr::Const(1) {
                    scope.axis_bounds.insert(*axis, end.simplify());
                }
                scope.axes.insert(*axis);
            }
            IterationDomain::RaggedRange { axis, start, end } => {
                self.check_pure_expr(start, scope, context);
                self.check_pure_expr(end, scope, context);
                // Only a RaggedRange unpacked from a certified `disjoint_segments`
                // range (or a `split_at` sub-range thereof) inherits its enclosing
                // parallel axes injectively.
                if let Some(range_val) = resolve_packed_range_val(start, end, &scope.val_defs) {
                    if let Some(inj) = scope.val_disjoint_range_axes.get(&range_val) {
                        if !inj.is_empty() {
                            scope.axis_injective_axes.insert(*axis, inj.clone());
                        }
                    }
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
                for idx in outer_indices {
                    self.check_pure_expr(idx, scope, context);
                }
                // Only a SpanList backed by a certified `disjoint_segments` table
                // inherits enclosing parallel axes from `outer_indices`.
                if self.program.dim_facts.disjoint_segments.contains(ranges_tensor) {
                    let view_extents = self.declared_views.get(ranges_tensor).map(|decl| {
                        let ViewDecl::Physical { view, .. } = decl;
                        view.extents.as_slice()
                    });
                    let mut inj = HashSet::new();
                    collect_injective_axes_from_slice(outer_indices, view_extents, scope, &mut inj);
                    if !inj.is_empty() {
                        scope.axis_injective_axes.insert(*axis, inj);
                    }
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
                scope.val_dtypes.insert(*source_tag_val, IterationDomain::SOURCE_TAG_DTYPE);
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

    fn verify_block(&mut self, block: &ComputationBlock, scope: &mut VerifyScope, context: &str) {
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

    fn verify_stmt(&mut self, stmt_id: StmtId, stmt: &Statement, scope: &mut VerifyScope) {
        let ctx = format!("stmt({stmt_id:?})");
        match stmt {
            Statement::Let { dst, dtype, expr } => {
                self.check_pure_expr(expr, scope, &ctx);
                let form = eval_injective_form(expr, scope);
                let disjoint_range_axes = extract_disjoint_range_axes(expr, scope);
                scope.vals.insert(*dst);
                scope.val_dtypes.insert(*dst, *dtype);
                scope.val_defs.insert(*dst, expr.clone());
                if !matches!(form, InjectiveForm::Invariant | InjectiveForm::NonInjective) {
                    scope.val_injective_forms.insert(*dst, form);
                }
                if let Some(r_axes) = disjoint_range_axes {
                    if !r_axes.is_empty() {
                        scope.val_disjoint_range_axes.insert(*dst, r_axes);
                    }
                }
                let mut all_ax = HashSet::new();
                collect_expr_axes(expr, &scope.val_all_axes, &mut all_ax);
                if !all_ax.is_empty() {
                    scope.val_all_axes.insert(*dst, all_ax);
                }
                self.all_defined_vals.insert(*dst);
            }
            Statement::DivRem {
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
            Statement::Load {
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
                    if let Some(ViewDecl::Physical { view, .. }) = self.declared_views.get(tensor)
                    {
                        self.check_dtype_compat(view.decoded_dtype, *dtype, &ctx);
                    }
                }
                let mut all_ax = HashSet::new();
                for idx in indices {
                    self.check_pure_expr(idx, scope, &ctx);
                    collect_expr_axes(idx, &scope.val_all_axes, &mut all_ax);
                }
                if scope.par_local_scratches.contains(tensor) {
                    all_ax.extend(scope.par_axes.iter().copied());
                }
                let view_extents = self.declared_views.get(tensor).map(|decl| {
                    let ViewDecl::Physical { view, .. } = decl;
                    view.extents.as_slice()
                });
                // Only loads from certified `unique_indices` preserve scalar
                // injectivity, and only loads from certified `disjoint_segments`
                // carry disjoint-segment range provenance.
                if self.program.dim_facts.unique_indices.contains(tensor) {
                    let mut inj = HashSet::new();
                    collect_injective_axes_from_slice(indices, view_extents, scope, &mut inj);
                    if !inj.is_empty() {
                        scope.val_injective_forms.insert(
                            *dst,
                            InjectiveForm::Injective {
                                axes: inj,
                                bound: None,
                                required_span: None,
                            },
                        );
                    }
                } else if self.program.dim_facts.disjoint_segments.contains(tensor) {
                    let mut inj = HashSet::new();
                    collect_injective_axes_from_slice(indices, view_extents, scope, &mut inj);
                    if !inj.is_empty() {
                        scope.val_disjoint_range_axes.insert(*dst, inj);
                    }
                }
                if !all_ax.is_empty() {
                    scope.val_all_axes.insert(*dst, all_ax);
                }
                scope.vals.insert(*dst);
                scope.val_dtypes.insert(*dst, *dtype);
                self.all_defined_vals.insert(*dst);
            }
            Statement::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                self.check_tensor(*tensor, scope, &ctx);
                self.check_writable_tensor(*tensor, &ctx);
                self.check_tensor_rank(*tensor, indices.len(), &ctx);
                if let Some(ViewDecl::Physical { view, .. }) = self.declared_views.get(tensor) {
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
            Statement::Repack {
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
            Statement::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                self.check_pure_expr(cond, scope, &ctx);
                let mut cond_axes = HashSet::new();
                collect_expr_axes(cond, &scope.val_all_axes, &mut cond_axes);
                let cond_par_invariant = !cond_axes.iter().any(|ax| scope.par_axes.contains(ax));
                let mut pinned_axes = HashSet::new();
                collect_pinned_axes(
                    cond,
                    &scope.val_defs,
                    &scope.val_all_axes,
                    &scope.par_axes,
                    &mut pinned_axes,
                );
                let mut then_scope = scope.clone();
                then_scope.par_axes.retain(|ax| !pinned_axes.contains(ax));
                collect_exact_quotient_bijections(cond, scope, &mut then_scope);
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
                    if let RegionParam::Scalar(v, _) = param {
                        let mut join_axes = cond_axes.clone();
                        if let RegionValue::Scalar(te, _) = then_val {
                            collect_expr_axes(te, &then_scope.val_all_axes, &mut join_axes);
                        }
                        if let RegionValue::Scalar(ee, _) = else_val {
                            collect_expr_axes(ee, &else_scope.val_all_axes, &mut join_axes);
                        }
                        if !join_axes.is_empty() {
                            scope.val_all_axes.insert(*v, join_axes);
                        }
                        if cond_par_invariant {
                            if let (
                                RegionValue::Scalar(te, _),
                                RegionValue::Scalar(ee, _),
                            ) = (then_val, else_val)
                            {
                                let tf = eval_injective_form(te, &then_scope);
                                let ef = eval_injective_form(ee, &else_scope);
                                if let (
                                    InjectiveForm::Injective {
                                        axes: a1,
                                        required_span: None,
                                        ..
                                    },
                                    InjectiveForm::Injective {
                                        axes: a2,
                                        required_span: None,
                                        ..
                                    },
                                ) = (tf, ef)
                                {
                                    if a1 == a2 {
                                        scope.val_injective_forms.insert(
                                            *v,
                                            InjectiveForm::Injective {
                                                axes: a1,
                                                bound: None,
                                                required_span: None,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Statement::While {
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
                for (cid, dt, init, next) in carries {
                    self.check_pure_expr(next, &loop_scope, &format!("{ctx}.carry.next"));
                    let mut carry_axes = HashSet::new();
                    collect_expr_axes(init, &scope.val_all_axes, &mut carry_axes);
                    collect_expr_axes(cond, &loop_scope.val_all_axes, &mut carry_axes);
                    collect_expr_axes(next, &loop_scope.val_all_axes, &mut carry_axes);
                    if !carry_axes.is_empty() {
                        scope.val_all_axes.insert(*cid, carry_axes);
                    }
                    scope.vals.insert(*cid);
                    scope.val_dtypes.insert(*cid, *dt);
                }
            }
            Statement::Check { cond, .. } => {
                self.check_pure_expr(cond, scope, &ctx);
            }
            Statement::Return { value } => {
                self.check_region_value(value, scope, &ctx);
            }
            Statement::ParFor { domain, axes, body } => {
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
            Statement::SeqFor { domain, axes, body } => {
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
            Statement::ReduceByIndex {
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
            Statement::Contract(spec) => {
                self.verify_contract(stmt_id, spec, scope);
            }
            Statement::Reduce {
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
            Statement::Scan {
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
                    if let RegionParam::Scalar(v, _) = out_param {
                        if !scope.par_axes.is_empty() {
                            scope
                                .val_all_axes
                                .insert(*v, scope.par_axes.iter().copied().collect());
                        }
                    }
                }
            }
            Statement::Publish { tensors, .. } => {
                if tensors.is_empty() {
                    self.errors
                        .push(VerifyError::PublishEmptyTensors { stmt: stmt_id });
                }
                for &t in tensors {
                    self.check_tensor(t, scope, &ctx);
                }
            }
            Statement::Collective {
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
            Statement::RingSignal {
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
            Statement::RingAwait {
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
            Statement::RingStream {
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
            Statement::RingPeek {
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
                if !scope.par_axes.is_empty() {
                    scope
                        .val_all_axes
                        .insert(*status_out, scope.par_axes.iter().copied().collect());
                }
                self.all_defined_vals.insert(*status_out);
            }
            Statement::RingRetire { ring, lease_in, .. } => {
                if !self.declared_rings.contains(ring) {
                    self.errors.push(VerifyError::UnknownRing {
                        stmt: stmt_id,
                        ring: *ring,
                    });
                }
                self.consume_lease(stmt_id, *ring, *lease_in, LeaseTypestate::Ready, scope);
            }
            Statement::RingDrain { ring, lease_in, .. } => {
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
            if !scope.par_axes.is_empty() {
                scope
                    .val_all_axes
                    .insert(val, scope.par_axes.iter().copied().collect());
            }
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
        pre_prune_body: Option<&ComputationBlock>,
        prune: Option<&PruneCert>,
        element_body: &ComputationBlock,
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

            let LangPruneRule::GumbelPhiloxUpperBound {
                incumbent_component, base_value, bounded_score, ..
            } = cert.rule;
            let valid_product = matches!(law, CertifiedLaw::ProductMonoid { components }
                if matches!(components.as_slice(), [
                    CertifiedLaw::BitOr { dtype: DType::Bool },
                    CertifiedLaw::ArgMax {
                        val_dtype: DType::F32,
                        idx_dtype: DType::U32 | DType::I32,
                        tie: seismic_lang::program::TieBreakLaw::LowestIndex,
                        ..
                    }
                ]));
            if !valid_product || incumbent_component != 1
                || cert.pre_prune_components != [0] || cert.identity_pruned_components != [1]
                || !matches!(pre_prune_body.map(|pre| pre.yields.as_slice()),
                    Some([RegionValue::Scalar(_, DType::Bool)]))
            {
                self.errors.push(VerifyError::ReduceInvalidPrune {
                    stmt: stmt_id,
                    reason: "Gumbel pruning requires unconditional Or and prunable ArgMaxTieLowest".into(),
                });
            }
            if !matches!(element_body.yields.first(),
                Some(RegionValue::Scalar(PureExpr::Val(v), DType::F32)) if *v == bounded_score)
            {
                self.errors.push(VerifyError::ReduceInvalidPrune {
                    stmt: stmt_id,
                    reason: "bounded_score must be the yielded binary32 ArgMax score".into(),
                });
            }
            let base = super::prune::base_of(element_body, |v|
                post_pre_scope.val_dtypes.get(&v) == Some(&DType::F32));
            if base != Ok(base_value) {
                self.errors.push(VerifyError::ReduceInvalidPrune {
                    stmt: stmt_id,
                    reason: format!("claimed Gumbel base {base_value:?} does not prove yielded score: {base:?}"),
                });
            }
        }

        // Bind outputs into enclosing scope.
        for out in outputs {
            match out {
                ReduceOutput::Scalar { dst, dtype } => {
                    scope.vals.insert(*dst);
                    scope.val_dtypes.insert(*dst, *dtype);
                    if !scope.par_axes.is_empty() {
                        scope
                            .val_all_axes
                            .insert(*dst, scope.par_axes.iter().copied().collect());
                    }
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
                    if let Some(history) = pv.history_kv {
                        for source in history {
                            self.check_tensor(source.tensor, scope, ctx);
                        }
                    }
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
            CertifiedLaw::Sum { .. }
            | CertifiedLaw::Prod { .. }
            | CertifiedLaw::Max { .. }
            | CertifiedLaw::Min { .. }
            | CertifiedLaw::BitAnd { .. }
            | CertifiedLaw::BitOr { .. }
            | CertifiedLaw::BitXor { .. }
            | CertifiedLaw::ArgMax { .. }
            | CertifiedLaw::ArgMin { .. }
            | CertifiedLaw::FirstMatch { .. } => {}
        }
    }

    fn verify_exact_floor_target(&mut self, target: &ObservableTarget) {
        match target {
            ObservableTarget::Shared(first, rest) => {
                self.verify_exact_floor_target(first);
                for output in rest {
                    self.verify_exact_floor_target(output);
                }
            }
            ObservableTarget::Scoped { .. } => {
                // Composition drops internal ports and return values. Validate
                // each enclosing schema, never an ordinal in the composed ABI.
                let mut leaf = target;
                while let ObservableTarget::Scoped { target: Some(inner), .. } = leaf {
                    leaf = inner;
                }
                let is_default = matches!(leaf, ObservableTarget::Scoped { target: None, .. });
                let known = matches!(&self.program.precision,
                    seismic_lang::precision::PrecisionContract::PerObservable { per_observable, .. }
                    if (!is_default || per_observable.contains_key(target))
                        && target.enclosing_defaults().all(|scope| per_observable.contains_key(&scope)));
                let missing_checkpoint = matches!(leaf, ObservableTarget::Checkpoint(_))
                    && !self.seen_checkpoints.contains(target);
                if !known || missing_checkpoint {
                    self.errors.push(VerifyError::InvalidExactFloorTarget {
                        target: target.clone(),
                        reason: "unknown entry scope or checkpoint".into(),
                    });
                }
            }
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

fn is_lossless_int_cast(from: DType, to: DType) -> bool {
    from == to
        || matches!(
            (from, to),
            (DType::I32, DType::U32 | DType::U64) | (DType::U32, DType::I32 | DType::U64)
        )
}

fn unwrap_lossless_cast(mut expr: &PureExpr) -> &PureExpr {
    while let PureExpr::Cast { arg, from, to } = expr {
        if is_lossless_int_cast(*from, *to) {
            expr = arg;
        } else {
            break;
        }
    }
    expr
}

fn bare_axis_through_lets(
    expr: &PureExpr,
    val_defs: &HashMap<ValId, PureExpr>,
    depth: usize,
) -> Option<AxisId> {
    if depth == 0 {
        return None;
    }
    match unwrap_lossless_cast(expr) {
        PureExpr::Axis(ax) => Some(*ax),
        PureExpr::Val(v) => val_defs
            .get(v)
            .and_then(|rhs| bare_axis_through_lets(rhs, val_defs, depth - 1)),
        _ => None,
    }
}

/// Only `ax == inv` (or `inv == ax`, or conjunctions thereof) where `inv` is
/// parallel-invariant pins a parallel axis `ax` to a single iteration inside
/// `then_block`.
fn collect_pinned_axes(
    cond: &PureExpr,
    val_defs: &HashMap<ValId, PureExpr>,
    val_all_axes: &HashMap<ValId, HashSet<AxisId>>,
    par_axes: &[AxisId],
    out: &mut HashSet<AxisId>,
) {
    fn walk(
        expr: &PureExpr,
        val_defs: &HashMap<ValId, PureExpr>,
        val_all_axes: &HashMap<ValId, HashSet<AxisId>>,
        par_axes: &[AxisId],
        out: &mut HashSet<AxisId>,
        depth: usize,
    ) {
        if depth == 0 {
            return;
        }
        match expr {
            PureExpr::Val(v) => {
                if let Some(rhs) = val_defs.get(v) {
                    walk(rhs, val_defs, val_all_axes, par_axes, out, depth - 1);
                }
            }
            PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs,
                rhs,
                ..
            } => {
                walk(lhs, val_defs, val_all_axes, par_axes, out, depth - 1);
                walk(rhs, val_defs, val_all_axes, par_axes, out, depth - 1);
            }
            PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs,
                rhs,
                ..
            } => {
                let is_par_inv = |e: &PureExpr| {
                    let mut axes = HashSet::new();
                    collect_expr_axes(e, val_all_axes, &mut axes);
                    !axes.iter().any(|a| par_axes.contains(a))
                };
                if let Some(ax) = bare_axis_through_lets(lhs, val_defs, depth - 1) {
                    if par_axes.contains(&ax) && is_par_inv(rhs) {
                        out.insert(ax);
                    }
                }
                if let Some(ax) = bare_axis_through_lets(rhs, val_defs, depth - 1) {
                    if par_axes.contains(&ax) && is_par_inv(lhs) {
                        out.insert(ax);
                    }
                }
            }
            _ => {}
        }
    }
    walk(cond, val_defs, val_all_axes, par_axes, out, 8);
}

fn resolve_packed_range_val<'a>(
    start: &'a PureExpr,
    end: &'a PureExpr,
    val_defs: &'a HashMap<ValId, PureExpr>,
) -> Option<ValId> {
    if let Some(v) = super::lift_ast::packed_range_value(start, end) {
        return Some(v);
    }
    let resolve = |e: &'a PureExpr| match e {
        PureExpr::Val(v) => val_defs.get(v).unwrap_or(e),
        _ => e,
    };
    super::lift_ast::packed_range_value(resolve(start), resolve(end))
}

fn endpoint_disjoint_range_val(
    expr: &PureExpr,
    scope: &VerifyScope,
    depth: usize,
) -> Option<ValId> {
    if depth == 0 {
        return None;
    }
    match expr {
        PureExpr::Cast { arg, from, to }
            if matches!(from, DType::I32 | DType::U32 | DType::U64)
                && matches!(to, DType::I32 | DType::U32 | DType::U64) =>
        {
            endpoint_disjoint_range_val(arg, scope, depth - 1)
        }
        PureExpr::Val(v) => {
            if scope.val_disjoint_range_axes.contains_key(v) {
                return Some(*v);
            }
            scope
                .val_defs
                .get(v)
                .and_then(|rhs| endpoint_disjoint_range_val(rhs, scope, depth - 1))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs,
            rhs,
            ..
        } if matches!(rhs.as_ref(), PureExpr::Const(ReferenceScalar::U64(32))) => {
            endpoint_disjoint_range_val(lhs, scope, depth - 1)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            ..
        } => endpoint_disjoint_range_val(lhs, scope, depth - 1),
        _ => None,
    }
}

/// Propagates certified `disjoint_segments` provenance through `Let` aliases and
/// `split_at` packed sub-ranges (`(u64(hi) << 32) | u64(lo)` where both `lo` and
/// `hi` derive from the same certified disjoint range).
fn extract_disjoint_range_axes(expr: &PureExpr, scope: &VerifyScope) -> Option<HashSet<AxisId>> {
    match expr {
        PureExpr::Val(v) => scope.val_disjoint_range_axes.get(v).cloned(),
        PureExpr::Binary {
            op: PureBinaryOp::BitOr,
            lhs,
            rhs,
            dtype: DType::U64,
        } => {
            let PureExpr::Binary {
                op: PureBinaryOp::Shl,
                lhs: hi_expr,
                rhs: shift_amt,
                dtype: DType::U64,
            } = lhs.as_ref()
            else {
                return None;
            };
            if !matches!(shift_amt.as_ref(), PureExpr::Const(ReferenceScalar::U64(32))) {
                return None;
            }
            let r_hi = endpoint_disjoint_range_val(hi_expr, scope, 8)?;
            let r_lo = endpoint_disjoint_range_val(rhs, scope, 8)?;
            (r_hi == r_lo)
                .then(|| scope.val_disjoint_range_axes.get(&r_hi).cloned())
                .flatten()
        }
        _ => None,
    }
}

fn pure_const_int(expr: &PureExpr) -> Option<i128> {
    match expr {
        PureExpr::Const(ReferenceScalar::I32(v)) => Some(i128::from(*v)),
        PureExpr::Const(ReferenceScalar::U32(v)) => Some(i128::from(*v)),
        PureExpr::Const(ReferenceScalar::U64(v)) => Some(i128::from(*v)),
        PureExpr::Cast { arg, from, to } if is_lossless_int_cast(*from, *to) => pure_const_int(arg),
        _ => None,
    }
}

/// Extract multiplicative scale factors `(const_prod, sym_factors, all_const_factors)`
/// from a parallel-invariant expression. Returns `None` if a factor is zero or cannot
/// be represented as a nonzero scaling factor.
fn extract_mul_factors(
    expr: &PureExpr,
    scope: &VerifyScope,
    depth: usize,
) -> Option<(u128, Vec<SymExpr>, bool)> {
    if depth == 0 {
        return None;
    }
    if let Some(c) = pure_const_int(expr) {
        if c == 0 {
            return None;
        }
        let abs = c.unsigned_abs();
        let sym = if c > 0 && i64::try_from(c).is_ok() {
            vec![SymExpr::Const(c as i64)]
        } else {
            Vec::new()
        };
        return Some((abs, sym, true));
    }
    match unwrap_lossless_cast(expr) {
        PureExpr::Val(v) => {
            if let Some(rhs) = scope.val_defs.get(v) {
                if let Some(res) = extract_mul_factors(rhs, scope, depth - 1) {
                    return Some(res);
                }
            }
            Some((1, vec![SymExpr::Param(*v)], false))
        }
        PureExpr::Extent { tensor, axis } => Some((
            1,
            vec![SymExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            }],
            false,
        )),
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            let (lc, mut lsyms, lconst) = extract_mul_factors(lhs, scope, depth - 1)?;
            let (rc, rsyms, rconst) = extract_mul_factors(rhs, scope, depth - 1)?;
            let prod = lc.checked_mul(rc)?;
            lsyms.extend(rsyms);
            Some((prod, lsyms, lconst && rconst))
        }
        _ => None,
    }
}

fn flatten_sym_mul(expr: &SymExpr, const_prod: &mut Option<i128>, syms: &mut Vec<SymExpr>) {
    match expr.simplify() {
        SymExpr::Const(c) => {
            if c <= 0 {
                *const_prod = None;
            } else if let Some(acc) = const_prod {
                *const_prod = acc.checked_mul(i128::from(c));
            }
        }
        SymExpr::Mul(a, b) => {
            flatten_sym_mul(&a, const_prod, syms);
            flatten_sym_mul(&b, const_prod, syms);
        }
        other => syms.push(other),
    }
}

/// Upper-bounds `floor(num / denom) * denom <= num` when `denom` divides the
/// constant factor or appears as a matching symbolic factor in `(const_prod, syms)`.
fn cancel_floor_div_upper_bounds(const_prod: &mut Option<i128>, syms: &mut Vec<SymExpr>) {
    loop {
        let mut changed = false;
        let mut idx = 0;
        while idx < syms.len() {
            if let SymExpr::FloorDiv(num, denom) = syms[idx].clone() {
                match denom.simplify() {
                    SymExpr::Const(d) if d > 0 => {
                        let d128 = i128::from(d);
                        if let Some(sc) = *const_prod {
                            if sc % d128 == 0 {
                                *const_prod = Some(sc / d128);
                                syms.remove(idx);
                                flatten_sym_mul(&num, const_prod, syms);
                                changed = true;
                                break;
                            }
                        }
                    }
                    d_sym => {
                        if let Some(pos) = syms
                            .iter()
                            .enumerate()
                            .position(|(j, s)| j != idx && *s == d_sym)
                        {
                            let hi = idx.max(pos);
                            let lo = idx.min(pos);
                            syms.remove(hi);
                            syms.remove(lo);
                            flatten_sym_mul(&num, const_prod, syms);
                            changed = true;
                            break;
                        }
                    }
                }
            }
            idx += 1;
        }
        if !changed {
            break;
        }
    }
}

/// Returns `true` iff multiplying a `0..base_bound` axis by `factors` in `dtype`
/// is statically proven non-wrapping: either constant bounds fit in `dtype`, or
/// the symbolic product `base_bound * prod(factors)` is upper-bounded by `dim_extent`.
fn span_is_non_wrapping(
    base_bound: &SymExpr,
    factors: &[SymExpr],
    dtype: DType,
    dim_extent: Option<&SymExpr>,
) -> bool {
    let mut s_const = Some(1i128);
    let mut s_syms = Vec::new();
    flatten_sym_mul(base_bound, &mut s_const, &mut s_syms);
    for f in factors {
        flatten_sym_mul(f, &mut s_const, &mut s_syms);
    }
    cancel_floor_div_upper_bounds(&mut s_const, &mut s_syms);

    // 1. Constant non-wrapping check: `base_bound * stride - 1 <= dtype::MAX`
    //    (covers both standalone `a * stride` and mixed-radix `a * stride + b` with `b < stride`).
    if let (SymExpr::Const(e), Some((_, hi))) = (base_bound.simplify(), dtype.integer_bounds()) {
        if e == 0 {
            return true;
        }
        if e > 0 {
            let mut f_const = Some(1i128);
            let mut f_syms = Vec::new();
            for f in factors {
                flatten_sym_mul(f, &mut f_const, &mut f_syms);
            }
            if f_syms.is_empty() {
                if let Some(stride) = f_const {
                    if let Some(span) = i128::from(e).checked_mul(stride) {
                        if span - 1 <= hi {
                            return true;
                        }
                    }
                }
            }
        }
    }

    // 2. View-extent non-wrapping check: `base_bound * prod(factors)` fits within
    //    `dim_extent` (either directly or within any non-negative additive summand).
    if let (Some(sc), Some(vext)) = (s_const, dim_extent) {
        let mut summands = Vec::new();
        if collect_nonneg_sym_summands(vext, &mut summands) {
            for term in &summands {
                let mut v_const = Some(1i128);
                let mut v_syms = Vec::new();
                flatten_sym_mul(term, &mut v_const, &mut v_syms);
                if let Some(vc) = v_const {
                    if sc > 0 && vc > 0 && sc <= vc && vc % sc == 0 && s_syms.len() <= v_syms.len() {
                        let mut used = vec![false; v_syms.len()];
                        let all_matched = s_syms.iter().all(|s| {
                            if let Some(pos) = v_syms
                                .iter()
                                .enumerate()
                                .position(|(i, v)| !used[i] && v == s)
                            {
                                used[pos] = true;
                                true
                            } else {
                                false
                            }
                        });
                        if all_matched {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Splits `expr` into additive summands when every term is provably non-negative
/// (dimension parameters, view extents, non-negative constants, and their sums/products/quotients).
fn collect_nonneg_sym_summands(expr: &SymExpr, out: &mut Vec<SymExpr>) -> bool {
    fn is_nonneg(e: &SymExpr) -> bool {
        match e {
            SymExpr::Const(c) => *c >= 0,
            SymExpr::Param(_) | SymExpr::Extent { .. } | SymExpr::Axis(_) => true,
            SymExpr::Add(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Min(a, b)
            | SymExpr::Max(a, b) => is_nonneg(a) && is_nonneg(b),
            SymExpr::Sub(_, _) => false,
        }
    }
    match expr.simplify() {
        SymExpr::Add(a, b) => {
            collect_nonneg_sym_summands(&a, out) && collect_nonneg_sym_summands(&b, out)
        }
        other => {
            if is_nonneg(&other) {
                out.push(other);
                true
            } else {
                false
            }
        }
    }
}

/// Recognizes exact-quotient leader guards in `If` conditions of the form
/// `(c1 > 0) && (ax * c1 == val * c2)` (or with positive constant `c1`), where
/// `val` is defined by `DivRem { is_rem: false, lhs: ax * c1, rhs: c2 }` and `ax`
/// is a `ParFor` axis with bound `0..c2`. On the `then` branch, `ax * c1 == val * c2`
/// with `c1 > 0` proves `val` uniquely determines `ax` (and lies in `0..c1`), so
/// `val` is promoted to an injective form in `then_scope`.
fn collect_exact_quotient_bijections(
    cond: &PureExpr,
    scope: &VerifyScope,
    then_scope: &mut VerifyScope,
) {
    fn collect_conjuncts<'a>(
        e: &'a PureExpr,
        val_defs: &'a HashMap<ValId, PureExpr>,
        out: &mut Vec<&'a PureExpr>,
        depth: usize,
    ) {
        if depth == 0 {
            return;
        }
        match e {
            PureExpr::Val(v) => {
                if let Some(rhs) = val_defs.get(v) {
                    collect_conjuncts(rhs, val_defs, out, depth - 1);
                }
            }
            PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs,
                rhs,
                ..
            } => {
                collect_conjuncts(lhs, val_defs, out, depth - 1);
                collect_conjuncts(rhs, val_defs, out, depth - 1);
            }
            other => out.push(other),
        }
    }

    fn unwrap_int_cast(mut e: &PureExpr) -> &PureExpr {
        while let PureExpr::Cast { arg, from, to } = e {
            if matches!(from, DType::I32 | DType::U32 | DType::U64)
                && matches!(to, DType::I32 | DType::U32 | DType::U64)
            {
                e = arg;
            } else {
                break;
            }
        }
        e
    }

    fn resolve_val<'a>(e: &'a PureExpr, val_defs: &'a HashMap<ValId, PureExpr>) -> &'a PureExpr {
        let mut cur = e;
        for _ in 0..8 {
            cur = unwrap_int_cast(cur);
            if let PureExpr::Val(v) = cur {
                if let Some(rhs) = val_defs.get(v) {
                    cur = rhs;
                    continue;
                }
            }
            break;
        }
        cur
    }

    fn expr_as_sym(e: &PureExpr, val_defs: &HashMap<ValId, PureExpr>) -> Option<SymExpr> {
        if let Some(c) = pure_const_int(e) {
            return i64::try_from(c).ok().map(SymExpr::Const);
        }
        match unwrap_int_cast(e) {
            PureExpr::Val(v) => {
                if let Some(rhs) = val_defs.get(v) {
                    if let Some(s) = expr_as_sym(rhs, val_defs) {
                        return Some(s);
                    }
                }
                Some(SymExpr::Param(*v))
            }
            PureExpr::Extent { tensor, axis } => Some(SymExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            }),
            _ => None,
        }
    }

    fn is_positive_expr(
        e: &PureExpr,
        conjuncts: &[&PureExpr],
        val_defs: &HashMap<ValId, PureExpr>,
    ) -> bool {
        if pure_const_int(e).is_some_and(|c| c > 0) {
            return true;
        }
        let target = expr_as_sym(e, val_defs);
        conjuncts.iter().any(|c| match c {
            PureExpr::Binary {
                op: PureBinaryOp::Gt,
                lhs,
                rhs,
                ..
            } => pure_const_int(rhs) == Some(0) && expr_as_sym(lhs, val_defs) == target && target.is_some(),
            PureExpr::Binary {
                op: PureBinaryOp::Ge,
                lhs,
                rhs,
                ..
            } => pure_const_int(rhs).is_some_and(|n| n >= 1)
                && expr_as_sym(lhs, val_defs) == target
                && target.is_some(),
            PureExpr::Binary {
                op: PureBinaryOp::Lt,
                lhs,
                rhs,
                ..
            } => pure_const_int(lhs) == Some(0) && expr_as_sym(rhs, val_defs) == target && target.is_some(),
            _ => false,
        })
    }

    fn match_mul_pair<'a>(
        e: &'a PureExpr,
        val_defs: &'a HashMap<ValId, PureExpr>,
    ) -> Option<(&'a PureExpr, &'a PureExpr)> {
        match resolve_val(e, val_defs) {
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs,
                rhs,
                ..
            } => Some((lhs.as_ref(), rhs.as_ref())),
            _ => None,
        }
    }

    let mut conjuncts = Vec::new();
    collect_conjuncts(cond, &scope.val_defs, &mut conjuncts, 8);
    for &c in &conjuncts {
        let PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs,
            rhs,
            ..
        } = c
        else {
            continue;
        };
        for (a_side, v_side) in [(lhs.as_ref(), rhs.as_ref()), (rhs.as_ref(), lhs.as_ref())] {
            let (Some((a1, a2)), Some((v1, v2))) = (
                match_mul_pair(a_side, &scope.val_defs),
                match_mul_pair(v_side, &scope.val_defs),
            ) else {
                continue;
            };
            for (ax_e, c1_e) in [(a1, a2), (a2, a1)] {
                let PureExpr::Axis(ax) = unwrap_int_cast(ax_e) else {
                    continue;
                };
                if !scope.par_axes.contains(ax) {
                    continue;
                }
                for (val_e, c2_e) in [(v1, v2), (v2, v1)] {
                    let PureExpr::Val(start_val) = unwrap_int_cast(val_e) else {
                        continue;
                    };
                    // Follow `Let` alias chain from `start_val` to its `DivRem` definition.
                    let mut chain = vec![*start_val];
                    let mut div_val = *start_val;
                    for _ in 0..8 {
                        if scope.divrem_defs.contains_key(&div_val) {
                            break;
                        }
                        if let Some(PureExpr::Val(next)) =
                            scope.val_defs.get(&div_val).map(|e| unwrap_int_cast(e))
                        {
                            div_val = *next;
                            chain.push(div_val);
                        } else {
                            break;
                        }
                    }
                    let Some((false, div_lhs, div_rhs)) = scope.divrem_defs.get(&div_val) else {
                        continue;
                    };
                    // Verify `val = (ax * c1) / c2` with the exact same `ax`, `c1`, `c2`,
                    // `c1 > 0`, and `ax` bounded by `0..c2`.
                    let (Some(c1_sym), Some(c2_sym)) = (
                        expr_as_sym(c1_e, &scope.val_defs),
                        expr_as_sym(c2_e, &scope.val_defs),
                    ) else {
                        continue;
                    };
                    if expr_as_sym(div_rhs, &scope.val_defs).as_ref() != Some(&c2_sym) {
                        continue;
                    }
                    if scope.axis_bounds.get(ax).map(SymExpr::simplify) != Some(c2_sym.simplify()) {
                        continue;
                    }
                    let Some((dl, dr)) = match_mul_pair(div_lhs, &scope.val_defs) else {
                        continue;
                    };
                    let div_matches = (matches!(unwrap_int_cast(dl), PureExpr::Axis(a) if a == ax)
                        && expr_as_sym(dr, &scope.val_defs).as_ref() == Some(&c1_sym))
                        || (matches!(unwrap_int_cast(dr), PureExpr::Axis(a) if a == ax)
                            && expr_as_sym(dl, &scope.val_defs).as_ref() == Some(&c1_sym));
                    if !div_matches || !is_positive_expr(c1_e, &conjuncts, &scope.val_defs) {
                        continue;
                    }
                    for v in chain {
                        then_scope.non_injective_vals.remove(&v);
                        then_scope.val_injective_forms.insert(
                            v,
                            InjectiveForm::Injective {
                                axes: HashSet::from([*ax]),
                                bound: Some(c1_sym.clone()),
                                required_span: None,
                            },
                        );
                    }
                }
            }
        }
    }
}

/// Evaluate `expr` to its proof-carrying [`InjectiveForm`] over `scope`:
/// strictly limited to affine single-axis bijections (`±ax + inv`,
/// `ax * nonzero_scale + inv`), certified `unique_indices` lookups, and
/// bounded mixed-radix linearizations `a * D + b` (`b in 0..D`).
fn eval_injective_form(expr: &PureExpr, scope: &VerifyScope) -> InjectiveForm {
    match expr {
        PureExpr::Axis(a) => {
            let mut axes = HashSet::new();
            if scope.par_axes.contains(a) {
                axes.insert(*a);
            }
            if let Some(inherited) = scope.axis_injective_axes.get(a) {
                axes.extend(inherited.iter().copied());
            }
            if axes.is_empty() {
                InjectiveForm::Invariant
            } else {
                InjectiveForm::Injective {
                    axes,
                    bound: scope.axis_bounds.get(a).cloned(),
                    required_span: None,
                }
            }
        }
        PureExpr::Const(_) | PureExpr::Extent { .. } => InjectiveForm::Invariant,
        PureExpr::Val(v) => {
            if scope.non_injective_vals.contains(v) {
                return InjectiveForm::NonInjective;
            }
            if let Some(form) = scope.val_injective_forms.get(v) {
                return form.clone();
            }
            if scope
                .val_all_axes
                .get(v)
                .is_some_and(|axes| axes.iter().any(|a| scope.par_axes.contains(a)))
            {
                InjectiveForm::NonInjective
            } else {
                InjectiveForm::Invariant
            }
        }
        PureExpr::Unary { op, arg, .. } => {
            let inner = eval_injective_form(arg, scope);
            match op {
                UnaryOp::Neg => match inner {
                    InjectiveForm::Invariant => InjectiveForm::Invariant,
                    InjectiveForm::Injective {
                        axes,
                        required_span,
                        ..
                    } => InjectiveForm::Injective {
                        axes,
                        bound: None,
                        required_span,
                    },
                    InjectiveForm::Scaled { .. } | InjectiveForm::NonInjective => {
                        InjectiveForm::NonInjective
                    }
                },
                UnaryOp::Not | UnaryOp::BitNot => match inner {
                    InjectiveForm::Invariant => InjectiveForm::Invariant,
                    _ => InjectiveForm::NonInjective,
                },
            }
        }
        PureExpr::Cast { arg, from, to } => {
            let inner = eval_injective_form(arg, scope);
            if is_lossless_int_cast(*from, *to) {
                inner
            } else if matches!(inner, InjectiveForm::Invariant) {
                InjectiveForm::Invariant
            } else {
                InjectiveForm::NonInjective
            }
        }
        PureExpr::Bitcast { arg, .. } | PureExpr::RoundTo { arg, .. } => {
            if matches!(eval_injective_form(arg, scope), InjectiveForm::Invariant) {
                InjectiveForm::Invariant
            } else {
                InjectiveForm::NonInjective
            }
        }
        PureExpr::Binary { op, lhs, rhs, dtype } => {
            let lf = eval_injective_form(lhs, scope);
            let rf = eval_injective_form(rhs, scope);
            match (lf, rf) {
                (InjectiveForm::Invariant, InjectiveForm::Invariant) => InjectiveForm::Invariant,
                (
                    InjectiveForm::Injective {
                        axes,
                        bound,
                        required_span,
                    },
                    InjectiveForm::Invariant,
                ) => match op {
                    PureBinaryOp::Add | PureBinaryOp::Sub => InjectiveForm::Injective {
                        axes,
                        bound: None,
                        required_span,
                    },
                    PureBinaryOp::Mul if required_span.is_none() => {
                        if let Some((c, syms, all_const)) = extract_mul_factors(rhs, scope, 8) {
                            InjectiveForm::Scaled {
                                axes,
                                base_bound: bound,
                                dtype: *dtype,
                                const_stride: c,
                                sym_factors: syms,
                                all_const_factors: all_const,
                            }
                        } else {
                            InjectiveForm::NonInjective
                        }
                    }
                    _ => InjectiveForm::NonInjective,
                },
                (
                    InjectiveForm::Invariant,
                    InjectiveForm::Injective {
                        axes,
                        bound,
                        required_span,
                    },
                ) => match op {
                    PureBinaryOp::Add | PureBinaryOp::Sub => InjectiveForm::Injective {
                        axes,
                        bound: None,
                        required_span,
                    },
                    PureBinaryOp::Mul if required_span.is_none() => {
                        if let Some((c, syms, all_const)) = extract_mul_factors(lhs, scope, 8) {
                            InjectiveForm::Scaled {
                                axes,
                                base_bound: bound,
                                dtype: *dtype,
                                const_stride: c,
                                sym_factors: syms,
                                all_const_factors: all_const,
                            }
                        } else {
                            InjectiveForm::NonInjective
                        }
                    }
                    _ => InjectiveForm::NonInjective,
                },
                (
                    InjectiveForm::Scaled {
                        axes,
                        base_bound,
                        dtype: s_dt,
                        const_stride,
                        mut sym_factors,
                        all_const_factors,
                    },
                    InjectiveForm::Invariant,
                ) => match op {
                    PureBinaryOp::Add | PureBinaryOp::Sub => InjectiveForm::Scaled {
                        axes,
                        base_bound,
                        dtype: s_dt,
                        const_stride,
                        sym_factors,
                        all_const_factors,
                    },
                    PureBinaryOp::Mul => {
                        if let Some((c, extra, extra_const)) = extract_mul_factors(rhs, scope, 8) {
                            if let Some(new_stride) = const_stride.checked_mul(c) {
                                sym_factors.extend(extra);
                                InjectiveForm::Scaled {
                                    axes,
                                    base_bound,
                                    dtype: *dtype,
                                    const_stride: new_stride,
                                    sym_factors,
                                    all_const_factors: all_const_factors && extra_const,
                                }
                            } else {
                                InjectiveForm::NonInjective
                            }
                        } else {
                            InjectiveForm::NonInjective
                        }
                    }
                    _ => InjectiveForm::NonInjective,
                },
                (
                    InjectiveForm::Invariant,
                    InjectiveForm::Scaled {
                        axes,
                        base_bound,
                        dtype: s_dt,
                        const_stride,
                        mut sym_factors,
                        all_const_factors,
                    },
                ) => match op {
                    PureBinaryOp::Add | PureBinaryOp::Sub => InjectiveForm::Scaled {
                        axes,
                        base_bound,
                        dtype: s_dt,
                        const_stride,
                        sym_factors,
                        all_const_factors,
                    },
                    PureBinaryOp::Mul => {
                        if let Some((c, extra, extra_const)) = extract_mul_factors(lhs, scope, 8) {
                            if let Some(new_stride) = const_stride.checked_mul(c) {
                                sym_factors.extend(extra);
                                InjectiveForm::Scaled {
                                    axes,
                                    base_bound,
                                    dtype: *dtype,
                                    const_stride: new_stride,
                                    sym_factors,
                                    all_const_factors: all_const_factors && extra_const,
                                }
                            } else {
                                InjectiveForm::NonInjective
                            }
                        } else {
                            InjectiveForm::NonInjective
                        }
                    }
                    _ => InjectiveForm::NonInjective,
                },
                // Bounded mixed-radix linearization: `a * D + b` where `b in 0..D`
                // and `D` is one of `a`'s multiplicative stride factors.
                (
                    InjectiveForm::Scaled {
                        axes: a1,
                        base_bound: Some(b1),
                        dtype: s_dt,
                        sym_factors,
                        ..
                    },
                    InjectiveForm::Injective {
                        axes: a2,
                        bound: Some(d2),
                        required_span: None,
                    },
                )
                | (
                    InjectiveForm::Injective {
                        axes: a2,
                        bound: Some(d2),
                        required_span: None,
                    },
                    InjectiveForm::Scaled {
                        axes: a1,
                        base_bound: Some(b1),
                        dtype: s_dt,
                        sym_factors,
                        ..
                    },
                ) if *op == PureBinaryOp::Add
                    && a1.is_disjoint(&a2)
                    && sym_factors.iter().any(|f| f.simplify() == d2.simplify()) =>
                {
                    let mut combined = a1;
                    combined.extend(a2);
                    InjectiveForm::Injective {
                        axes: combined,
                        bound: None,
                        required_span: Some((b1, sym_factors, s_dt)),
                    }
                }
                _ => InjectiveForm::NonInjective,
            }
        }
        PureExpr::Math { args, .. } => {
            if args
                .iter()
                .all(|a| matches!(eval_injective_form(a, scope), InjectiveForm::Invariant))
            {
                InjectiveForm::Invariant
            } else {
                InjectiveForm::NonInjective
            }
        }
        PureExpr::Fma { a, b, c, .. } => {
            if [a, b, c]
                .iter()
                .all(|e| matches!(eval_injective_form(e, scope), InjectiveForm::Invariant))
            {
                InjectiveForm::Invariant
            } else {
                InjectiveForm::NonInjective
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            if [cond, then_val, else_val]
                .iter()
                .all(|e| matches!(eval_injective_form(e, scope), InjectiveForm::Invariant))
            {
                InjectiveForm::Invariant
            } else {
                InjectiveForm::NonInjective
            }
        }
    }
}

fn collect_injective_axes(
    expr: &PureExpr,
    dim_extent: Option<&SymExpr>,
    scope: &VerifyScope,
    out: &mut HashSet<AxisId>,
) {
    match eval_injective_form(expr, scope) {
        InjectiveForm::Injective {
            axes,
            required_span,
            ..
        } => {
            if let Some((base_bound, factors, dtype)) = required_span {
                if span_is_non_wrapping(&base_bound, &factors, dtype, dim_extent) {
                    out.extend(axes);
                }
            } else {
                out.extend(axes);
            }
        }
        InjectiveForm::Scaled {
            axes,
            base_bound,
            dtype,
            const_stride,
            sym_factors,
            all_const_factors,
        } => {
            let odd_const_bijection =
                all_const_factors && const_stride > 0 && (const_stride & 1) == 1;
            let bounded_non_wrapping = base_bound
                .as_ref()
                .is_some_and(|b| span_is_non_wrapping(b, &sym_factors, dtype, dim_extent));
            if odd_const_bijection || bounded_non_wrapping {
                out.extend(axes);
            }
        }
        InjectiveForm::Invariant | InjectiveForm::NonInjective => {}
    }
}

fn collect_injective_axes_from_slice(
    indices: &[PureExpr],
    view_extents: Option<&[SymExpr]>,
    scope: &VerifyScope,
    out: &mut HashSet<AxisId>,
) {
    let mut seen_divs: Vec<(&PureExpr, &PureExpr)> = Vec::new();
    let mut seen_rems: Vec<(&PureExpr, &PureExpr)> = Vec::new();
    for (dim_idx, idx) in indices.iter().enumerate() {
        let dim_extent = view_extents.and_then(|exts| exts.get(dim_idx));
        collect_injective_axes(idx, dim_extent, scope, out);
        if let PureExpr::Val(v) = unwrap_lossless_cast(idx) {
            if let Some((is_rem, lhs, rhs)) = scope.divrem_defs.get(v) {
                // Only a parallel-invariant divisor `D` makes `(x / D, x % D)` a
                // bijection across parallel lanes.
                if matches!(eval_injective_form(rhs, scope), InjectiveForm::Invariant) {
                    if *is_rem {
                        seen_rems.push((lhs, rhs));
                    } else {
                        seen_divs.push((lhs, rhs));
                    }
                }
            }
        }
    }
    for (dl, dr) in &seen_divs {
        if seen_rems.iter().any(|(rl, rr)| rl == dl && rr == dr) {
            collect_injective_axes(dl, None, scope, out);
        }
    }
}

fn collect_additive_terms<'a>(
    expr: &'a PureExpr,
    val_defs: &'a HashMap<ValId, PureExpr>,
    neg: bool,
    out: &mut Vec<(bool, &'a PureExpr)>,
    depth: usize,
) -> bool {
    if depth == 0 {
        return false;
    }
    match unwrap_lossless_cast(expr) {
        PureExpr::Val(v) => {
            if let Some(rhs) = val_defs.get(v) {
                collect_additive_terms(rhs, val_defs, neg, out, depth - 1)
            } else {
                out.push((neg, expr));
                true
            }
        }
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            ..
        } => collect_additive_terms(arg, val_defs, !neg, out, depth - 1),
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            collect_additive_terms(lhs, val_defs, neg, out, depth - 1)
                && collect_additive_terms(rhs, val_defs, neg, out, depth - 1)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            collect_additive_terms(lhs, val_defs, neg, out, depth - 1)
                && collect_additive_terms(rhs, val_defs, !neg, out, depth - 1)
        }
        other => {
            out.push((neg, other));
            true
        }
    }
}

fn expr_known_divisor(
    expr: &PureExpr,
    g: u64,
    val_defs: &HashMap<ValId, PureExpr>,
    dim_facts: &super::EntryValFacts,
    depth: usize,
) -> u64 {
    if depth == 0 {
        return 1;
    }
    if let Some(c) = pure_const_int(expr) {
        return u64::try_from(c.unsigned_abs()).unwrap_or(1);
    }
    match unwrap_lossless_cast(expr) {
        PureExpr::Val(v) => {
            if let Some(&c) = dim_facts.known_consts.get(v) {
                return u64::from(c);
            }
            if let Some(rhs) = val_defs.get(v) {
                let d = expr_known_divisor(rhs, g, val_defs, dim_facts, depth - 1);
                if d != 1 {
                    return d;
                }
            }
            if let Some(&(_, d)) = dim_facts
                .divisibility
                .iter()
                .find(|&&(dv, d)| dv == *v && d > 0 && d % g == 0)
            {
                return d;
            }
            1
        }
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            ..
        } => expr_known_divisor(arg, g, val_defs, dim_facts, depth - 1),
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            let l = expr_known_divisor(lhs, g, val_defs, dim_facts, depth - 1);
            let r = expr_known_divisor(rhs, g, val_defs, dim_facts, depth - 1);
            l.saturating_mul(r)
        }
        _ => 1,
    }
}

/// Checks `WriteGranularity` packet-alignment for `expr` against `granule`:
/// 1. Every parallel-varying additive term must carry a proven positive stride
///    divisible by `granule` (`stride % granule == 0`).
/// 2. Every remaining (parallel-invariant) additive term must either be proven
///    granule-aligned (`% granule == 0`, including certified `dim_facts.divisibility`),
///    a constant, or at most one positive `0..Const(e)` sequential axis, such that
///    the intra-granule remainder plus sequential span fits strictly inside
///    `min_par_stride` (`(const_base % granule) + e <= min_par_stride`), ensuring
///    no two parallel lanes can share a physical granule word.
fn is_packet_aligned(
    expr: &PureExpr,
    granule: u32,
    scope: &VerifyScope,
    dim_facts: &super::EntryValFacts,
) -> bool {
    if granule <= 1 {
        return true;
    }
    let g = u64::from(granule);
    let mut terms = Vec::new();
    if !collect_additive_terms(expr, &scope.val_defs, false, &mut terms, 16) {
        return false;
    }
    let mut min_par_stride: Option<u64> = None;
    let mut non_par_terms: Vec<(bool, &PureExpr)> = Vec::new();
    for (neg, term) in terms {
        let mut axes = HashSet::new();
        collect_expr_axes(term, &scope.val_all_axes, &mut axes);
        if axes.iter().any(|a| scope.par_axes.contains(a)) {
            let stride = expr_known_divisor(term, g, &scope.val_defs, dim_facts, 16);
            if stride == 0 || stride % g != 0 {
                return false;
            }
            min_par_stride = Some(match min_par_stride {
                Some(prev) => prev.min(stride),
                None => stride,
            });
        } else {
            non_par_terms.push((neg, term));
        }
    }
    let Some(min_stride) = min_par_stride else {
        return false;
    };

    let mut const_base: i128 = 0;
    let mut seq_bound: Option<u64> = None;
    for (neg, term) in non_par_terms {
        if let Some(c) = pure_const_int(term) {
            const_base = if neg {
                const_base.saturating_sub(c)
            } else {
                const_base.saturating_add(c)
            };
            continue;
        }
        let d = expr_known_divisor(term, g, &scope.val_defs, dim_facts, 16);
        if d == 0 || d % g == 0 {
            // Granule-aligned symbolic/loop-invariant base term: shifts all lanes
            // by an integer number of whole granules.
            continue;
        }
        if !neg {
            if let Some(ax) = bare_axis_through_lets(term, &scope.val_defs, 8) {
                if seq_bound.is_none() {
                    if let Some(SymExpr::Const(e)) = scope.axis_bounds.get(&ax) {
                        if *e >= 0 {
                            seq_bound = Some(*e as u64);
                            continue;
                        }
                    }
                }
            }
        }
        return false;
    }
    let span = seq_bound.unwrap_or(1);
    if span == 0 {
        return true;
    }
    const_base >= 0 && ((const_base as u64) % g).saturating_add(span) <= min_stride
}
