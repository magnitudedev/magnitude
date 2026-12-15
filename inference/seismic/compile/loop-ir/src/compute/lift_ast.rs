//! AST body lifter from [`MonomorphizedKernelEntry`] into verified [`Computation`].
//!
//! Lowers parsed, typechecked, and monomorphized `seismic_lang::program::ast::Block`s
//! directly into first-class [`Statement`] statements (`ParFor`, `SeqFor`, `Contract`,
//! `Reduce` with `CertifiedLaw` + `PruneCert`, `ReduceByIndex`, `Scan` with
//! `RecurrenceLaw`, `Publish`, `RingSignal`, `RingStream`, `RingAwait`, `RingPeek`,
//! `RingRetire`, `RingDrain`) with zero AST pattern matching downstream and zero
//! silent `_ => 0` fallbacks.

use crate::CheckReason;
mod arithmetic;
mod checked;
mod range;
mod refinement;
use refinement::{Refinement, Refinements};
mod rht;
pub use rht::{butterfly_indices as fwht_butterfly_indices, sign_expression as rht_sign_expression};
mod results;

use std::collections::{BTreeMap, BTreeSet};

use seismic_lang::ids::RepresentationId;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::{self, RepresentationKind};
use seismic_lang::syntax::ast::UnaryOp as LangUnaryOp;
use seismic_lang::types::DType;
use seismic_lang::program::ast::{
    BinaryOp, Block, EnumDecl, Expr, ExprKind, FnDecl, GenericArgAst, IndexArg, LawExpr, MatchArm,
    Pat, PruneClause, StagedParamAst, Stmt, StructDecl, TypeExpr, UnaryOp, VariantPatFields,
};
use seismic_lang::program::{
    ConstValue, MonomorphizedKernelEntry, NanPolicy, PeekStatus, TieBreakLaw, TractableLayout, ViewBacking,
    ViewDomain, ViewElem, ViewType, WriteGranularity,
};

use crate::{
    AxisId, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, RepackOp, StorageAccess,
    StorageId, SymExpr, TensorId, TensorRole, ValId, WorkDomainKind,
};

use super::lift::{
    init_builder_from_logical_entry, KvMultiPlaneMeta, LiftError, LiftedKernelEntry,
    ComputationBuilder,
};
use super::{
    ComputationBlock, CertifiedLaw, CheckpointDesc, ContractAxis, ContractEpilogue, ContractOperand,
    ContractSpec, IterationDomain, LeaseValId, PruneCert, PrunePrecisionProfile, PruneRule,
    PublishScope, PvContractDesc, RecurrenceLaw, ReduceOutput, RingDrainingArm, RingId,
    RingReadyArm, ScatterMonoidOp, SoftmaxHomomorphism, SoftmaxSummaryKind, Statement, TapeOutputDesc,
};

/// Lift a full [`MonomorphizedKernelEntry`] (metadata + specialized AST body) into a
/// structurally valid [`Computation`] ready for `verify_computation`, `eval_computation`,
/// `seismic_schedule`, and `seismic_codegen::lower`.
pub fn lift_monomorphized_entry(
    mono: &MonomorphizedKernelEntry,
) -> Result<LiftedKernelEntry, LiftError> {
    let entry = &mono.entry;
    // Single source of truth: initialize builder, views (SlabBacking, TractableLayout,
    // WriteGranularity, Host access, MultiPlane aux planes), rings, and cross-launch leases
    // directly from `init_builder_from_logical_entry`.
    let mut init = init_builder_from_logical_entry(entry)?;

    let mut ring_payload_structs: BTreeMap<RingId, (String, Vec<GenericArgAst>)> = BTreeMap::new();
    if let Some(entry_decl) = mono.module_fn_decls.get(&mono.entry_name) {
        for param in &entry_decl.params {
            let inner_ty = match &param.ty {
                TypeExpr::Option(inner) => inner.as_ref(),
                other => other,
            };
            let (rid, payload) = match inner_ty {
                TypeExpr::RingRef { payload, .. } => match init.ring_vars.get(&param.name).copied() {
                    Some(rid) => (rid, payload.as_ref()),
                    None => continue,
                },
                TypeExpr::Lease { payload, .. } => match init.lease_vars.get(&param.name).copied() {
                    Some((_, rid)) => (rid, payload.as_ref()),
                    None => continue,
                },
                _ => continue,
            };
            if let TypeExpr::Named { name, args } = payload {
                ring_payload_structs
                    .entry(rid)
                    .or_insert_with(|| (name.clone(), args.clone()));
            }
        }
    }

    let root_domain = init
        .builder
        .add_work_domain(WorkDomainKind::StraightLine, false);
    let mut root_block = init.builder.new_block(root_domain);

    init.builder.in_exact_scope = mono.specialized_body.is_exact;
    let mut lifter = AstLifter {
        entry,
        symbols: &init.symbols,
        refinements: Refinements::entry(entry, &init)?,
        check_sites: BTreeMap::new(),
        source_span: mono.specialized_body.span,
        builder: &mut init.builder,
        whole_entry_exact: entry.exact_floors.whole_entry,
        consts: entry.bindings.consts.clone(),
        reprs: entry.bindings.reprs.clone(),
        optional_ports: entry.bindings.optional_ports.clone(),
        module_fn_decls: &mono.module_fn_decls,
        module_enums: &mono.module_enums,
        module_structs: &mono.module_structs,
        ring_payload_structs,
        inline_call_stack: Vec::new(),
        dims: init.dim_map,
        symbolic_locals: BTreeMap::new(),
        scalars: init.scalar_vars,
        tuples: init.tuple_vars,
        option_presence: BTreeMap::new(),
        const_bools: BTreeMap::new(),
        tensors: init.tensor_vars,
        topk_tensors: BTreeMap::new(),
        view_slices: BTreeMap::new(),
        tensor_reprs: init.tensor_reprs,
        tensor_dtypes: init.tensor_dtypes,
        tensor_extents: init.tensor_extents,
        tensor_aux_planes: init.tensor_aux_planes,
        tensor_kv_multi_plane: init.tensor_kv_multi_plane,
        rings: init.ring_vars,
        ring_lanes: init.ring_lanes,
        ring_record_counts: init.ring_record_counts,
        leases: init.lease_vars,
        lease_views: BTreeMap::new(),
        pending_streams: BTreeMap::new(),
        axes: BTreeMap::new(),
        contract_offsets: BTreeMap::new(),
        enclosing_par_axes: Vec::new(),
        active_scatter: None,
        chain_source_tags: BTreeMap::new(),
        online_softmax_v_tid: None,
        history_by_value: BTreeMap::new(),
        has_softmax_identity: false,
        rank1_scan_pool: None,
        diagonal_ssm_scan_pool: None,
        target_vec_scratch: None,
    };

    let (result, result_tensors) =
        lifter.lift_entry_results(mono, &init.symbols, &mut root_block)?;
    lifter.isolate_checked_writes(&mut root_block)?;
    let check_sites = lifter.check_sites;
    absorb_direct_contract_epilogues(&mut root_block, &mut init.builder);
    let mut program = init.builder.build(root_block, result);
    program.resolve_observables();

    Ok(LiftedKernelEntry {
        check_sites,
        symbols: init.symbols,
        program,
        result_tensors,
        bind_obligations: entry.schema.bind_obligations.clone(),
        param_tensors: init.param_tensors,
        param_scalars: init.param_scalars,
        param_rings: init.param_rings,
        param_leases: init.param_leases,
    })
}

struct PendingStream {
    ring: RingId,
    lease_in: LeaseValId,
    item_pat: Pat,
    item_body: Block,
}

/// Active `ReduceByIndex` scatter-yield capture state.
#[derive(Clone)]
struct ActiveScatter {
    dst: TensorId,
    // [active, indices..., contribution] in the current lexical scope.
    captured: Option<Vec<(PureExpr, DType)>>,
}

fn multiple_contributions() -> LiftError {
    LiftError::UnsupportedExpr {
        context: "reduce_by_index".into(),
        kind: "multiple contributions on one path".into(),
    }
}

/// A value-producing parallel loop may be the tail of several staged blocks.
/// Discover it before emitting any of the block statements so they run once.
struct ParallelValue<'e> {
    scopes: Vec<(&'e Block, Option<(&'e str, TensorId)>)>,
    pat: &'e Pat,
    domain: &'e Expr,
    body: &'e Block,
}

/// The packed SSA word underlying these exact half-open range endpoints.
pub fn packed_range_value(start: &PureExpr, end: &PureExpr) -> Option<ValId> {
    let PureExpr::Cast { arg, .. } = start else { return None };
    let PureExpr::Val(value) = **arg else { return None };
    let [lo, hi] = range::bounds(PureExpr::Val(value));
    (start == &lo && end == &hi).then_some(value)
}

/// Resolved 1D vector slice `(tid, prefix_indices, optional_start_offset, trailing_extent)`.
#[derive(Clone)]
struct ResolvedVecSlice {
    tid: TensorId,
    prefix: Vec<PureExpr>,
    start_offset: Option<PureExpr>,
    extent: SymExpr,
}

fn offset_index(offset: Option<PureExpr>, index: PureExpr) -> PureExpr {
    match offset {
        Some(offset) => PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(offset),
            rhs: Box::new(index),
            dtype: DType::I32,
        },
        None => index,
    }
}

/// Reusable per-`ParFor` scratch buffer pool for `Rank1Affine` (`HouseholderDelta`/`KimiDelta`)
/// scan chains (`replay` -> `prefix` -> `suffix`) so Metal stays well under its 31-slot buffer limit.
#[derive(Clone)]
struct Rank1ScanScratchPool {
    state_tid: TensorId,
    seq_out_tid: Option<TensorId>,
    q_buf: TensorId,
    k_buf: TensorId,
    v_buf: TensorId,
    b_buf: TensorId,
    d_buf: TensorId,
    per_channel_decay: bool,
}

/// Reusable per-`ParFor` scratch buffer pool for `DiagonalAffine` (`DiagonalSsm`)
/// scan chains (`replay` -> `prefix` -> `suffix`).
#[derive(Clone)]
struct DiagonalSsmScanScratchPool {
    state_tid: TensorId,
    seq_out_tid: Option<TensorId>,
    d_buf: TensorId,
    u_buf: TensorId,
    b_buf: TensorId,
    c_buf: TensorId,
    skip_x_buf: TensorId,
    p_sym: SymExpr,
    n_sym: SymExpr,
}

struct AstLifter<'a> {
    builder: &'a mut ComputationBuilder,
    whole_entry_exact: bool,
    entry: &'a seismic_lang::program::LogicalKernelEntry,
    symbols: &'a std::collections::HashMap<seismic_lang::expr::SymbolId, SymExpr>,
    refinements: Refinements,
    check_sites: BTreeMap<crate::StmtId, seismic_lang::Span>,
    source_span: seismic_lang::Span,
    consts: BTreeMap<String, ConstValue>,
    reprs: BTreeMap<String, RepresentationId>,
    optional_ports: BTreeMap<String, bool>,
    module_fn_decls: &'a BTreeMap<String, FnDecl>,
    module_enums: &'a BTreeMap<String, EnumDecl>,
    module_structs: &'a BTreeMap<String, StructDecl>,
    ring_payload_structs: BTreeMap<RingId, (String, Vec<GenericArgAst>)>,
    inline_call_stack: Vec<String>,
    dims: BTreeMap<String, SymExpr>,
    /// A shape alias belongs to one immutable SSA definition. Assignment,
    /// loop carries and branch joins all introduce a different definition.
    symbolic_locals: BTreeMap<ValId, SymExpr>,
    scalars: BTreeMap<String, (ValId, DType)>,
    tuples: BTreeMap<String, Vec<RegionValue>>,
    /// Tracks real boolean presence expressions for scalar `Option<T>` bindings.
    option_presence: BTreeMap<String, PureExpr>,
    /// Tracks statically known boolean `ValId`s so `if present { opt.unwrap() }` elides dead unwrap arms.
    const_bools: BTreeMap<ValId, bool>,
    tensors: BTreeMap<String, TensorId>,
    /// Paired `(val_tensor, idx_tensor)` scratch tensors produced by `reduce(TopK<K, ...>)`.
    topk_tensors: BTreeMap<String, (TensorId, TensorId)>,
    view_slices: BTreeMap<String, ResolvedVecSlice>,
    tensor_reprs: BTreeMap<TensorId, RepresentationId>,
    tensor_dtypes: BTreeMap<TensorId, DType>,
    tensor_extents: BTreeMap<TensorId, Vec<SymExpr>>,
    tensor_aux_planes: BTreeMap<TensorId, Vec<TensorId>>,
    tensor_kv_multi_plane: BTreeMap<TensorId, KvMultiPlaneMeta>,
    rings: BTreeMap<String, RingId>,
    ring_lanes: BTreeMap<RingId, SymExpr>,
    ring_record_counts: BTreeMap<RingId, SymExpr>,
    /// Leases actively live in the current block scope (`name -> (LeaseValId, RingId)`).
    leases: BTreeMap<String, (LeaseValId, RingId)>,
    /// Ready views scoped to a live `Ready` lease or `RingStream` item (`name -> Vec<TensorId>`).
    lease_views: BTreeMap<String, Vec<TensorId>>,
    /// Pending `let outcome = stream for item in ticket { ... };` waiting for its `match outcome`.
    pending_streams: BTreeMap<String, PendingStream>,
    axes: BTreeMap<String, AxisId>,
    /// Offsets of zero-based contraction counters while lifting their operands.
    contract_offsets: BTreeMap<AxisId, PureExpr>,
    enclosing_par_axes: Vec<(AxisId, SymExpr)>,
    active_scatter: Option<ActiveScatter>,
    /// Tracks `src -> source_tag_val` for `IterationDomain::Chained` (`0 = Left`, `1 = Right`).
    chain_source_tags: BTreeMap<String, ValId>,
    /// Tracks the materialized `[W] f32` value vector tensor inside an `OnlineSoftmax` body.
    online_softmax_v_tid: Option<TensorId>,
    // Key by the exact decoded V destination, not by source names or load order.
    history_by_value: BTreeMap<TensorId, [super::KvCacheSource; 2]>,
    has_softmax_identity: bool,
    /// Reusable scratch pool for chained `Rank1Affine` scans inside a `ParFor`.
    rank1_scan_pool: Option<Rank1ScanScratchPool>,
    /// Reusable scratch pool for chained `DiagonalAffine` scans inside a `ParFor`.
    diagonal_ssm_scan_pool: Option<DiagonalSsmScanScratchPool>,
    /// Optional pre-allocated `[W] f32` scratch tensor to write the next vector op directly into.
    target_vec_scratch: Option<(TensorId, Vec<PureExpr>)>,
}

impl<'a> AstLifter<'a> {
    fn effective_exact(&self, local_exact: bool) -> bool {
        self.whole_entry_exact || self.builder.in_exact_scope || local_exact
    }

    fn lift_block_into(
        &mut self,
        ast: &Block,
        out: &mut ComputationBlock,
    ) -> Result<Option<(PureExpr, DType)>, LiftError> {
        let outer = self.builder.in_exact_scope;
        self.builder.in_exact_scope |= ast.is_exact;
        // Save the outer binding at the point of shadowing, after any
        // earlier assignments in this block. Only declarations are local.
        let mut shadowed = BTreeMap::new();
        let mut names = Vec::new();
        for stmt in &ast.stmts {
            if let Stmt::Let { pat, .. } = stmt {
                collect_pat_names(pat, &mut names);
                for name in &names {
                    shadowed.entry(name.clone()).or_insert_with(|| {
                        (self.scalars.get(name).copied(), self.axes.get(name).copied())
                    });
                }
            }
            self.lift_stmt(stmt, out)?;
            for name in names.drain(..) {
                self.axes.remove(&name);
            }
        }
        let tail = ast.tail.as_deref().map(|e| self.lift_scope_result(e, out)).transpose()?;
        for (name, (scalar, axis)) in shadowed {
            if let Some(axis) = axis {
                self.axes.insert(name.clone(), axis);
            }
            if let Some(scalar) = scalar {
                self.scalars.insert(name, scalar);
            } else {
                self.scalars.remove(&name);
            }
        }
        self.builder.in_exact_scope = outer;
        Ok(tail)
    }

    /// A pure tail would otherwise be folded into the caller's expression
    /// after the lexical floor is gone. Preserve its own producer identity.
    fn lift_scope_result(
        &mut self,
        expr: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        let (value, dtype) = self.lift_expr(expr, out)?;
        let value = if self.builder.in_exact_scope && !matches!(value, PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent {..}) {
            PureExpr::Val(self.emit_let(value, dtype, out))
        } else {
            value
        };
        Ok((value, dtype))
    }

    fn lift_stmt(&mut self, stmt: &Stmt, out: &mut ComputationBlock) -> Result<(), LiftError> {
        match stmt {
            Stmt::ParFor {
                pat, domain, body, ..
            } => {
                let wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::Parallel, true);
                let prev_axes = self.axes.clone();
                let prev_par = self.enclosing_par_axes.clone();
                let prev_pool = self.rank1_scan_pool.take();
                let prev_ssm_pool = self.diagonal_ssm_scan_pool.take();
                let iter_axes = self.lower_loop_axes(pat, domain, out)?;
                let mut child = self.builder.new_block(wd);
                self.lift_block_into(body, &mut child)?;
                self.axes = prev_axes;
                self.enclosing_par_axes = prev_par;
                self.rank1_scan_pool = prev_pool;
                self.diagonal_ssm_scan_pool = prev_ssm_pool;
                self.builder.push_stmt(
                    out,
                    Statement::ParFor {
                        domain: wd,
                        axes: iter_axes,
                        body: child,
                    },
                );
                Ok(())
            }

            Stmt::SeqFor {
                pat, domain, body, ..
            } => {
                let mut pat_shadowed = BTreeSet::new();
                insert_pat_names(pat, &mut pat_shadowed);
                let mut assigned_outer = BTreeSet::new();
                collect_assigned_scalars_in_block(
                    body,
                    &self.scalars,
                    &pat_shadowed,
                    &mut assigned_outer,
                );

                // Pattern 1: `for (row, mixed) in chain(prefix.zip(prefix_out), suffix.zip(suffix_out))`
                // Emit one sequential loop per chained segment so BOTH prefix and suffix rows execute.
                if let ExprKind::Call { callee, args, .. } = &domain.kind {
                    if matches!(&callee.kind, ExprKind::Ident(s) if s == "chain") && !args.is_empty()
                    {
                        for arg in args {
                            if !assigned_outer.is_empty() {
                                self.lift_carried_seq_for_domain(
                                    pat,
                                    arg,
                                    None,
                                    body,
                                    &assigned_outer,
                                    out,
                                )?;
                                continue;
                            }
                            let wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::SequentialCarry, true);
                            let prev_axes = self.axes.clone();
                            let prev_par = self.enclosing_par_axes.clone();
                            let prev_views = self.view_slices.clone();
                            let prev_scalars = self.scalars.clone();
                            let iter_axes = self.lower_loop_axes(pat, arg, out)?;
                            let mut child = self.builder.new_block(wd);
                            self.lift_block_into(body, &mut child)?;
                            self.axes = prev_axes;
                            self.enclosing_par_axes = prev_par;
                            self.view_slices = prev_views;
                            self.scalars = prev_scalars;
                            self.builder.push_stmt(
                                out,
                                Statement::SeqFor {
                                    domain: wd,
                                    axes: iter_axes,
                                    body: child,
                                },
                            );
                        }
                        return Ok(());
                    }
                }
                // Pattern 2: `for (local, row) in seg.enumerate()` where `seg` is a `Range<M>` (u64):
                // bind `row` to the loop axis `seg.start..seg.end` and `local = row - seg.start`.
                if let ExprKind::MethodCall {
                    receiver,
                    method,
                    args,
                } = &domain.kind
                {
                    if method == "enumerate"
                        && args.is_empty()
                        && !matches!(
                            &receiver.kind,
                            ExprKind::MethodCall { method: m, .. } if m == "flatten"
                        )
                    {
                        let mut names = Vec::new();
                        collect_pat_names(pat, &mut names);
                        if names.len() == 2 {
                            if !assigned_outer.is_empty() {
                                let row_pat = Pat::Ident(names[1].clone(), domain.span);
                                self.lift_carried_seq_for_domain(
                                    &row_pat,
                                    receiver,
                                    Some(names[0].as_str()),
                                    body,
                                    &assigned_outer,
                                    out,
                                )?;
                                return Ok(());
                            }
                            let wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::SequentialCarry, true);
                            let prev_axes = self.axes.clone();
                            let prev_par = self.enclosing_par_axes.clone();
                            let prev_scalars = self.scalars.clone();
                            let row_pat = Pat::Ident(names[1].clone(), domain.span);
                            let iter_axes = self.lower_loop_axes(&row_pat, receiver, out)?;
                            let mut child = self.builder.new_block(wd);
                            if let Some(IterationDomain::RaggedRange { axis, start, .. }) =
                                iter_axes.first()
                            {
                                let local_v = self.emit_let(
                                    PureExpr::Binary {
                                        op: PureBinaryOp::Sub,
                                        lhs: Box::new(PureExpr::Axis(*axis)),
                                        rhs: Box::new(start.clone()),
                                        dtype: DType::U32,
                                    },
                                    DType::U32,
                                    &mut child,
                                );
                                self.scalars.insert(names[0].clone(), (local_v, DType::U32));
                            } else if let Some(IterationDomain::Range { axis, start, .. }) =
                                iter_axes.first()
                            {
                                let start_expr = self.emit_sym_as_pure(start, &mut child)?;
                                let local_v = self.emit_let(
                                    PureExpr::Binary {
                                        op: PureBinaryOp::Sub,
                                        lhs: Box::new(PureExpr::Axis(*axis)),
                                        rhs: Box::new(start_expr),
                                        dtype: DType::I32,
                                    },
                                    DType::I32,
                                    &mut child,
                                );
                                self.scalars.insert(names[0].clone(), (local_v, DType::I32));
                            }
                            self.lift_block_into(body, &mut child)?;
                            self.axes = prev_axes;
                            self.enclosing_par_axes = prev_par;
                            self.scalars = prev_scalars;
                            self.builder.push_stmt(
                                out,
                                Statement::SeqFor {
                                    domain: wd,
                                    axes: iter_axes,
                                    body: child,
                                },
                            );
                            return Ok(());
                        }
                    }
                }
                if !assigned_outer.is_empty() {
                    return self.lift_carried_seq_for_domain(
                        pat,
                        domain,
                        None,
                        body,
                        &assigned_outer,
                        out,
                    );
                }
                let wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                let prev_axes = self.axes.clone();
                let prev_par = self.enclosing_par_axes.clone();
                let prev_pool = self.rank1_scan_pool.take();
                let prev_ssm_pool = self.diagonal_ssm_scan_pool.take();
                let prev_scalars = self.scalars.clone();
                let iter_axes = self.lower_loop_axes(pat, domain, out)?;
                let mut child = self.builder.new_block(wd);
                self.lift_block_into(body, &mut child)?;
                self.axes = prev_axes;
                self.enclosing_par_axes = prev_par;
                self.rank1_scan_pool = prev_pool;
                self.diagonal_ssm_scan_pool = prev_ssm_pool;
                self.scalars = prev_scalars;
                self.builder.push_stmt(
                    out,
                    Statement::SeqFor {
                        domain: wd,
                        axes: iter_axes,
                        body: child,
                    },
                );
                Ok(())
            }

            Stmt::ReduceByIndex {
                law,
                pat,
                domain,
                body,
                ..
            } => {
                let wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::AssociativeReduce, true);
                let prev_axes = self.axes.clone();
                let prev_par = self.enclosing_par_axes.len();
                let prev_scalars = self.scalars.clone();
                let mut child = self.builder.new_block(wd);
                let iter_domain = self.lower_flat_domain_into(pat, domain, &mut child, out)?;
                let op = match law {
                    LawExpr::Named { name, .. } => match name.as_str() {
                        "Sum" => ScatterMonoidOp::Add,
                        "Max" => ScatterMonoidOp::Max,
                        "Min" => ScatterMonoidOp::Min,
                        "BitOr" | "Or" => ScatterMonoidOp::BitOr,
                        "BitAnd" => ScatterMonoidOp::BitAnd,
                        "BitXor" => ScatterMonoidOp::BitXor,
                        other => {
                            return Err(LiftError::UnsupportedExpr {
                                context: "reduce_by_index law".into(),
                                kind: other.to_string(),
                            });
                        }
                    },
                    LawExpr::Product { .. } => {
                        return Err(LiftError::UnsupportedExpr {
                            context: "reduce_by_index law".into(),
                            kind: "Product".into(),
                        });
                    }
                };
                let dst = self.find_into_target_tensor(body).ok_or_else(|| {
                    LiftError::UnknownTensor("reduce_by_index missing `into dst[...]` target".into())
                })?;
                let dtype = self.tensor_dtypes.get(&dst).copied().unwrap_or(DType::U32);

                let prev_scatter = self.active_scatter.replace(ActiveScatter {
                    dst,
                    captured: None,
                });
                self.lift_block_into(body, &mut child)?;
                let finished_scatter = self.active_scatter.take();
                self.active_scatter = prev_scatter;

                if let Some(values) = finished_scatter.and_then(|sc| sc.captured) {
                    child.yields.extend(values.into_iter().map(|(e, dt)| RegionValue::Scalar(e, dt)));
                }

                self.axes = prev_axes;
                self.enclosing_par_axes.truncate(prev_par);
                self.scalars = prev_scalars;
                self.builder.push_stmt(
                    out,
                    Statement::ReduceByIndex {
                        domain: wd,
                        iter_domain,
                        op,
                        dst,
                        dtype,
                        index_certified_unique: false,
                        body: child,
                    },
                );
                Ok(())
            }

            Stmt::Publish { targets, .. } => {
                let mut tids = Vec::with_capacity(targets.len());
                for t in targets {
                    if let Some(&tid) = self.tensors.get(t) {
                        tids.push(tid);
                        if let Some(aux_tids) = self.tensor_aux_planes.get(&tid) {
                            tids.extend_from_slice(aux_tids);
                        }
                    } else if self.optional_ports.get(t) == Some(&false) {
                        // Absent staged optional view: nothing to publish.
                        continue;
                    } else {
                        return Err(LiftError::UnknownTensor(t.clone()));
                    }
                }
                if !tids.is_empty() {
                    self.builder.push_scoped(out, |scope| Statement::Publish {
                        scope,
                        tensors: tids,
                        publish_scope: PublishScope::BatchLocal,
                    });
                }
                Ok(())
            }

            Stmt::Collective {
                op,
                src,
                dst,
                peer_rank,
                scope: mem_scope,
                is_exact,
                ..
            } => {
                let src_tid = *self
                    .tensors
                    .get(src)
                    .ok_or_else(|| LiftError::UnknownTensor(src.clone()))?;
                let dst_tid = *self
                    .tensors
                    .get(dst)
                    .ok_or_else(|| LiftError::UnknownTensor(dst.clone()))?;
                let lifted_peer = match peer_rank {
                    Some(p) => Some(self.lift_expr(p, out)?.0),
                    None => None,
                };
                // Service is expressed over the full logical message. AllGather
                // assembles that message at the destination. ReduceScatter
                // partitions it at the source. Keep dynamic axes symbolic.
                let payload = if *op == seismic_lang::program::CollectiveOp::AllGather {
                    dst_tid
                } else {
                    src_tid
                };
                let repr = self.tensor_reprs.get(&src_tid).copied().ok_or_else(|| {
                    LiftError::UnknownTensor(src.clone())
                })?;
                let unsupported = || LiftError::UnsupportedExpr {
                    context: "collective payload".into(),
                    kind: "collective endpoints require the same dense element representation".into(),
                };
                if self.tensor_reprs.get(&dst_tid) != Some(&repr) {
                    return Err(unsupported());
                }
                let RepresentationKind::Dense(dtype) = registry::representation_info(repr).kind else {
                    return Err(unsupported());
                };
                let extents = self.tensor_extents.get(&payload).ok_or_else(|| {
                    LiftError::UnknownTensor(format!("collective payload shape {payload:?}"))
                })?;
                let elem_count = extents.iter().cloned()
                    .reduce(|count, extent| SymExpr::Mul(Box::new(count), Box::new(extent)))
                    .unwrap_or(SymExpr::Const(1));
                let exact_floor = self.effective_exact(*is_exact);
                self.builder.push_scoped(out, |scope| Statement::Collective {
                    scope,
                    op: *op,
                    src: src_tid,
                    dst: dst_tid,
                    elem_count,
                    dtype,
                    ranks: Vec::new(),
                    peer_rank: lifted_peer,
                    memory_scope: *mem_scope,
                    exact_floor,
                    precision_target: None,
                });
                Ok(())
            }

            Stmt::Let {
                is_exact,
                pat,
                ty,
                value,
                ..
            } => self.at_source(value.span, |this| {
                this.lift_let(pat, ty.as_ref(), value, *is_exact, out)
            }),

            Stmt::Assign { target, value, .. } => {
                self.at_source(value.span, |this| this.lift_assign(target, value, out))
            }

            Stmt::IntoAssign { value, target, .. } => {
                if matches!(target.kind, ExprKind::Ident(_)) {
                    return self.at_source(value.span, |this| this.lift_assign(target, value, out));
                }
                let (val_expr, val_dt) = self.lift_expr(value, out)?;
                let ExprKind::Index { receiver, indices } = &target.kind else {
                    return Err(LiftError::UnsupportedExpr {
                        context: "IntoAssign target".into(),
                        kind: format!("{:?}", target.kind),
                    });
                };
                let tname = root_ident_of(receiver).ok_or_else(|| {
                    LiftError::UnknownTensor("IntoAssign target has no root tensor".into())
                })?;
                let &tid = self
                    .tensors
                    .get(&tname)
                    .ok_or_else(|| LiftError::UnknownTensor(tname.clone()))?;
                let mut values = Vec::with_capacity(indices.len() + 2);
                values.push((PureExpr::Const(ReferenceScalar::Bool(true)), DType::Bool));
                for ia in indices {
                    match ia {
                        IndexArg::Expr(e) => values.push(self.lift_expr(e, out)?),
                        IndexArg::FullSlice | IndexArg::RangeSlice(_, _) => {
                            return Err(LiftError::InvalidSlice {
                                reason: "slice index not supported in IntoAssign".into(),
                            });
                        }
                    }
                }
                if self.refinements.tensors.contains_key(&tid) {
                    return Err(LiftError::UnsupportedExpr {
                        context: "refined scatter".into(),
                        kind: "reduction law does not prove the destination bound".into(),
                    });
                }
                if let Some(sc) = self.active_scatter.as_mut() {
                    if sc.dst != tid {
                        return Err(LiftError::UnsupportedExpr {
                            context: "IntoAssign target mismatch".into(),
                            kind: format!("expected {:?}, got {:?}", sc.dst, tid),
                        });
                    }
                    if sc.captured.is_some() {
                        return Err(multiple_contributions());
                    }
                    let dtype = self.tensor_dtypes[&tid];
                    values.push((cast_pure_if_needed(val_expr, val_dt, dtype), dtype));
                    sc.captured = Some(values);
                    Ok(())
                } else {
                    Err(LiftError::UnsupportedExpr {
                        context: "IntoAssign outside ReduceByIndex".into(),
                        kind: tname,
                    })
                }
            }

            // Function tails are handled by function_tail. A return here would
            // need an early exit from the enclosing control-flow region.
            Stmt::Return { .. } => Err(LiftError::UnsupportedExpr {
                context: "nested control flow".into(),
                kind: "non-local return".into(),
            }),

            Stmt::Expr { expr, .. } => {
                let _ = self.lift_expr(expr, out)?;
                Ok(())
            }
        }
    }

    fn lift_assign(
        &mut self,
        target: &Expr,
        value: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        if let ExprKind::Ident(var_name) = &target.kind {
            let (mut val_expr, mut val_dt) = self.lift_expr(value, out)?;
            let expected = self.scalars.get(var_name)
                .and_then(|(id, _)| self.refinements.scalars.get(id)).cloned();
            if let Some(r) = &expected {
                val_expr = self.refine(r, val_expr, val_dt, out)?;
                val_dt = r.storage();
            }
            let v = self.emit_let(val_expr, val_dt, out);
            if let Some(r) = expected { self.refinements.scalars.insert(v, r); }
            self.scalars.insert(var_name.clone(), (v, val_dt));
            self.option_presence.remove(var_name);
            return Ok(());
        }
        let ExprKind::Index { receiver, indices } = &target.kind else {
            return Err(LiftError::UnsupportedExpr {
                context: "Assign target".into(),
                kind: format!("{:?}", target.kind),
            });
        };
        let tname = root_ident_of(receiver)
            .ok_or_else(|| LiftError::UnknownTensor("Assign target has no root tensor".into()))?;
        let projection = self.view_slices.get(&tname).cloned();
        let tid = projection.as_ref().map(|slice| slice.tid)
            .or_else(|| self.tensors.get(&tname).copied())
            .ok_or_else(|| LiftError::UnknownTensor(tname.clone()))?;

        let has_slice = indices
            .iter()
            .any(|ia| matches!(ia, IndexArg::FullSlice | IndexArg::RangeSlice(_, _)));

        if !has_slice {
            let (value, from) = self.lift_expr(value, out)?;
            let to = self.tensor_dtypes.get(&tid).copied().unwrap_or(from);
            let val_expr = self.store_value(tid, value, from, to, out)?;
            let (mut idx_exprs, mut offset) = match projection {
                Some(slice) => (slice.prefix, slice.start_offset),
                None => (Vec::with_capacity(indices.len()), None),
            };
            for ia in indices {
                if let IndexArg::Expr(e) = ia {
                    idx_exprs.push(offset_index(offset.take(), self.lift_expr(e, out)?.0));
                }
            }
            self.builder.push_scoped(out, |scope| Statement::Store {
                scope,
                tensor: tid,
                indices: idx_exprs,
                value: val_expr,
            });
            return Ok(());
        }

        if projection.is_some() {
            return Err(LiftError::InvalidSlice {
                reason: format!("bulk assignment through subview `{tname}`"),
            });
        }

        // Exact byte/packet-level repack for non-dense representations:
        // `dst[prefix..., ..] = encode<U>(decode(src[src_prefix..., ..]))`
        // lowers directly to `Statement::Repack` (`Identity` or `Convert`) instead of
        // an illegal element-wise `Statement::Store` into a packed quantized tensor.
        if self.try_emit_packed_repack_slice_store(tid, indices, value, out)? {
            return Ok(());
        }

        // Materialize vector-producing RHS expressions (e.g. `prepare_encode_key`, `prepare_encode_value`,
        // `prepare_head`, `norm_head`, `rotate_head`, `layer_norm`) ONCE before any sliced store loop
        // (dense or multi-plane KV) so they are never recomputed per element.
        let materialized_rhs: Option<Expr> = if matches!(
            &value.kind,
            ExprKind::Call { .. } | ExprKind::If { .. } | ExprKind::Block(_)
        ) {
            if let Some(vsl) = self.try_lift_vector_expr(value, out)? {
                let mat_tid = if vsl.prefix.is_empty() && vsl.start_offset.is_none() {
                    vsl.tid
                } else {
                    let tmp = self.alloc_local_scratch(vec![vsl.extent.clone()], DType::F32, out);
                    self.emit_copy_vec_slice(&vsl, tmp, DType::F32, out)?;
                    tmp
                };
                let tmp_name = format!("__vec_rhs_{}", mat_tid.0);
                self.tensors.insert(tmp_name.clone(), mat_tid);
                Some(Expr {
                    kind: ExprKind::Ident(tmp_name),
                    span: value.span,
                })
            } else {
                None
            }
        } else {
            None
        };
        let value = materialized_rhs.as_ref().unwrap_or(value);

        if let Some(kv_meta) = self.tensor_kv_multi_plane.get(&tid).cloned() {
            if indices.len() >= 1
                && matches!(indices.last(), Some(IndexArg::FullSlice))
                && indices[..indices.len() - 1]
                    .iter()
                    .all(|ia| matches!(ia, IndexArg::Expr(_)))
            {
                let mut prefix_indices = Vec::with_capacity(indices.len() - 1);
                for ia in &indices[..indices.len() - 1] {
                    if let IndexArg::Expr(e) = ia {
                        prefix_indices.push(self.lift_expr(e, out)?.0);
                    }
                }
                return self.emit_kv_multi_plane_slice_store(
                    tid,
                    &kv_meta,
                    &prefix_indices,
                    value,
                    out,
                );
            }
        }

        // Preserve slices (`FullSlice` / `RangeSlice`) by lowering to a structured `ParFor`
        // over all sliced axes instead of collapsing slices to `0` or `start`.
        let extents = self
            .tensor_extents
            .get(&tid)
            .cloned()
            .unwrap_or_default();
        let mut loop_domains = Vec::new();
        let mut dst_indices = Vec::with_capacity(indices.len());
        let mut slice_axes = Vec::new();
        for (dim_i, ia) in indices.iter().enumerate() {
            match ia {
                IndexArg::Expr(e) => {
                    dst_indices.push(self.lift_expr(e, out)?.0);
                }
                IndexArg::FullSlice => {
                    let ext = extents.get(dim_i).cloned().ok_or_else(|| {
                        LiftError::InvalidSlice {
                            reason: format!("FullSlice on axis {dim_i} exceeds rank of {tname}"),
                        }
                    })?;
                    let ax = self.builder.fresh_axis();
                    loop_domains.push(IterationDomain::Range {
                        axis: ax,
                        start: SymExpr::Const(0),
                        end: ext,
                        step: SymExpr::Const(1),
                    });
                    slice_axes.push(PureExpr::Axis(ax));
                    dst_indices.push(PureExpr::Axis(ax));
                }
                IndexArg::RangeSlice(a, b) => {
                    let start = self.eval_sym_expr(a)?;
                    let end = self.eval_sym_expr(b)?;
                    let ax = self.builder.fresh_axis();
                    loop_domains.push(IterationDomain::Range {
                        axis: ax,
                        start,
                        end,
                        step: SymExpr::Const(1),
                    });
                    slice_axes.push(PureExpr::Axis(ax));
                    dst_indices.push(PureExpr::Axis(ax));
                }
            }
        }

        let slices_packed_axis = self.builder.view_granularity(tid).is_some_and(|g| {
            let packed_width = g
                .data_word_elems
                .max(g.scale_block_elems.unwrap_or(1));
            packed_width > 1
                && g.packed_axis.is_some_and(|pa| {
                    matches!(
                        indices.get(pa),
                        Some(IndexArg::FullSlice | IndexArg::RangeSlice(_, _))
                    )
                })
        });

        let wd = self.builder.add_work_domain(
            if slices_packed_axis {
                WorkDomainKind::SequentialCarry
            } else {
                WorkDomainKind::Parallel
            },
            true,
        );
        let mut slice_body = self.builder.new_block(wd);
        let dst_dtype = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
        let val_expr = self.lift_sliced_rhs(value, &slice_axes, dst_dtype, Some(tid), &mut slice_body)?;
        self.builder.push_scoped(&mut slice_body, |scope| Statement::Store {
            scope,
            tensor: tid,
            indices: dst_indices,
            value: val_expr,
        });
        let loop_stmt = if slices_packed_axis {
            Statement::SeqFor {
                domain: wd,
                axes: loop_domains,
                body: slice_body,
            }
        } else {
            Statement::ParFor {
                domain: wd,
                axes: loop_domains,
                body: slice_body,
            }
        };
        self.builder.push_stmt(out, loop_stmt);
        Ok(())
    }

    /// Lower `dst[prefix..., ..] = encode<U>(decode(src[src_prefix..., ..]))` into
    /// `Statement::Repack` whenever `dst` is a non-dense (packed/external/quantized)
    /// representation and not a KV multi-plane projection.
    fn try_emit_packed_repack_slice_store(
        &mut self,
        dst_tid: TensorId,
        dst_indices: &[IndexArg],
        value: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<bool, LiftError> {
        let Some(&dst_repr) = self.tensor_reprs.get(&dst_tid) else {
            return Ok(false);
        };
        if self.tensor_kv_multi_plane.contains_key(&dst_tid) {
            return Ok(false);
        }
        let dst_info = registry::representation_info(dst_repr);
        if matches!(dst_info.kind, RepresentationKind::Dense(_)) {
            return Ok(false);
        }
        if dst_indices.is_empty()
            || !matches!(dst_indices.last(), Some(IndexArg::FullSlice))
            || !dst_indices[..dst_indices.len() - 1]
                .iter()
                .all(|ia| matches!(ia, IndexArg::Expr(_)))
        {
            return Ok(false);
        }

        // Unwrap `encode<U>(...)` and `decode(...)` wrappers.
        fn unwrap_call<'b>(expr: &'static str, e: &'b Expr) -> Option<&'b Expr> {
            if let ExprKind::Call { callee, args, .. } = &e.kind {
                if args.len() == 1 {
                    let fname = match &callee.kind {
                        ExprKind::Ident(n) => n.as_str(),
                        ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
                        _ => "",
                    };
                    if fname == expr {
                        return Some(&args[0]);
                    }
                }
            }
            None
        }
        let mut inner = value;
        if let Some(e) = unwrap_call("encode", inner) {
            inner = e;
        }
        if let Some(e) = unwrap_call("decode", inner) {
            inner = e;
        }
        let ExprKind::Index {
            receiver: src_recv,
            indices: src_indices,
        } = &inner.kind
        else {
            return Ok(false);
        };
        if src_indices.is_empty()
            || !matches!(src_indices.last(), Some(IndexArg::FullSlice))
            || !src_indices[..src_indices.len() - 1]
                .iter()
                .all(|ia| matches!(ia, IndexArg::Expr(_)))
        {
            return Ok(false);
        }
        let Some(src_name) = root_ident_of(src_recv) else {
            return Ok(false);
        };
        let Some(&src_tid) = self.tensors.get(&src_name) else {
            return Ok(false);
        };
        let Some(&src_repr) = self.tensor_reprs.get(&src_tid) else {
            return Ok(false);
        };
        let Some(dst_extents) = self.tensor_extents.get(&dst_tid).cloned() else {
            return Ok(false);
        };
        let Some(k_ext) = dst_extents.last().cloned() else {
            return Ok(false);
        };

        let (op, k_units, rows_per_unit) = if src_repr == dst_repr {
            let k_units = match &dst_info.kind {
                RepresentationKind::PackedRows(row_layout) => {
                    crate::packed_row_stride_chunks_sym(row_layout, &k_ext)
                }
                RepresentationKind::Packed(pkt) => SymExpr::CeilDiv(
                    Box::new(k_ext),
                    Box::new(SymExpr::Const(i64::from(pkt.group))),
                )
                .simplify(),
                RepresentationKind::External(ext) if ext.planes.is_none() => SymExpr::CeilDiv(
                    Box::new(k_ext),
                    Box::new(SymExpr::Const(i64::from(ext.logical_group))),
                )
                .simplify(),
                _ => return Ok(false),
            };
            (RepackOp::Identity(dst_repr), k_units, 1u64)
        } else if let Some(conv) = registry::representation_conversion(src_repr, dst_repr) {
            let geom = crate::repack_unit_geometry(conv.id);
            let row_packets = SymExpr::CeilDiv(
                Box::new(k_ext),
                Box::new(SymExpr::Const(geom.group as i64)),
            );
            let k_units = if geom.k_unit_packets == 1 {
                row_packets.simplify()
            } else {
                SymExpr::CeilDiv(
                    Box::new(row_packets),
                    Box::new(SymExpr::Const(geom.k_unit_packets as i64)),
                )
                .simplify()
            };
            (RepackOp::Convert(conv.id), k_units, geom.rows_per_unit)
        } else {
            return Ok(false);
        };

        let mut dst_prefix = Vec::with_capacity(dst_indices.len() - 1);
        for ia in &dst_indices[..dst_indices.len() - 1] {
            if let IndexArg::Expr(e) = ia {
                dst_prefix.push(self.lift_expr(e, out)?.0);
            }
        }
        let mut src_prefix = Vec::with_capacity(src_indices.len() - 1);
        for ia in &src_indices[..src_indices.len() - 1] {
            if let IndexArg::Expr(e) = ia {
                src_prefix.push(self.lift_expr(e, out)?.0);
            }
        }

        let (dst_batch_indices, row_expr) = if dst_prefix.is_empty() {
            (Vec::new(), None)
        } else {
            let last = dst_prefix.pop().unwrap();
            (dst_prefix, Some(last))
        };
        let src_batch_indices = if src_prefix.is_empty() {
            Vec::new()
        } else {
            src_prefix.pop();
            src_prefix
        };

        let emit_k_loop =
            |this: &mut Self, row_unit: Option<PureExpr>, target_block: &mut ComputationBlock| {
                let k_wd = this
                    .builder
                    .add_work_domain(WorkDomainKind::Parallel, true);
                let k_ax = this.builder.fresh_axis();
                let mut k_body = this.builder.new_block(k_wd);
                this.builder.push_scoped(&mut k_body, |scope| Statement::Repack {
                    scope,
                    op,
                    src: src_tid,
                    dst: dst_tid,
                    src_batch_indices: src_batch_indices.clone(),
                    src_byte_offset: None,
                    dst_batch_indices: dst_batch_indices.clone(),
                    row_unit,
                    k_unit: PureExpr::Axis(k_ax),
                });
                this.builder.push_stmt(
                    target_block,
                    Statement::ParFor {
                        domain: k_wd,
                        axes: vec![IterationDomain::Range {
                            axis: k_ax,
                            start: SymExpr::Const(0),
                            end: k_units.clone(),
                            step: SymExpr::Const(1),
                        }],
                        body: k_body,
                    },
                );
            };

        if rows_per_unit > 1 {
            if let Some(row_e) = row_expr {
                let tile_c = PureExpr::Const(ReferenceScalar::I32(rows_per_unit as i32));
                let quot_v = self.builder.fresh_val();
                let rem_v = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    Statement::DivRem {
                        dst: quot_v,
                        is_rem: false,
                        lhs: row_e.clone(),
                        rhs: tile_c.clone(),
                        dtype: DType::I32,
                    },
                );
                self.builder.push_stmt(
                    out,
                    Statement::DivRem {
                        dst: rem_v,
                        is_rem: true,
                        lhs: row_e,
                        rhs: tile_c,
                        dtype: DType::I32,
                    },
                );
                let is_tile_head = PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(PureExpr::Val(rem_v)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                    dtype: DType::Bool,
                };
                let then_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::StraightLine, true);
                let else_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::StraightLine, false);
                let mut then_block = self.builder.new_block(then_wd);
                let else_block = self.builder.new_block(else_wd);
                emit_k_loop(self, Some(PureExpr::Val(quot_v)), &mut then_block);
                self.builder.push_stmt(
                    out,
                    Statement::If {
                        cond: is_tile_head,
                        then_block,
                        else_block,
                        joins: Vec::new(),
                    },
                );
                return Ok(true);
            }
        }

        emit_k_loop(self, row_expr, out);
        Ok(true)
    }

    /// Decode one logical element from a multi-plane quantized view using its
    /// typed [`seismic_lang::registry::MultiPlaneReprProjection`]:
    /// reads the packed code word from `tid` (`codes` plane) and per-group
    /// coefficients from `kv_meta.coeffs_tid` (`coeffs` plane) at `scale_slot`
    /// and optional `bias_slot`.
    fn emit_kv_multi_plane_load(
        &mut self,
        tid: TensorId,
        kv_meta: &KvMultiPlaneMeta,
        indices: &[PureExpr],
        out: &mut ComputationBlock,
    ) -> (PureExpr, DType) {
        let proj = kv_meta.proj;
        let last = indices.len().saturating_sub(1);
        let col = indices
            .get(last)
            .cloned()
            .unwrap_or(PureExpr::Const(ReferenceScalar::I32(0)));
        let prefix = &indices[..last];

        let word_idx = PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs: Box::new(col.clone()),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                proj.elems_per_word.trailing_zeros() as i32,
            ))),
            dtype: DType::I32,
        };
        let mut codes_indices = Vec::with_capacity(indices.len());
        codes_indices.extend_from_slice(prefix);
        codes_indices.push(word_idx);
        let word_val = self.builder.fresh_val();
        self.builder.push_scoped(out, |scope| Statement::Load {
            scope,
            dst: word_val,
            tensor: tid,
            indices: codes_indices,
            dtype: proj.word_dtype,
            component: None,
        });

        let lane = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(col.clone()),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                (proj.elems_per_word - 1) as i32,
            ))),
            dtype: DType::I32,
        };
        let shift_i32 = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(lane),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(proj.code_bits as i32))),
            dtype: DType::I32,
        };
        let shift_u32 = PureExpr::Cast {
            arg: Box::new(shift_i32),
            from: DType::I32,
            to: proj.word_dtype,
        };
        let shifted = PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs: Box::new(PureExpr::Val(word_val)),
            rhs: Box::new(shift_u32),
            dtype: proj.word_dtype,
        };
        let code_u32 = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(shifted),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(proj.max_code))),
            dtype: proj.word_dtype,
        };
        let code_f32 = PureExpr::Cast {
            arg: Box::new(code_u32),
            from: proj.word_dtype,
            to: proj.decoded_dtype,
        };

        let grp = PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs: Box::new(col),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                proj.group.trailing_zeros() as i32,
            ))),
            dtype: DType::I32,
        };
        let coeff_base = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(grp),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                proj.coeffs_per_group as i32,
            ))),
            dtype: DType::I32,
        };
        let slot_index = |base: &PureExpr, slot: u32| -> PureExpr {
            if slot == 0 {
                base.clone()
            } else {
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(base.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(slot as i32))),
                    dtype: DType::I32,
                }
            }
        };

        let mut scale_indices = Vec::with_capacity(indices.len());
        scale_indices.extend_from_slice(prefix);
        scale_indices.push(slot_index(&coeff_base, proj.scale_slot));
        let scale_val = self.builder.fresh_val();
        self.builder.push_scoped(out, |scope| Statement::Load {
            scope,
            dst: scale_val,
            tensor: kv_meta.coeffs_tid,
            indices: scale_indices,
            dtype: proj.coeff_dtype,
            component: None,
        });
        let scale_f32 = if proj.coeff_dtype == proj.decoded_dtype {
            PureExpr::Val(scale_val)
        } else {
            PureExpr::Cast {
                arg: Box::new(PureExpr::Val(scale_val)),
                from: proj.coeff_dtype,
                to: proj.decoded_dtype,
            }
        };

        let decoded = if let Some(b_slot) = proj.bias_slot {
            let mut bias_indices = Vec::with_capacity(indices.len());
            bias_indices.extend_from_slice(prefix);
            bias_indices.push(slot_index(&coeff_base, b_slot));
            let bias_val = self.builder.fresh_val();
            self.builder.push_scoped(out, |scope| Statement::Load {
                scope,
                dst: bias_val,
                tensor: kv_meta.coeffs_tid,
                indices: bias_indices,
                dtype: proj.coeff_dtype,
                component: None,
            });
            let bias_f32 = if proj.coeff_dtype == proj.decoded_dtype {
                PureExpr::Val(bias_val)
            } else {
                PureExpr::Cast {
                    arg: Box::new(PureExpr::Val(bias_val)),
                    from: proj.coeff_dtype,
                    to: proj.decoded_dtype,
                }
            };
            PureExpr::Fma {
                a: Box::new(code_f32),
                b: Box::new(scale_f32),
                c: Box::new(bias_f32),
                dtype: proj.decoded_dtype,
            }
        } else {
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(code_f32),
                rhs: Box::new(scale_f32),
                dtype: proj.decoded_dtype,
            }
        };
        (decoded, proj.decoded_dtype)
    }

    /// Encode a full logical slice `target[prefix..., ..] = encode<K>(src)` into the two dense
    /// planes of a multi-plane quantized view driven by [`seismic_lang::registry::MultiPlaneReprProjection`],
    /// in a sequential per-group loop owned by the enclosing `par for` thread.
    fn emit_kv_multi_plane_slice_store(
        &mut self,
        tid: TensorId,
        kv_meta: &KvMultiPlaneMeta,
        prefix_indices: &[PureExpr],
        value: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let proj = kv_meta.proj;
        if !proj.writable {
            return Err(LiftError::InvalidMultiPlaneLayout {
                param: format!("tensor_{}", tid.0),
                reason: "cannot encode into read-only multi-plane projection".into(),
            });
        }
        // Unwrap `encode<K>(inner)` wrapper if present.
        let inner_rhs = match &value.kind {
            ExprKind::Call { callee, args, .. } if !args.is_empty() => {
                let fname = match &callee.kind {
                    ExprKind::Ident(n) => n.as_str(),
                    ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
                    _ => "",
                };
                if fname == "encode" {
                    &args[0]
                } else {
                    value
                }
            }
            _ => value,
        };

        // Fast path: if `inner_rhs` is already an encoded multi-plane slice with the exact same
        // projection (`history_k[dst, kv, ..] = prepared_k[row, kv, ..]`), copy `(codes, coeffs)`
        // directly without re-encoding (preserving single-pass quantization bit-for-bit!).
        if let Some(src_slice) = self.try_resolve_vec_slice(inner_rhs, out)? {
            if src_slice.start_offset.is_none() {
                if let Some(src_meta) = self.tensor_kv_multi_plane.get(&src_slice.tid).cloned() {
                    if src_meta.proj == proj {
                        let extents = self
                            .tensor_extents
                            .get(&tid)
                            .cloned()
                            .unwrap_or_default();
                        let last_ext = extents.last().cloned().ok_or_else(|| {
                            LiftError::InvalidSlice {
                                reason: "multi-plane KV plane copy requires non-empty extents"
                                    .into(),
                            }
                        })?;
                        let total_words = SymExpr::FloorDiv(
                            Box::new(last_ext.clone()),
                            Box::new(SymExpr::Const(i64::from(proj.elems_per_word))),
                        )
                        .simplify();
                        let total_coeffs = SymExpr::Mul(
                            Box::new(SymExpr::FloorDiv(
                                Box::new(last_ext),
                                Box::new(SymExpr::Const(i64::from(proj.group))),
                            )),
                            Box::new(SymExpr::Const(i64::from(proj.coeffs_per_group))),
                        )
                        .simplify();

                        let w_wd = self
                            .builder
                            .add_work_domain(WorkDomainKind::ControlLoop, true);
                        let w_ax = self.builder.fresh_axis();
                        let mut w_body = self.builder.new_block(w_wd);
                        let mut src_w_idx = src_slice.prefix.clone();
                        src_w_idx.push(PureExpr::Axis(w_ax));
                        let w_val = self.builder.fresh_val();
                        self.builder.push_scoped(&mut w_body, |scope| Statement::Load {
                            scope,
                            dst: w_val,
                            tensor: src_slice.tid,
                            indices: src_w_idx,
                            dtype: proj.word_dtype,
                            component: None,
                        });
                        let mut dst_w_idx = prefix_indices.to_vec();
                        dst_w_idx.push(PureExpr::Axis(w_ax));
                        self.builder.push_scoped(&mut w_body, |scope| Statement::Store {
                            scope,
                            tensor: tid,
                            indices: dst_w_idx,
                            value: PureExpr::Val(w_val),
                        });
                        self.builder.push_stmt(
                            out,
                            Statement::SeqFor {
                                domain: w_wd,
                                axes: vec![IterationDomain::Range {
                                    axis: w_ax,
                                    start: SymExpr::Const(0),
                                    end: total_words,
                                    step: SymExpr::Const(1),
                                }],
                                body: w_body,
                            },
                        );

                        let c_wd = self
                            .builder
                            .add_work_domain(WorkDomainKind::ControlLoop, true);
                        let c_ax = self.builder.fresh_axis();
                        let mut c_body = self.builder.new_block(c_wd);
                        let mut src_c_idx = src_slice.prefix;
                        src_c_idx.push(PureExpr::Axis(c_ax));
                        let c_val = self.builder.fresh_val();
                        self.builder.push_scoped(&mut c_body, |scope| Statement::Load {
                            scope,
                            dst: c_val,
                            tensor: src_meta.coeffs_tid,
                            indices: src_c_idx,
                            dtype: proj.coeff_dtype,
                            component: None,
                        });
                        let mut dst_c_idx = prefix_indices.to_vec();
                        dst_c_idx.push(PureExpr::Axis(c_ax));
                        self.builder.push_scoped(&mut c_body, |scope| Statement::Store {
                            scope,
                            tensor: kv_meta.coeffs_tid,
                            indices: dst_c_idx,
                            value: PureExpr::Val(c_val),
                        });
                        self.builder.push_stmt(
                            out,
                            Statement::SeqFor {
                                domain: c_wd,
                                axes: vec![IterationDomain::Range {
                                    axis: c_ax,
                                    start: SymExpr::Const(0),
                                    end: total_coeffs,
                                    step: SymExpr::Const(1),
                                }],
                                body: c_body,
                            },
                        );
                        return Ok(());
                    }
                }
            }
        }

        // Materialize vector-producing RHS expressions (e.g. `prepare_encode_key` / `prepare_head`
        // / `if let Some(fk) = fresh_k { ... }`) ONCE before the group quantization loop.
        let materialized_rhs = self.try_lift_vector_expr(inner_rhs, out)?;

        let extents = self
            .tensor_extents
            .get(&tid)
            .cloned()
            .unwrap_or_default();
        let last_ext = extents.last().cloned().ok_or_else(|| LiftError::InvalidSlice {
            reason: "multi-plane KV slice store requires non-empty tensor extents".into(),
        })?;
        if let SymExpr::Const(n) = last_ext.simplify() {
            if n < 0 {
                return Err(LiftError::InvalidMultiPlaneLayout {
                    param: format!("tensor_{}", tid.0),
                    reason: format!("negative trailing extent {n} in multi-plane slice store"),
                });
            }
            proj.validate_logical_last_extent(n as u64).map_err(|reason| {
                LiftError::InvalidMultiPlaneLayout {
                    param: format!("tensor_{}", tid.0),
                    reason,
                }
            })?;
        }
        let num_groups = SymExpr::FloorDiv(
            Box::new(last_ext),
            Box::new(SymExpr::Const(i64::from(proj.group))),
        )
        .simplify();

        let grp_wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let grp_ax = self.builder.fresh_axis();
        let mut grp_body = self.builder.new_block(grp_wd);

        let group_i32 = proj.group as i32;
        let grp_base_c = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Axis(grp_ax)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(group_i32))),
            dtype: DType::I32,
        };

        // 1. Reduce group `lo = min` (when bias plane present) and `hi = max` over `0..group`.
        let mut emit_group_reduce = |law: CertifiedLaw, body_out: &mut ComputationBlock| -> Result<ValId, LiftError> {
            let r_wd = self
                .builder
                .add_work_domain(WorkDomainKind::ControlLoop, true);
            let i_ax = self.builder.fresh_axis();
            let mut elem_body = self.builder.new_block(r_wd);
            let c_expr = PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(grp_base_c.clone()),
                rhs: Box::new(PureExpr::Axis(i_ax)),
                dtype: DType::I32,
            };
            let xv = if let Some(ref mat) = materialized_rhs {
                let (v, dt) = self.emit_vec_slice_load(mat, c_expr, &mut elem_body);
                self.ensure_f32(v, dt)
            } else {
                self.lift_sliced_rhs(inner_rhs, &[c_expr], DType::F32, None, &mut elem_body)?
            };
            elem_body.yields.push(RegionValue::Scalar(xv, DType::F32));
            let res_val = self.builder.fresh_val();
            self.builder.push_stmt(
                body_out,
                Statement::Reduce {
                    domain: r_wd,
                    iter_domain: IterationDomain::Range {
                        axis: i_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(i64::from(proj.group)),
                        step: SymExpr::Const(1),
                    },
                    law,
                    pre_prune_body: None,
                    prune: None,
                    element_body: elem_body,
                    outputs: vec![ReduceOutput::Scalar {
                        dst: res_val,
                        dtype: DType::F32,
                    }],
                    exact_floor: false,
                    precision_target: None,
                },
            );
            Ok(res_val)
        };

        let lo_val = if proj.bias_slot.is_some() {
            Some(emit_group_reduce(
                CertifiedLaw::Min {
                    dtype: DType::F32,
                    nan: NanPolicy::Propagate,
                },
                &mut grp_body,
            )?)
        } else {
            None
        };
        let hi_val = emit_group_reduce(
            CertifiedLaw::Max {
                dtype: DType::F32,
                nan: NanPolicy::Propagate,
            },
            &mut grp_body,
        )?;

        let max_code_f = proj.max_code as f32;
        let span_f32 = match lo_val {
            Some(lo) => PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(PureExpr::Val(hi_val)),
                rhs: Box::new(PureExpr::Val(lo)),
                dtype: DType::F32,
            },
            None => PureExpr::Val(hi_val),
        };
        let inv_max_code_f = 1.0f32 / max_code_f;
        let scale_raw = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(span_f32),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                inv_max_code_f.to_bits(),
            ))),
            dtype: DType::F32,
        };
        let scale_stored_val = if proj.coeff_dtype == DType::F32 {
            self.emit_let(scale_raw, DType::F32, &mut grp_body)
        } else {
            self.emit_let(
                PureExpr::Cast {
                    arg: Box::new(scale_raw),
                    from: DType::F32,
                    to: proj.coeff_dtype,
                },
                proj.coeff_dtype,
                &mut grp_body,
            )
        };
        let bias_stored_val = lo_val.map(|lo| {
            if proj.coeff_dtype == DType::F32 {
                lo
            } else {
                self.emit_let(
                    PureExpr::Cast {
                        arg: Box::new(PureExpr::Val(lo)),
                        from: DType::F32,
                        to: proj.coeff_dtype,
                    },
                    proj.coeff_dtype,
                    &mut grp_body,
                )
            }
        });

        // 2. Store `scale` and optional `bias` into `coeffs` plane at their declared slots.
        let coeff_base = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Axis(grp_ax)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                proj.coeffs_per_group as i32,
            ))),
            dtype: DType::I32,
        };
        let slot_index = |base: &PureExpr, slot: u32| -> PureExpr {
            if slot == 0 {
                base.clone()
            } else {
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(base.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(slot as i32))),
                    dtype: DType::I32,
                }
            }
        };
        let mut scale_dst_indices = Vec::with_capacity(prefix_indices.len() + 1);
        scale_dst_indices.extend_from_slice(prefix_indices);
        scale_dst_indices.push(slot_index(&coeff_base, proj.scale_slot));
        self.builder.push_scoped(&mut grp_body, |scope| Statement::Store {
            scope,
            tensor: kv_meta.coeffs_tid,
            indices: scale_dst_indices,
            value: PureExpr::Val(scale_stored_val),
        });
        if let (Some(b_slot), Some(bias_val)) = (proj.bias_slot, bias_stored_val) {
            let mut bias_dst_indices = Vec::with_capacity(prefix_indices.len() + 1);
            bias_dst_indices.extend_from_slice(prefix_indices);
            bias_dst_indices.push(slot_index(&coeff_base, b_slot));
            self.builder.push_scoped(&mut grp_body, |scope| Statement::Store {
                scope,
                tensor: kv_meta.coeffs_tid,
                indices: bias_dst_indices,
                value: PureExpr::Val(bias_val),
            });
        }

        let scale_f32_val = if proj.coeff_dtype == DType::F32 {
            scale_stored_val
        } else {
            self.emit_let(
                PureExpr::Cast {
                    arg: Box::new(PureExpr::Val(scale_stored_val)),
                    from: proj.coeff_dtype,
                    to: DType::F32,
                },
                DType::F32,
                &mut grp_body,
            )
        };
        let bias_f32_val = bias_stored_val.map(|bv| {
            if proj.coeff_dtype == DType::F32 {
                bv
            } else {
                self.emit_let(
                    PureExpr::Cast {
                        arg: Box::new(PureExpr::Val(bv)),
                        from: proj.coeff_dtype,
                        to: DType::F32,
                    },
                    DType::F32,
                    &mut grp_body,
                )
            }
        });
        let safe_scale_val = self.emit_let(
            PureExpr::Select {
                cond: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Gt,
                    lhs: Box::new(PureExpr::Val(scale_f32_val)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))),
                    dtype: DType::Bool,
                }),
                then_val: Box::new(PureExpr::Val(scale_f32_val)),
                else_val: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                dtype: DType::F32,
            },
            DType::F32,
            &mut grp_body,
        );
        let recip_val = self.builder.fresh_val();
        self.builder.push_stmt(
            &mut grp_body,
            Statement::DivRem {
                dst: recip_val,
                is_rem: false,
                lhs: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                rhs: PureExpr::Val(safe_scale_val),
                dtype: DType::F32,
            },
        );
        let inv_val = self.emit_let(
            PureExpr::Select {
                cond: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Gt,
                    lhs: Box::new(PureExpr::Val(scale_f32_val)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))),
                    dtype: DType::Bool,
                }),
                then_val: Box::new(PureExpr::Val(recip_val)),
                else_val: Box::new(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))),
                dtype: DType::F32,
            },
            DType::F32,
            &mut grp_body,
        );

        // 3. Pack quantized codes into `codes` plane (`proj.words_per_group` words/group).
        let words_per_group = proj.words_per_group;
        let word_wd = self
            .builder
            .add_work_domain(WorkDomainKind::SequentialCarry, true);
        let w_ax = self.builder.fresh_axis();
        let mut word_body = self.builder.new_block(word_wd);

        let word_base_c = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(grp_base_c),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Axis(w_ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                    proj.elems_per_word as i32,
                ))),
                dtype: DType::I32,
            }),
            dtype: DType::I32,
        };

        let mut packed: Option<PureExpr> = None;
        for b in 0..proj.elems_per_word {
            let c_expr = if b == 0 {
                word_base_c.clone()
            } else {
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(word_base_c.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(b as i32))),
                    dtype: DType::I32,
                }
            };
            let xv = if let Some(ref mat) = materialized_rhs {
                let (v, dt) = self.emit_vec_slice_load(mat, c_expr, &mut word_body);
                self.ensure_f32(v, dt)
            } else {
                self.lift_sliced_rhs(inner_rhs, &[c_expr], DType::F32, None, &mut word_body)?
            };
            let centered = match bias_f32_val {
                Some(bv) => PureExpr::Binary {
                    op: PureBinaryOp::Sub,
                    lhs: Box::new(xv),
                    rhs: Box::new(PureExpr::Val(bv)),
                    dtype: DType::F32,
                },
                None => xv,
            };
            let scaled = PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(centered),
                rhs: Box::new(PureExpr::Val(inv_val)),
                dtype: DType::F32,
            };
            let rounded = PureExpr::Math {
                op: match proj.rounding {
                    registry::QuantRoundingMode::NearestEven => PureMathOp::Rint,
                },
                args: vec![scaled],
                dtype: DType::F32,
            };
            let clamped = PureExpr::Math {
                op: PureMathOp::Min,
                args: vec![
                    PureExpr::Math {
                        op: PureMathOp::Max,
                        args: vec![
                            rounded,
                            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                        ],
                        dtype: DType::F32,
                    },
                    PureExpr::Const(ReferenceScalar::F32(max_code_f.to_bits())),
                ],
                dtype: DType::F32,
            };
            let q_u32 = PureExpr::Cast {
                arg: Box::new(clamped),
                from: DType::F32,
                to: proj.word_dtype,
            };
            let shifted = if b == 0 {
                q_u32
            } else {
                PureExpr::Binary {
                    op: PureBinaryOp::Shl,
                    lhs: Box::new(q_u32),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(b * proj.code_bits))),
                    dtype: proj.word_dtype,
                }
            };
            packed = Some(match packed {
                None => shifted,
                Some(acc) => PureExpr::Binary {
                    op: PureBinaryOp::BitOr,
                    lhs: Box::new(acc),
                    rhs: Box::new(shifted),
                    dtype: proj.word_dtype,
                },
            });
        }

        let word_out_idx = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Axis(grp_ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                    words_per_group as i32,
                ))),
                dtype: DType::I32,
            }),
            rhs: Box::new(PureExpr::Axis(w_ax)),
            dtype: DType::I32,
        };
        let mut code_dst_indices = Vec::with_capacity(prefix_indices.len() + 1);
        code_dst_indices.extend_from_slice(prefix_indices);
        code_dst_indices.push(word_out_idx);
        self.builder.push_scoped(&mut word_body, |scope| Statement::Store {
            scope,
            tensor: tid,
            indices: code_dst_indices,
            value: packed.unwrap_or(PureExpr::Const(ReferenceScalar::U32(0))),
        });

        self.builder.push_stmt(
            &mut grp_body,
            Statement::SeqFor {
                domain: word_wd,
                axes: vec![IterationDomain::Range {
                    axis: w_ax,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(i64::from(words_per_group)),
                    step: SymExpr::Const(1),
                }],
                body: word_body,
            },
        );

        self.builder.push_stmt(
            out,
            Statement::SeqFor {
                domain: grp_wd,
                axes: vec![IterationDomain::Range {
                    axis: grp_ax,
                    start: SymExpr::Const(0),
                    end: num_groups,
                    step: SymExpr::Const(1),
                }],
                body: grp_body,
            },
        );
        Ok(())
    }

    fn lift_sliced_rhs(
        &mut self,
        value: &Expr,
        slice_axes: &[PureExpr],
        dst_dtype: DType,
        target: Option<TensorId>,
        slice_body: &mut ComputationBlock,
    ) -> Result<PureExpr, LiftError> {
        let convert = |this: &mut Self, expr: PureExpr, dt: DType, block: &mut ComputationBlock| {
            match target {
                Some(id) => this.store_value(id, expr, dt, dst_dtype, block),
                None => Ok(cast_pure_if_needed(expr, dt, dst_dtype)),
            }
        };
        match &value.kind {
            ExprKind::Ident(name) if name == "zeros" => {
                let zero = PureExpr::Const(match dst_dtype {
                    DType::F32 | DType::F16 | DType::BF16 => ReferenceScalar::F32(0.0f32.to_bits()),
                    DType::U32 => ReferenceScalar::U32(0),
                    DType::I32 => ReferenceScalar::I32(0),
                    DType::U64 => ReferenceScalar::U64(0),
                    DType::Bool => ReferenceScalar::Bool(false),
                });
                convert(self, zero, dst_dtype, slice_body)
            }
            ExprKind::Ident(src_name) if self.tensors.contains_key(src_name) => {
                let src_tid = self.tensors[src_name];
                if let Some(kv_meta) = self.tensor_kv_multi_plane.get(&src_tid).cloned() {
                    let (decoded, _) =
                        self.emit_kv_multi_plane_load(src_tid, &kv_meta, slice_axes, slice_body);
                    return Ok(decoded);
                }
                let dt = self
                    .tensor_dtypes
                    .get(&src_tid)
                    .copied()
                    .unwrap_or(dst_dtype);
                let tmp = self.builder.fresh_val();
                self.builder.push_scoped(slice_body, |scope| Statement::Load {
                    scope,
                    dst: tmp,
                    tensor: src_tid,
                    indices: slice_axes.to_vec(),
                    dtype: dt,
                    component: None,
                });
                self.loaded_value(src_tid, tmp, dt, slice_body)?;
                convert(self, PureExpr::Val(tmp), dt, slice_body)
            }
            ExprKind::Index { receiver, indices } => {
                let Some(src_name) = root_ident_of(receiver) else {
                    let (e, dt) = self.lift_expr(value, slice_body)?;
                    return convert(self, e, dt, slice_body);
                };
                let Some(&src_tid) = self.tensors.get(&src_name) else {
                    let (e, dt) = self.lift_expr(value, slice_body)?;
                    return convert(self, e, dt, slice_body);
                };
                let dt = self
                    .tensor_dtypes
                    .get(&src_tid)
                    .copied()
                    .unwrap_or(dst_dtype);
                let mut src_indices = Vec::with_capacity(indices.len());
                let mut slice_cursor = 0usize;
                for ia in indices {
                    match ia {
                        IndexArg::Expr(e) => {
                            src_indices.push(self.lift_expr(e, slice_body)?.0);
                        }
                        IndexArg::FullSlice | IndexArg::RangeSlice(_, _) => {
                            let ax_e = slice_axes
                                .get(slice_cursor)
                                .cloned()
                                .unwrap_or(PureExpr::Const(ReferenceScalar::U32(0)));
                            slice_cursor += 1;
                            src_indices.push(ax_e);
                        }
                    }
                }
                if let Some(kv_meta) = self.tensor_kv_multi_plane.get(&src_tid).cloned() {
                    let (decoded, _) =
                        self.emit_kv_multi_plane_load(src_tid, &kv_meta, &src_indices, slice_body);
                    return Ok(decoded);
                }
                let tmp = self.builder.fresh_val();
                self.builder.push_scoped(slice_body, |scope| Statement::Load {
                    scope,
                    dst: tmp,
                    tensor: src_tid,
                    indices: src_indices,
                    dtype: dt,
                    component: None,
                });
                self.loaded_value(src_tid, tmp, dt, slice_body)?;
                convert(self, PureExpr::Val(tmp), dt, slice_body)
            }
            ExprKind::Block(b) => {
                for stmt in &b.stmts {
                    self.lift_stmt(stmt, slice_body)?;
                }
                if let Some(tail) = &b.tail {
                    self.lift_sliced_rhs(tail, slice_axes, dst_dtype, target, slice_body)
                } else {
                    Ok(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())))
                }
            }
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let (cond, _) = self.lift_expr(cond, slice_body)?;
                let (Some(tail), Some(other)) = (&then_branch.tail, else_branch) else {
                    return Err(LiftError::InvalidSlice { reason: "missing slice branch value".into() });
                };
                // Neither a load nor a failed refinement in the untaken arm
                // may run. Leave a pure pair of values as a select.
                let then_wd = self.builder.add_work_domain(WorkDomainKind::StraightLine, false);
                let else_wd = self.builder.add_work_domain(WorkDomainKind::StraightLine, false);
                let mut then_block = self.builder.new_block(then_wd);
                let mut else_block = self.builder.new_block(else_wd);
                let outer = self.scalars.clone();
                for stmt in &then_branch.stmts {
                    self.lift_stmt(stmt, &mut then_block)?;
                }
                let tv = self.lift_sliced_rhs(tail, slice_axes, dst_dtype, target, &mut then_block)?;
                self.scalars = outer.clone();
                let ev = self.lift_sliced_rhs(other, slice_axes, dst_dtype, target, &mut else_block)?;
                self.scalars = outer;
                if then_block.stmts.is_empty() && else_block.stmts.is_empty() {
                    return Ok(PureExpr::Select {
                        cond: Box::new(cond), then_val: Box::new(tv),
                        else_val: Box::new(ev), dtype: dst_dtype,
                    });
                }
                let join = self.builder.fresh_val();
                self.builder.push_stmt(slice_body, Statement::If {
                    cond, then_block, else_block,
                    joins: vec![(
                        RegionParam::Scalar(join, dst_dtype),
                        RegionValue::Scalar(tv, dst_dtype),
                        RegionValue::Scalar(ev, dst_dtype),
                    )],
                });
                Ok(PureExpr::Val(join))
            }
            ExprKind::Call { callee, args, .. } if !args.is_empty() => {
                let fname = match &callee.kind {
                    ExprKind::Ident(n) => n.as_str(),
                    ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
                    _ => "",
                };
                if fname == "encode"
                    || fname == "decode"
                    || self.reprs.contains_key(fname)
                    || DType::from_name(fname).is_some()
                {
                    return self.lift_sliced_rhs(&args[0], slice_axes, dst_dtype, target, slice_body);
                }
                let (e, dt) = self.lift_expr(value, slice_body)?;
                convert(self, e, dt, slice_body)
            }
            _ => {
                let (e, dt) = self.lift_expr(value, slice_body)?;
                convert(self, e, dt, slice_body)
            }
        }
    }

    fn lift_let(
        &mut self,
        pat: &Pat,
        ty: Option<&TypeExpr>,
        value: &Expr,
        is_exact: bool,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let prev_exact = self.builder.in_exact_scope;
        if is_exact {
            self.builder.in_exact_scope = true;
        }
        let res = if let Some(expected) = ty.map(|t| self.refinement(t)).transpose()?.flatten() {
            let (expr, dt) = self.lift_expr(value, out)?;
            let checked = self.refine(&expected, expr, dt, out)?;
            let id = self.emit_let(checked, expected.storage(), out);
            self.bind_pat_scalar(pat, id, expected.storage());
            self.refinements.scalars.insert(id, expected);
            Ok(())
        } else {
            self.lift_let_inner(pat, ty, value, is_exact, out)
        };
        self.builder.in_exact_scope = prev_exact;
        res
    }

    fn parallel_value<'e>(&self, mut expr: &'e Expr) -> Option<ParallelValue<'e>> {
        let mut scopes = Vec::new();
        loop {
            let (block, binding) = match &expr.kind {
                ExprKind::ParFor { pat, domain, body } => {
                    return Some(ParallelValue { scopes, pat, domain, body });
                }
                ExprKind::Block(block) => (block, None),
                // Absent ports are eliminated by monomorphization. Present ports
                // retain the pattern so the branch can bind the actual view.
                ExprKind::IfLet { pat: Pat::Some(inner, _), scrutinee, then_branch, .. } => {
                    let ExprKind::Ident(port) = &scrutinee.kind else { return None };
                    let Pat::Ident(name, _) = inner.as_ref() else { return None };
                    let tid = *self.tensors.get(port)?;
                    (then_branch, Some((name.as_str(), tid)))
                }
                _ => return None,
            };
            expr = block.tail.as_deref()?;
            if binding.is_some() || !block.stmts.is_empty() {
                scopes.push((block, binding));
            }
        }
    }

    fn lift_par_for_into_tensor(
        &mut self,
        tid: TensorId,
        dtype: DType,
        prefix_indices: Vec<PureExpr>,
        value: ParallelValue<'_>,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let ParallelValue { scopes, pat: loop_pat, domain, body } = value;
        let scoped = (!scopes.is_empty()).then(|| (
            self.scalars.clone(), self.tensors.clone(), self.view_slices.clone(),
            self.tuples.clone(), self.option_presence.clone(),
        ));
        let mut assigned_outer = BTreeSet::new();
        let outer_exact = self.builder.in_exact_scope;
        for (block, binding) in scopes {
            self.builder.in_exact_scope |= block.is_exact;
            if let Some((name, tensor)) = binding {
                self.tensors.insert(name.to_owned(), tensor);
            }
            collect_assigned_scalars_in_block(
                block, &self.scalars, &BTreeSet::new(), &mut assigned_outer,
            );
            for stmt in &block.stmts {
                self.lift_stmt(stmt, out)?;
            }
        }
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::Parallel, true);
        let prev_axes = self.axes.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let iter_axes = self.lower_loop_axes(loop_pat, domain, out)?;
        let mut all_indices = prefix_indices;
        for dom in &iter_axes {
            // A yielded value writes at the iteration coordinates. Its domain
            // must cover the declared axis exactly. Effect-only bodies choose
            // their own destination indices and have no such correspondence.
            if body.tail.is_some() {
                let axis = all_indices.len();
                let extent = self.tensor_extents[&tid].get(axis);
                if !matches!((dom, extent),
                    (IterationDomain::Range {
                        start: SymExpr::Const(0), end, step: SymExpr::Const(1), ..
                    }, Some(expected)) if end.simplify() == expected.simplify()
                ) {
                    return Err(LiftError::UnsupportedExpr {
                        context: "parallel tensor result".into(),
                        kind: format!("axis {axis} domain {dom:?} does not cover {extent:?}"),
                    });
                }
            }
            let ax = match dom {
                IterationDomain::Range { axis, .. }
                | IterationDomain::RaggedRange { axis, .. }
                | IterationDomain::SpanList { axis, .. } => *axis,
                IterationDomain::Chained { elem_axis, .. } => *elem_axis,
            };
            all_indices.push(PureExpr::Axis(ax));
        }
        let mut child = self.builder.new_block(wd);
        self.builder.in_exact_scope |= body.is_exact;
        for stmt in &body.stmts {
            self.lift_stmt(stmt, &mut child)?;
        }
        if let Some(tail) = &body.tail {
            match self.parallel_value(tail) {
                Some(inner) => {
                    self.lift_par_for_into_tensor(tid, dtype, all_indices, inner, &mut child)?;
                }
                None => {
                    let full_extents = self.tensor_extents.get(&tid).cloned().unwrap_or_default();
                    let plane = self.tensor_kv_multi_plane.get(&tid)
                        .filter(|_| all_indices.len() + 1 == full_extents.len())
                        .cloned();
                    if let Some(kv_meta) = plane {
                        self.emit_kv_multi_plane_slice_store(
                            tid, &kv_meta, &all_indices, tail, &mut child,
                        )?;
                    } else if all_indices.len() < full_extents.len() {
                        let materialized_vec = if all_indices.len() + 1 == full_extents.len() {
                            let prev_target = if dtype == DType::F32 {
                                self.target_vec_scratch
                                    .replace((tid, all_indices.clone()))
                            } else {
                                self.target_vec_scratch.take()
                            };
                            let res = self.try_lift_vector_expr(tail, &mut child)?;
                            self.target_vec_scratch = prev_target;
                            res
                        } else {
                            None
                        };
                        let already_in_place = materialized_vec.as_ref().is_some_and(|vsl| {
                            vsl.tid == tid
                                && vsl.prefix == all_indices
                                && vsl.start_offset.is_none()
                        });
                        if !already_in_place {
                            let rem_wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::Parallel, true);
                            let mut rem_domains = Vec::new();
                            let mut rem_axes = Vec::new();
                            let mut full_indices = all_indices;
                            for ext in &full_extents[full_indices.len()..] {
                                let ax = self.builder.fresh_axis();
                                rem_domains.push(IterationDomain::Range {
                                    axis: ax,
                                    start: SymExpr::Const(0),
                                    end: ext.clone(),
                                    step: SymExpr::Const(1),
                                });
                                rem_axes.push(PureExpr::Axis(ax));
                                full_indices.push(PureExpr::Axis(ax));
                            }
                            let mut rem_body = self.builder.new_block(rem_wd);
                            let val_expr = if let Some(vsl) = materialized_vec {
                                let (v, vdt) = self.emit_vec_slice_load(
                                    &vsl,
                                    rem_axes[0].clone(),
                                    &mut rem_body,
                                );
                                self.store_value(tid, v, vdt, dtype, &mut rem_body)?
                            } else {
                                self.lift_sliced_rhs(tail, &rem_axes, dtype, Some(tid), &mut rem_body)?
                            };
                            self.builder.push_scoped(&mut rem_body, |scope| Statement::Store {
                                scope,
                                tensor: tid,
                                indices: full_indices,
                                value: val_expr,
                            });
                            self.builder.push_stmt(
                                &mut child,
                                Statement::ParFor {
                                    domain: rem_wd,
                                    axes: rem_domains,
                                    body: rem_body,
                                },
                            );
                        }
                    } else {
                        let (tail_val, tail_dt) = self.lift_expr(tail, &mut child)?;
                        let coerced = self.store_value(tid, tail_val, tail_dt, dtype, &mut child)?;
                        self.builder.push_scoped(&mut child, |scope| Statement::Store {
                            scope,
                            tensor: tid,
                            indices: all_indices,
                            value: coerced,
                        });
                    }
                }
            }
        }
        self.builder.in_exact_scope = outer_exact;
        if let Some((scalars, tensors, slices, tuples, presence)) = scoped {
            self.tensors = tensors;
            self.view_slices = slices;
            self.tuples = tuples;
            self.option_presence = presence;
            self.commit_scoped_scalar_updates(scalars, &assigned_outer);
        }
        self.axes = prev_axes;
        self.enclosing_par_axes = prev_par;
        self.builder.push_stmt(
            out,
            Statement::ParFor {
                domain: wd,
                axes: iter_axes,
                body: child,
            },
        );
        Ok(())
    }

    fn tensor_ident(&self, expr: &Expr) -> Option<TensorId> {
        match &expr.kind {
            ExprKind::Ident(name) => self.tensors.get(name).copied(),
            _ => None,
        }
    }

    /// Keep tuple structure until a pattern consumes it. A tensor component
    /// is a view of the original argument and never a scalar placeholder.
    fn tuple_value(
        &mut self,
        expr: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<Option<Vec<RegionValue>>, LiftError> {
        let elems = match &expr.kind {
            ExprKind::Ident(name) => return Ok(self.tuples.get(name).cloned()),
            ExprKind::Tuple(elems) => elems,
            _ => return Ok(None),
        };
        let mut values = Vec::with_capacity(elems.len());
        for elem in elems {
            if let Some(nested) = self.tuple_value(elem, out)? {
                values.push(RegionValue::Tuple(nested));
            } else if let Some(id) = self.tensor_ident(elem) {
                values.push(RegionValue::Tensor(id));
            } else if let Some(value) = self.aggregate_call(elem, out)? {
                values.push(value);
            } else {
                let (expr, dtype) = self.lift_expr(elem, out)?;
                values.push(RegionValue::Scalar(expr, dtype));
            }
        }
        Ok(Some(values))
    }

    /// A tuple-typed argument has no scalar slot. A scalar with a companion
    /// score/index pair or presence bit still needs its scalar value.
    fn tuple_argument(
        &mut self,
        ty: &TypeExpr,
        expr: &Expr,
        dims: &mut BTreeMap<String, SymExpr>,
        out: &mut ComputationBlock,
    ) -> Result<Vec<RegionValue>, LiftError> {
        let parts = if let Some(parts) = self.tuple_value(expr, out)? {
            parts
        } else if let Some(RegionValue::Tuple(parts)) = self.aggregate_call(expr, out)? {
            parts
        } else {
            return Err(LiftError::UnsupportedExpr {
                context: "tuple argument".into(),
                kind: format!("{:?}", expr.kind),
            });
        };
        self.infer_tuple_dims(ty, &parts, dims);
        Ok(parts)
    }

    fn infer_tuple_dims(
        &self,
        ty: &TypeExpr,
        values: &[RegionValue],
        dims: &mut BTreeMap<String, SymExpr>,
    ) {
        let TypeExpr::Tuple(fields) = ty else { return };
        for (field, value) in fields.iter().zip(values) {
            match value {
                RegionValue::Tensor(id) => {
                    if let Some(extents) = self.tensor_extents.get(id) {
                        infer_dims_from_view_type(field, extents, dims);
                    }
                }
                RegionValue::Tuple(parts) => self.infer_tuple_dims(field, parts, dims),
                RegionValue::Scalar(..) => {}
            }
        }
    }

    // A tuple or an alias can leave a scope without a statement of its own.
    // Keep each source leaf's constraint on its real producer.
    fn preserve_exact_alias(&mut self, value: &mut RegionValue, out: &mut ComputationBlock) {
        match value {
            RegionValue::Scalar(expr, dtype) => {
                *expr = PureExpr::Val(self.emit_let(expr.clone(), *dtype, out));
            }
            RegionValue::Tensor(id) => self.builder.require_exact_tensor(*id),
            RegionValue::Tuple(parts) => {
                for part in parts { self.preserve_exact_alias(part, out); }
            }
        }
    }

    fn bind_value(
        &mut self,
        pat: &Pat,
        mut value: RegionValue,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        if self.builder.in_exact_scope && matches!(pat, Pat::Ident(..)) {
            self.preserve_exact_alias(&mut value, out);
        }
        match (pat, value) {
            (Pat::Wildcard(_), _) => {}
            (Pat::Tuple(pats, _), RegionValue::Tuple(parts)) if pats.len() == parts.len() => {
                for (pat, part) in pats.iter().zip(parts) {
                    self.bind_value(pat, part, out)?;
                }
            }
            (Pat::Ident(name, _), value) => {
                self.tuples.remove(name);
                self.scalars.remove(name);
                self.tensors.remove(name);
                self.view_slices.remove(name);
                match value {
                    RegionValue::Scalar(expr, dtype) => {
                        let id = match expr {
                            PureExpr::Val(id) => id,
                            _ => self.emit_let(expr, dtype, out),
                        };
                        self.scalars.insert(name.clone(), (id, dtype));
                    }
                    RegionValue::Tensor(id) => {
                        self.tensors.insert(name.clone(), id);
                    }
                    RegionValue::Tuple(parts) => {
                        self.tuples.insert(name.clone(), parts);
                    }
                }
            }
            (pat, _) => return Err(LiftError::UnsupportedExpr {
                context: "tuple binding shape".into(),
                kind: format!("{pat:?}"),
            }),
        }
        Ok(())
    }

    fn lift_let_inner(
        &mut self,
        pat: &Pat,
        ty: Option<&TypeExpr>,
        value: &Expr,
        is_exact: bool,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        // An inferred tensor can select an existing view or a shaped
        // helper result at specialization time. Bind only the selected SSA
        // tensor, preserving its storage and element type. Never evaluate
        // the unselected helper or allocate a conversion for a plain view.
        if ty.is_none() {
            if let ExprKind::If { cond, then_branch, else_branch: Some(other) } = &value.kind {
                let tail = |block: &Block| block.stmts.is_empty() && block.tail.is_some();
                if tail(then_branch) && then_branch.tail.as_deref().and_then(|e| self.tensor_ident(e)).is_some() {
                    let alternative = match &other.kind {
                        ExprKind::Block(block) if tail(block) => block.tail.as_deref(),
                        ExprKind::If { .. } => Some(other.as_ref()),
                        _ => None,
                    };
                    if let Some(alternative) = alternative {
                        let (predicate, _) = self.lift_expr(cond, out)?;
                        let selected = match self.eval_static_bool(&predicate) {
                            Some(true) => then_branch.tail.as_deref().unwrap(),
                            Some(false) => alternative,
                            None => return Err(LiftError::UnsupportedExpr {
                                context: "tensor binding".into(),
                                kind: "a runtime condition cannot select a tensor alias".into(),
                            }),
                        };
                        return self.lift_let_inner(pat, ty, selected, is_exact, out);
                    }
                }
            }
        }
        let aggregate = if let Some(result) = self.aggregate_call(value, out)? {
            Some(result)
        } else if let Some(parts) = self.tuple_value(value, out)? {
            Some(RegionValue::Tuple(parts))
        } else {
            self.tensor_ident(value).map(RegionValue::Tensor)
        };
        if let Some(mut result) = aggregate {
            if let Some(ty) = ty { self.refine_value(ty, &mut result, out)?; }
            return self.bind_value(pat, result, out);
        }
        if let (Pat::Ident(dst, _), ExprKind::Ident(src)) = (pat, &value.kind) {
            if let Some(slice) = self.view_slices.get(src).cloned() {
                self.view_slices.insert(dst.clone(), slice);
                return Ok(());
            }
        }
        if let Some(parallel) = self.parallel_value(value) {
            let (extents, repr, dtype) = match ty {
                Some(TypeExpr::Shaped { shape, elem }) => {
                    let mut exts = Vec::with_capacity(shape.len());
                    for e in shape {
                        exts.push(self.eval_sym_expr(e)?);
                    }
                    let (r, dt) = self.resolve_type_repr_dtype(elem)?;
                    (exts, r, dt)
                }
                other => {
                    return Err(LiftError::UnsupportedExpr {
                        context: "parallel comprehension".into(),
                        kind: format!(
                            "requires explicit shaped type annotation, found {other:?}"
                        ),
                    });
                }
            };
            let tid = if let Some(proj) = registry::multi_plane_projection(repr) {
                let last_ext = extents.last().cloned().unwrap_or(SymExpr::Const(0));
                let mut codes_extents = extents.clone();
                if let Some(last) = codes_extents.last_mut() {
                    *last = SymExpr::FloorDiv(
                        Box::new(last_ext.clone()),
                        Box::new(SymExpr::Const(i64::from(proj.elems_per_word))),
                    )
                    .simplify();
                }
                let mut coeffs_extents = extents.clone();
                if let Some(last) = coeffs_extents.last_mut() {
                    *last = SymExpr::Mul(
                        Box::new(SymExpr::FloorDiv(
                            Box::new(last_ext),
                            Box::new(SymExpr::Const(i64::from(proj.group))),
                        )),
                        Box::new(SymExpr::Const(i64::from(proj.coeffs_per_group))),
                    )
                    .simplify();
                }
                let codes_tid = self.builder.add_physical_view_decl(
                    registry::dense(proj.word_dtype),
                    codes_extents,
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                let coeffs_tid = self.builder.add_physical_view_decl(
                    registry::dense(proj.coeff_dtype),
                    coeffs_extents,
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                out.local_scratches.push(codes_tid);
                out.local_scratches.push(coeffs_tid);
                self.tensor_kv_multi_plane.insert(
                    codes_tid,
                    KvMultiPlaneMeta {
                        coeffs_tid,
                        proj,
                    },
                );
                self.tensor_reprs.insert(codes_tid, repr);
                self.tensor_dtypes.insert(codes_tid, proj.decoded_dtype);
                self.tensor_extents.insert(codes_tid, extents);
                self.tensor_reprs
                    .insert(coeffs_tid, registry::dense(proj.coeff_dtype));
                self.tensor_dtypes.insert(coeffs_tid, proj.coeff_dtype);
                codes_tid
            } else {
                let tid = self.builder.add_physical_view_decl(
                    repr,
                    extents.clone(),
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                out.local_scratches.push(tid);
                self.tensor_reprs.insert(tid, repr);
                self.tensor_dtypes.insert(tid, dtype);
                self.tensor_extents.insert(tid, extents);
                tid
            };
            if let Some(TypeExpr::Shaped { elem, .. }) = ty {
                if let Some(r) = self.refinement(elem)? {
                    self.refinements.tensors.insert(tid, r);
                }
            }
            // The checker prebinds a named, typed parallel initializer.
            // Its body can write this tensor at explicitly chosen indices.
            let prebound = matches!(
                (pat, ty, &value.kind),
                (Pat::Ident(..), Some(TypeExpr::Shaped { .. }), ExprKind::ParFor { .. })
            );
            if prebound {
                self.bind_value(pat, RegionValue::Tensor(tid), out)?;
            }
            self.lift_par_for_into_tensor(tid, dtype, Vec::new(), parallel, out)?;
            if !prebound {
                self.bind_value(pat, RegionValue::Tensor(tid), out)?;
            }
            return Ok(());
        }
        match &value.kind {
            // 2. First-class `contract for k in 0..H { (lhs, rhs) }` -> `Statement::Contract`
            ExprKind::Contract {
                pat: k_pat,
                domain,
                lhs,
                rhs,
            } => {
                let (out_val, accum_dtype) =
                    self.lift_contract(k_pat, domain, lhs, rhs, ty, is_exact, out)?;
                self.bind_pat_scalar(pat, out_val, accum_dtype);
                Ok(())
            }

            // 3. First-class `reduce(Law [, prune_when(...)]) for pat in domain { ... }` -> `Statement::Reduce`
            ExprKind::Reduce {
                law,
                prune,
                pat: iter_pat,
                domain,
                body,
            } => {
                let _ = self.lift_reduce(
                    law,
                    prune.as_ref(),
                    iter_pat,
                    domain,
                    body,
                    pat,
                    ty,
                    is_exact,
                    out,
                )?;
                Ok(())
            }

            // 4. First-class `scan(Recurrence, init = ...) for pat in domain { ... }` -> `Statement::Scan`
            ExprKind::Scan {
                recurrence,
                init,
                pat: iter_pat,
                domain,
                body,
            } => self.lift_scan(recurrence, init, iter_pat, domain, body, pat, ty, is_exact, out),

            // 5. `ring.signal(slot, lane, epoch)` -> `Statement::RingSignal`
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if method == "signal" => {
                if let ExprKind::Ident(rname) = &receiver.kind {
                    if let Some(&ring) = self.rings.get(rname) {
                        let lease_out = self.emit_ring_signal(ring, args, out)?;
                        if let Pat::Ident(name, _) = pat {
                            self.leases.insert(name.clone(), (lease_out, ring));
                        }
                        return Ok(());
                    }
                }
                let (e, dt) = self.lift_expr(value, out)?;
                let v = self.emit_let(e, dt, out);
                self.bind_pat_scalar(pat, v, dt);
                Ok(())
            }

            // 6. `ring.peek(slot, lane, epoch)` -> `Statement::RingPeek`
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if method == "peek" => {
                if let ExprKind::Ident(rname) = &receiver.kind {
                    if let Some(&ring) = self.rings.get(rname) {
                        let status_out = self.emit_ring_peek(ring, args, out)?;
                        self.bind_pat_scalar(pat, status_out, DType::U64);
                        return Ok(());
                    }
                }
                let (e, dt) = self.lift_expr(value, out)?;
                let v = self.emit_let(e, dt, out);
                self.bind_pat_scalar(pat, v, dt);
                Ok(())
            }

            // 7. `let outcome = stream for item in ticket { ... };` -> defer until `match outcome`
            ExprKind::StreamFor {
                pat: item_pat,
                domain,
                body,
            } => {
                let ExprKind::Ident(tname) = &domain.kind else {
                    return Err(LiftError::InvalidRingOp {
                        reason: "stream for domain must be a lease identifier".into(),
                    });
                };
                let (lease_in, ring) = self.leases.remove(tname).ok_or_else(|| {
                    LiftError::InvalidRingOp {
                        reason: format!("stream for lease `{tname}` is not in scope"),
                    }
                })?;
                let Pat::Ident(oname, _) = pat else {
                    return Err(LiftError::InvalidRingOp {
                        reason: "stream for outcome must bind to an identifier".into(),
                    });
                };
                self.pending_streams.insert(
                    oname.clone(),
                    PendingStream {
                        ring,
                        lease_in,
                        item_pat: item_pat.clone(),
                        item_body: body.clone(),
                    },
                );
                Ok(())
            }

            // 7b. Sliced view binding `let qh = q[row, kv, g, ..];`
            ExprKind::Index { indices, .. }
                if indices
                    .iter()
                    .any(|ia| matches!(ia, IndexArg::FullSlice | IndexArg::RangeSlice(_, _))) =>
            {
                if let (Pat::Ident(name, _), Some(slice)) =
                    (pat, self.try_resolve_vec_slice(value, out)?)
                {
                    self.view_slices.insert(name.clone(), slice);
                    return Ok(());
                }
                Err(LiftError::InvalidSlice { reason: "expected a named view slice".into() })
            }

            // 7c. `let b = opt_tensor.unwrap();` -> bind real tensor/slice alias (fail closed if absent)
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if method == "unwrap" && args.is_empty() => {
                if let (Pat::Ident(name, _), ExprKind::Ident(rname)) = (pat, &receiver.kind) {
                    if self.optional_ports.get(rname) == Some(&false) {
                        return Err(LiftError::UnknownTensor(format!(
                            "cannot unwrap absent optional port `{rname}`"
                        )));
                    }
                    if let Some(&tid) = self.tensors.get(rname) {
                        self.tensors.insert(name.clone(), tid);
                        self.optional_ports.insert(name.clone(), true);
                        return Ok(());
                    }
                    if let Some(slice) = self.view_slices.get(rname).cloned() {
                        self.view_slices.insert(name.clone(), slice);
                        self.optional_ports.insert(name.clone(), true);
                        return Ok(());
                    }
                }
                let (e, dt) = self.lift_expr(value, out)?;
                let v = self.emit_let(e, dt, out);
                self.bind_pat_scalar(pat, v, dt);
                Ok(())
            }

            // 7e. `let (k_vec, v_vec) = match src { Chain::Left(t) => ..., Chain::Right(f) => ... };`
            ExprKind::Match { scrutinee, arms }
                if matches!(pat, Pat::Tuple(ps, _) if ps.len() == 2)
                    && matches!(&scrutinee.kind, ExprKind::Ident(s) if self.chain_source_tags.contains_key(s)) =>
            {
                let ExprKind::Ident(sname) = &scrutinee.kind else {
                    unreachable!();
                };
                let tag_val = self.chain_source_tags[sname];
                let elem_ax = self.axes[sname];
                let Pat::Tuple(ps, _) = pat else {
                    unreachable!();
                };
                let (Pat::Ident(n0, _), Pat::Ident(n1, _)) = (&ps[0], &ps[1]) else {
                    return Err(LiftError::UnsupportedExpr {
                        context: "chain match tuple pattern".into(),
                        kind: format!("{pat:?}"),
                    });
                };

                // Infer vector width W from `2 * P + S` or `W` in dims.
                let w_sym = if let (Some(p), Some(s)) = (self.dims.get("P"), self.dims.get("S")) {
                    SymExpr::Add(
                        Box::new(SymExpr::Mul(
                            Box::new(SymExpr::Const(2)),
                            Box::new(p.clone()),
                        )),
                        Box::new(s.clone()),
                    )
                    .simplify()
                } else if let Some(w) = self.dims.get("W") {
                    w.clone()
                } else {
                    SymExpr::Const(1)
                };
                let k_tid = self.alloc_local_scratch(vec![w_sym.clone()], DType::F32, out);
                let v_tid = self.alloc_local_scratch(vec![w_sym], DType::F32, out);

                let then_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::StraightLine, false);
                let else_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::StraightLine, false);
                let mut then_block = self.builder.new_block(then_wd);
                let mut else_block = self.builder.new_block(else_wd);
                let right_dead = arms.iter().any(|arm| {
                    let is_right = matches!(
                        &arm.pat,
                        Pat::Variant { path, .. }
                            if path.last().map(String::as_str) == Some("Right")
                    );
                    is_right
                        && expr_unwraps_absent_optional_port(&arm.body, &self.optional_ports)
                });

                let mut lift_chain_arm = |arm: &MatchArm,
                                          arm_block: &mut ComputationBlock|
                 -> Result<Option<[super::KvCacheSource; 2]>, LiftError> {
                    let mut sources = [None, None];
                    let prev_axes = self.axes.clone();
                    let prev_tensors = self.tensors.clone();
                    let prev_view_slices = self.view_slices.clone();
                    let prev_scalars = self.scalars.clone();
                    if let Pat::Variant {
                        fields: VariantPatFields::Tuple(ps),
                        ..
                    } = &arm.pat
                    {
                        if let Some(Pat::Ident(var_name, _)) = ps.first() {
                            self.axes.insert(var_name.clone(), elem_ax);
                        }
                    }
                    let tail_expr = match &arm.body.kind {
                        ExprKind::Block(b) => {
                            // Track the bound result names referenced by the `(k, v)` tuple tail
                            // so `target_vec_scratch` follows actual def-use rather than stmt index.
                            let (k_var_name, v_var_name) = match b.tail.as_deref().map(|e| &e.kind)
                            {
                                Some(ExprKind::Tuple(elems)) if elems.len() == 2 => {
                                    let k_n = match &elems[0].kind {
                                        ExprKind::Ident(n) => Some(n.as_str()),
                                        _ => None,
                                    };
                                    let v_n = match &elems[1].kind {
                                        ExprKind::Ident(n) => Some(n.as_str()),
                                        _ => None,
                                    };
                                    (k_n, v_n)
                                }
                                _ => (None, None),
                            };
                            for s in &b.stmts {
                                if let Stmt::Let {
                                    pat: Pat::Ident(lhs_name, _),
                                    ..
                                } = s
                                {
                                    if Some(lhs_name.as_str()) == k_var_name {
                                        self.target_vec_scratch = Some((k_tid, Vec::new()));
                                    } else if Some(lhs_name.as_str()) == v_var_name {
                                        self.target_vec_scratch = Some((v_tid, Vec::new()));
                                    }
                                }
                                let r = self.lift_stmt(s, arm_block);
                                self.target_vec_scratch = None;
                                r?;
                            }
                            b.tail.as_deref()
                        }
                        _ => Some(&arm.body),
                    };
                    if let Some(Expr {
                        kind: ExprKind::Tuple(elems),
                        ..
                    }) = tail_expr
                    {
                        if elems.len() == 2 {
                            for ((expr, dst), source) in elems.iter()
                                .zip([k_tid, v_tid])
                                .zip(&mut sources)
                            {
                                let Some(slice) = self.try_lift_vector_expr(expr, arm_block)? else {
                                    continue;
                                };
                                if !slice.prefix.is_empty() && slice.start_offset.is_none() {
                                    *source = Some(super::KvCacheSource {
                                        tensor: slice.tid,
                                        repr: self.tensor_reprs[&slice.tid],
                                    });
                                }
                                if slice.tid != dst || !slice.prefix.is_empty() || slice.start_offset.is_some() {
                                    self.emit_copy_vec_slice(&slice, dst, DType::F32, arm_block)?;
                                }
                            }
                        }
                    }
                    self.axes = prev_axes;
                    self.tensors = prev_tensors;
                    self.view_slices = prev_view_slices;
                    self.scalars = prev_scalars;
                    let [k, v] = sources;
                    Ok(k.zip(v).map(|(k, v)| [k, v]))
                };

                let history = if let Some(left_arm) = arms.first() {
                    lift_chain_arm(left_arm, &mut then_block)?
                } else {
                    None
                };
                if let Some(right_arm) = arms.get(1) {
                    // Only lift Chain::Right if `fresh_k` is not statically absent!
                    if !right_dead {
                        let _ = lift_chain_arm(right_arm, &mut else_block)?;
                    }
                }
                if let Some(history) = history {
                    self.history_by_value.insert(v_tid, history);
                }
                let cond = PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(PureExpr::Val(tag_val)),
                    rhs: Box::new(PureExpr::Const(IterationDomain::source_tag(0))),
                    dtype: DType::Bool,
                };
                self.builder.push_stmt(
                    out,
                    Statement::If {
                        cond,
                        then_block,
                        else_block,
                        joins: Vec::new(),
                    },
                );
                self.tensors.insert(n0.clone(), k_tid);
                self.tensors.insert(n1.clone(), v_tid);
                Ok(())
            }

            ExprKind::Match { scrutinee, arms } if matches!(pat, Pat::Tuple(..)) => {
                let input = self.pattern_input(scrutinee, out)?;
                let fields = self.lower_match_arms(&input, arms, 0, true, out)?;
                self.bind_value(pat, RegionValue::Tuple(fields), out)
            }

            // 8b. Stream item metadata destructuring `let (stg_opt, dst_slot) = item.meta();`
            // backed by the ring's `landing_meta: &[L, 2] i32` payload plane.
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if method == "meta" && args.is_empty() => {
                if let (Pat::Tuple(ps, _), ExprKind::Ident(rname)) = (pat, &receiver.kind) {
                    if ps.len() == 2 {
                        if let (Some(&meta_tid), Some(&item_ax)) =
                            (self.tensors.get("landing_meta"), self.axes.get(rname))
                        {
                            let v0 = self.builder.fresh_val();
                            self.builder.push_scoped(out, |scope| Statement::Load {
                                scope,
                                dst: v0,
                                tensor: meta_tid,
                                indices: vec![
                                    PureExpr::Axis(item_ax),
                                    PureExpr::Const(ReferenceScalar::I32(0)),
                                ],
                                dtype: DType::I32,
                                component: None,
                            });
                            let v1 = self.builder.fresh_val();
                            self.builder.push_scoped(out, |scope| Statement::Load {
                                scope,
                                dst: v1,
                                tensor: meta_tid,
                                indices: vec![
                                    PureExpr::Axis(item_ax),
                                    PureExpr::Const(ReferenceScalar::I32(1)),
                                ],
                                dtype: DType::I32,
                                component: None,
                            });
                            self.bind_pat_scalar(&ps[0], v0, DType::I32);
                            self.bind_pat_scalar(&ps[1], v1, DType::I32);
                            return Ok(());
                        }
                    }
                }
                let (e, dt) = self.lift_expr(value, out)?;
                let v = self.emit_let(e, dt, out);
                self.bind_pat_scalar(pat, v, dt);
                Ok(())
            }

            // 9. General scalar let (with real vector-producing calls & `Option<T>` presence tracking)
            _ => {
                if let Pat::Ident(name, _) = pat {
                    // Vector-producing calls/casts/ifs (e.g. `prepare_head`, `norm_head`, `rotate_head`,
                    // `layer_norm`, `l2_norm`, `l2_norm_scaled`, `A(mixed)`, `prepare_encode_key`,
                    // `if OUTPUT_ROTARY { rotate_head(...) } else { attended }`).
                    // Present optional views keep their pattern binding after
                    // specialization. A shaped result must preserve its full
                    // slice, including the caller's row and head coordinates.
                    let view_choice = matches!(&value.kind, ExprKind::IfLet { .. })
                        && matches!(ty, Some(TypeExpr::Shaped { shape, .. }) if shape.len() == 1);
                    if view_choice || matches!(
                        &value.kind,
                        ExprKind::Call { .. } | ExprKind::If { .. } | ExprKind::Block(_)
                    ) {
                        let is_opt_ctor = matches!(
                            &value.kind,
                            ExprKind::Call { callee, .. }
                                if matches!(&callee.kind, ExprKind::Ident(c) if c == "Some")
                        );
                        if !is_opt_ctor {
                            if let Some(vsl) = self.try_lift_vector_expr(value, out)? {
                                if vsl.prefix.is_empty() && vsl.start_offset.is_none() {
                                    self.tensors.insert(name.clone(), vsl.tid);
                                } else if vsl.start_offset.is_none() {
                                    self.view_slices.insert(name.clone(), vsl);
                                } else {
                                    let tmp = self.alloc_local_scratch(
                                        vec![vsl.extent.clone()],
                                        DType::F32,
                                        out,
                                    );
                                    self.emit_copy_vec_slice(&vsl, tmp, DType::F32, out)?;
                                    self.tensors.insert(name.clone(), tmp);
                                }
                                return Ok(());
                            }
                        }
                    }
                    match &value.kind {
                        ExprKind::Ident(id) if self.option_presence.contains_key(id)
                            && self.scalars.contains_key(id) =>
                        {
                            let presence = self.option_presence[id].clone();
                            self.scalars.insert(name.clone(), self.scalars[id]);
                            self.option_presence.insert(name.clone(), presence);
                            return Ok(());
                        }
                        ExprKind::Ident(id) if id == "None" => {
                            let v = self.emit_let(
                                PureExpr::Const(ReferenceScalar::I32(-1)),
                                DType::I32,
                                out,
                            );
                            self.scalars.insert(name.clone(), (v, DType::I32));
                            self.option_presence
                                .insert(name.clone(), PureExpr::Const(ReferenceScalar::Bool(false)));
                            return Ok(());
                        }
                        ExprKind::Call { callee, args, .. }
                            if matches!(&callee.kind, ExprKind::Ident(c) if c == "Some")
                                && args.len() == 1 =>
                        {
                            let (e, dt) = self.lift_expr(value, out)?;
                            let v = self.emit_let(e, dt, out);
                            self.scalars.insert(name.clone(), (v, dt));
                            self.option_presence
                                .insert(name.clone(), PureExpr::Const(ReferenceScalar::Bool(true)));
                            return Ok(());
                        }
                        ExprKind::If {
                            cond,
                            then_branch,
                            else_branch: Some(eb),
                        } => {
                            let then_is_some = then_branch.tail.as_ref().is_some_and(|t| {
                                matches!(&t.kind, ExprKind::Call { callee, .. } if matches!(&callee.kind, ExprKind::Ident(c) if c == "Some"))
                            });
                            let then_is_none = then_branch
                                .tail
                                .as_ref()
                                .is_some_and(|t| matches!(&t.kind, ExprKind::Ident(c) if c == "None"));
                            let else_is_some = matches!(&eb.kind, ExprKind::Block(b) if b.tail.as_ref().is_some_and(|t| {
                                matches!(&t.kind, ExprKind::Call { callee, .. } if matches!(&callee.kind, ExprKind::Ident(c) if c == "Some"))
                            }));
                            let else_is_none = matches!(&eb.kind, ExprKind::Block(b) if b.tail.as_ref().is_some_and(|t| {
                                matches!(&t.kind, ExprKind::Ident(c) if c == "None")
                            }));
                            if (then_is_some && else_is_none) || (then_is_none && else_is_some) {
                                let (c_expr, _) = self.lift_expr(cond, out)?;
                                let c_val = self.emit_let(c_expr, DType::Bool, out);
                                let pres = if then_is_some {
                                    PureExpr::Val(c_val)
                                } else {
                                    PureExpr::Unary {
                                        op: LangUnaryOp::Not,
                                        arg: Box::new(PureExpr::Val(c_val)),
                                        dtype: DType::Bool,
                                    }
                                };
                                // Preserve 2-tuple payloads inside `if cond { Some((val, idx)) } else { None }`
                                // (e.g. `sample_rows` / `shape_rows` ArgMax candidates) as two joined SSA values
                                // so both score and index reach the reduction law losslessly.
                                if then_is_some && else_is_none {
                                    if let Some(Expr {
                                        kind: ExprKind::Call { args: some_args, .. },
                                        ..
                                    }) = then_branch.tail.as_deref()
                                    {
                                        if let Some(Expr {
                                            kind: ExprKind::Tuple(tuple_elems),
                                            ..
                                        }) = some_args.first()
                                        {
                                            if tuple_elems.len() == 2 {
                                                let then_wd = self
                                                    .builder
                                                    .add_work_domain(WorkDomainKind::StraightLine, false);
                                                let else_wd = self
                                                    .builder
                                                    .add_work_domain(WorkDomainKind::StraightLine, false);
                                                let prev_scalars = self.scalars.clone();
                                                let mut tb = self.builder.new_block(then_wd);
                                                for s in &then_branch.stmts {
                                                    self.lift_stmt(s, &mut tb)?;
                                                }
                                                let (e0, dt0) = self.lift_expr(&tuple_elems[0], &mut tb)?;
                                                let (e1, dt1) = self.lift_expr(&tuple_elems[1], &mut tb)?;
                                                self.scalars = prev_scalars;
                                                let eb = self.builder.new_block(else_wd);
                                                let v0 = self.builder.fresh_val();
                                                let v1 = self.builder.fresh_val();
                                                let absent_val = match dt0 {
                                                    DType::F32 | DType::F16 | DType::BF16 => {
                                                        ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())
                                                    }
                                                    DType::I32 => ReferenceScalar::I32(i32::MIN),
                                                    DType::U32 => ReferenceScalar::U32(0),
                                                    DType::U64 => ReferenceScalar::U64(0),
                                                    DType::Bool => ReferenceScalar::Bool(false),
                                                };
                                                let absent_idx = option_word_sentinel(dt1)?;
                                                if let Some(end) = self.refinements.index_bound(&e1) {
                                                    self.refinements.scalars.insert(v1, Refinement::Optional(end));
                                                }
                                                self.builder.push_stmt(
                                                    out,
                                                    Statement::If {
                                                        cond: PureExpr::Val(c_val),
                                                        then_block: tb,
                                                        else_block: eb,
                                                        joins: vec![
                                                            (
                                                                RegionParam::Scalar(v0, dt0),
                                                                RegionValue::Scalar(e0, dt0),
                                                                RegionValue::Scalar(PureExpr::Const(absent_val), dt0),
                                                            ),
                                                            (
                                                                RegionParam::Scalar(v1, dt1),
                                                                RegionValue::Scalar(e1, dt1),
                                                                RegionValue::Scalar(PureExpr::Const(absent_idx), dt1),
                                                            ),
                                                        ],
                                                    },
                                                );
                                                self.scalars.insert(name.clone(), (v0, dt0));
                                                self.tuples.insert(
                                                    name.clone(),
                                                    vec![
                                                        RegionValue::Scalar(PureExpr::Val(v0), dt0),
                                                        RegionValue::Scalar(PureExpr::Val(v1), dt1),
                                                    ],
                                                );
                                                self.option_presence.insert(name.clone(), pres);
                                                return Ok(());
                                            }
                                        }
                                    }
                                }
                                let (e, dt) = self.lift_expr(value, out)?;
                                let v = self.emit_let(e, dt, out);
                                self.scalars.insert(name.clone(), (v, dt));
                                self.option_presence.insert(name.clone(), pres);
                                return Ok(());
                            }
                        }
                        _ => {}
                    }
                }
                let (e, dt) = self.lift_expr(value, out)?;
                let v = self.emit_let(e, dt, out);
                // Resolve the RHS before binding the new name (let w = w + 1).
                // Preserve shape identities such as 2 * P + S without substituting
                // arithmetic on ordinary runtime scalars for its typed SSA result.
                if matches!(pat, Pat::Ident(..)) && matches!(dt, DType::I32 | DType::U32) {
                    if let Ok(sym) = self.symbolic_expr(value, false) {
                        self.symbolic_locals.insert(v, sym);
                    }
                }
                self.bind_pat_scalar(pat, v, dt);
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lift_contract(
        &mut self,
        k_pat: &Pat,
        domain: &Expr,
        lhs: &Expr,
        rhs: &Expr,
        ty: Option<&TypeExpr>,
        is_exact: bool,
        out: &mut ComputationBlock,
    ) -> Result<(ValId, DType), LiftError> {
        let exact = self.effective_exact(is_exact);
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::Contraction, false);
        let prev_axes = self.axes.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let k_domains = self.lower_loop_axes(k_pat, domain, out)?;
        let mut k_axes = Vec::with_capacity(k_domains.len());
        let mut k_axis_set = BTreeSet::new();
        for d in &k_domains {
            match d {
                IterationDomain::Range { axis, start, end, step }
                    if step.simplify() == SymExpr::Const(1) =>
                {
                    // ContractAxis counts trips starting at zero. Shift every
                    // use of the source counter, including compound indices,
                    // and keep an empty interval empty when start exceeds end.
                    let extent = if start.simplify() == SymExpr::Const(0) {
                        end.clone()
                    } else {
                        let offset = self.emit_sym_as_pure(start, out)?;
                        self.contract_offsets.insert(*axis, offset);
                        SymExpr::Sub(
                            Box::new(SymExpr::Max(end.clone().into(), start.clone().into())),
                            start.clone().into(),
                        ).simplify()
                    };
                    k_axis_set.insert(*axis);
                    k_axes.push(ContractAxis { axis: *axis, extent });
                }
                _ => {
                    return Err(LiftError::UnsupportedExpr {
                        context: "contract k-axis".into(),
                        kind: format!("{d:?}"),
                    });
                }
            }
        }

        // Leave `input_transform: None` (scheduling decides legal hoisting, NEVER the AST lifter).
        let lhs_op = self.lower_contract_operand(lhs, exact, out)?;
        let rhs_op = self.lower_contract_operand(rhs, exact, out)?;
        for axis in &k_axis_set {
            self.contract_offsets.remove(axis);
        }

        // Restore axes/enclosing_par_axes AFTER lowering operands, and classify enclosing par axes
        // into batch / m / n axes based on which operands reference them.
        self.axes = prev_axes;
        self.enclosing_par_axes = prev_par;

        let lhs_axes = self.builder.access_axes(&lhs_op.access_map);
        let rhs_axes = self.builder.access_axes(&rhs_op.access_map);

        let mut batch_axes = Vec::new();
        let mut m_axes = Vec::new();
        let mut n_axes = Vec::new();
        for (ax, ext) in &self.enclosing_par_axes {
            if k_axis_set.contains(ax) {
                continue;
            }
            let in_l = lhs_axes.contains(ax);
            let in_r = rhs_axes.contains(ax);
            match (in_l, in_r) {
                (true, true) => batch_axes.push(ContractAxis {
                    axis: *ax,
                    extent: ext.clone(),
                }),
                (true, false) => m_axes.push(ContractAxis {
                    axis: *ax,
                    extent: ext.clone(),
                }),
                (false, true) => n_axes.push(ContractAxis {
                    axis: *ax,
                    extent: ext.clone(),
                }),
                (false, false) => {}
            }
        }

        let accum_dtype = match ty {
            Some(TypeExpr::Scalar(dt)) => *dt,
            _ => DType::F32,
        };
        let out_val = self.builder.fresh_val();

        let spec = ContractSpec {
            domain: wd,
            batch_axes,
            m_axes,
            n_axes,
            k_axes,
            lhs: lhs_op,
            rhs: rhs_op,
            accum_dtype,
            outputs: vec![(out_val, accum_dtype)],
            epilogue: None,
            exact_floor: exact,
            precision_target: None,
        };
        self.builder.push_stmt(out, Statement::Contract(spec));
        Ok((out_val, accum_dtype))
    }

    #[allow(clippy::too_many_arguments)]
    fn lift_reduce(
        &mut self,
        law_ast: &LawExpr,
        prune_ast: Option<&PruneClause>,
        iter_pat: &Pat,
        domain: &Expr,
        body: &Block,
        bind_pat: &Pat,
        bind_ty: Option<&TypeExpr>,
        is_exact: bool,
        out: &mut ComputationBlock,
    ) -> Result<(ValId, DType), LiftError> {
        let exact = self.effective_exact(is_exact);
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::AssociativeReduce, false);
        let prev_axes = self.axes.clone();
        let prev_scalars = self.scalars.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let (iter_domain, pre_prune_body, prune_cert, element_body, certified_law) =
            if let Some(pclause) = prune_ast {
                let max_noise_bits = seismic_lang::program::contract::GumbelNoiseBits::for_clause(
                    law_ast, pclause, &self.consts,
                ).map_err(|reason| LiftError::InvalidPrune { reason: reason.into() })?;

                let pre_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::StraightLine, false);
                let mut pre_block = self.builder.new_block(pre_wd);
                let iter_domain = self.lower_reduce_domain(iter_pat, domain, &mut pre_block, out)?;

                // Split `body.stmts` into pre-prune statements (everything before the first statement
                // that invokes a prune-guarded RNG / candidate step) and post-prune statements.
                let split_idx = body
                    .stmts
                    .iter()
                    .position(stmt_uses_prunable_rng)
                    .unwrap_or(body.stmts.len());

                let scalars_before_pre = self.scalars.clone();
                for stmt in &body.stmts[..split_idx] {
                    self.lift_stmt(stmt, &mut pre_block)?;
                }
                let available: BTreeSet<_> = self.scalars.values()
                    .filter_map(|&(id, dtype)| (dtype == DType::F32).then_some(id))
                    .collect();

                // Plumb every value defined in `pre_block` (including unpacked tuple coordinates)
                // explicitly via `element_body.params` so SSA dominance holds strictly.
                let mut elem_block = self.builder.new_block(wd);
                for (name, &(vid, dt)) in &self.scalars {
                    let is_new = scalars_before_pre
                        .get(name)
                        .is_none_or(|&(old_vid, _)| old_vid != vid);
                    if is_new {
                        elem_block.params.push(RegionParam::Scalar(vid, dt));
                    }
                }

                let Some(Expr { kind: ExprKind::Tuple(parts), .. }) = body.tail.as_deref() else {
                    return Err(LiftError::InvalidPrune { reason: "expected (bad, best)".into() });
                };
                let [bad, best] = parts.as_slice() else {
                    return Err(LiftError::InvalidPrune { reason: "expected two components".into() });
                };
                let (bad_expr, bad_ty) = self.lift_expr(bad, &mut pre_block)?;
                pre_block.yields.push(RegionValue::Scalar(bad_expr, bad_ty));
                for stmt in &body.stmts[split_idx..] {
                    self.lift_stmt(stmt, &mut elem_block)?;
                }
                let pair = self.tuple_value(best, &mut elem_block)?.ok_or_else(|| {
                    LiftError::InvalidPrune { reason: "expected (score, index) candidate".into() }
                })?;
                let [RegionValue::Scalar(score, DType::F32), RegionValue::Scalar(index, ty)] =
                    pair.as_slice()
                else {
                    return Err(LiftError::InvalidPrune { reason: "expected f32 score and index".into() });
                };
                let bounded_score = self.emit_let(score.clone(), DType::F32, &mut elem_block);
                let index = self.emit_let(index.clone(), *ty, &mut elem_block);
                elem_block.yields.push(RegionValue::Scalar(PureExpr::Val(bounded_score), DType::F32));
                elem_block.yields.push(RegionValue::Scalar(PureExpr::Val(index), *ty));
                let base_val = super::prune::base_of(&elem_block, |v| available.contains(&v))
                    .map_err(|reason| LiftError::InvalidPrune { reason: reason.into() })?;

                let cert = PruneCert {
                    rule: PruneRule::GumbelPhiloxUpperBound {
                        max_noise_bits,
                        incumbent_component: 1,
                        base_value: base_val,
                        bounded_score,
                    },
                    profile: PrunePrecisionProfile::Ieee754Binary32WithFtz,
                    pre_prune_components: vec![0],
                    identity_pruned_components: vec![1],
                };
                let law = self.lower_certified_law(law_ast, bind_ty, Some(body), &pre_block.yields)?;
                (iter_domain, Some(pre_block), Some(cert), elem_block, law)
            } else {
                let prev_os_v = self.online_softmax_v_tid.take();
                let prev_identity = std::mem::take(&mut self.has_softmax_identity);
                let prev_chain_tags = self.chain_source_tags.clone();
                let mut elem_block = self.builder.new_block(wd);
                let iter_domain = self.lower_reduce_domain(iter_pat, domain, &mut elem_block, out)?;
                for stmt in &body.stmts {
                    self.lift_stmt(stmt, &mut elem_block)?;
                }
                if let Some(tail) = &body.tail {
                    if let Some(parts) = self.tuple_value(tail, &mut elem_block)? {
                        elem_block.yields.extend(parts);
                    } else {
                        let (expr, dtype) = self.lift_expr(tail, &mut elem_block)?;
                        elem_block.yields.push(RegionValue::Scalar(expr, dtype));
                    }
                }
                let mut certified_law =
                    self.lower_certified_law(law_ast, bind_ty, Some(body), &elem_block.yields)?;
                if let Some(v_tid) = self.online_softmax_v_tid.take() {
                    if let CertifiedLaw::OnlineSoftmaxMerge {
                        ref mut pv_value_map,
                        ref value_extents,
                        ..
                    } = certified_law
                    {
                        let head_dim = value_extents
                            .last()
                            .cloned()
                            .unwrap_or(SymExpr::Const(1));
                        *pv_value_map = Some(PvContractDesc {
                            history_kv: self.history_by_value.remove(&v_tid),
                            value_tensor: v_tid,
                            aux_planes: self
                                .tensor_aux_planes
                                .get(&v_tid)
                                .cloned()
                                .unwrap_or_default(),
                            value_access_map: Vec::new(),
                            head_dim,
                        });
                    }
                }
                if self.has_softmax_identity {
                    // The conditional score is already joined. Export its activity so every
                    // consumer can guard the value, including staging before a shared loop.
                    let CertifiedLaw::OnlineSoftmaxMerge { nan, .. } = &certified_law else {
                        return Err(LiftError::UnsupportedExpr {
                            context: "online_softmax_identity".into(),
                            kind: "identity outside an OnlineSoftmax reduction".into(),
                        });
                    };
                    let [RegionValue::Scalar(score, DType::F32)] = elem_block.yields.as_slice() else {
                        return Err(LiftError::UnsupportedExpr {
                            context: "OnlineSoftmax".into(),
                            kind: "expected one floating point score".into(),
                        });
                    };
                    let active = super::softmax_score_active(score.clone(), *nan);
                    elem_block.yields.push(RegionValue::Scalar(active, DType::Bool));
                }
                self.has_softmax_identity = prev_identity;
                self.online_softmax_v_tid = prev_os_v;
                self.chain_source_tags = prev_chain_tags;
                (iter_domain, None, None, elem_block, certified_law)
            };

        self.axes = prev_axes;
        self.scalars = prev_scalars;
        self.enclosing_par_axes = prev_par;

        let primary_val = self.builder.fresh_val();
        let outputs = match &certified_law {
            CertifiedLaw::OnlineSoftmaxMerge { value_extents, .. } => {
                let l_val = self.builder.fresh_val();
                let ok_val = self.builder.fresh_val();
                let acc_extents = if value_extents.is_empty() {
                    vec![SymExpr::Const(1)]
                } else {
                    value_extents.clone()
                };
                let acc_tid = self.builder.add_physical_view_decl(
                    registry::dense(DType::F32),
                    acc_extents.clone(),
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                out.local_scratches.push(acc_tid);
                self.tensor_reprs.insert(acc_tid, registry::dense(DType::F32));
                self.tensor_dtypes.insert(acc_tid, DType::F32);
                self.tensor_extents.insert(acc_tid, acc_extents);
                if let Pat::Tuple(pats, _) = bind_pat {
                    if let Some(p) = pats.first() {
                        self.bind_pat_scalar(p, primary_val, DType::F32);
                    }
                    if let Some(p) = pats.get(1) {
                        self.bind_pat_scalar(p, l_val, DType::F32);
                    }
                    if let Some(Pat::Ident(acc_name, _)) = pats.get(2) {
                        self.tensors.insert(acc_name.clone(), acc_tid);
                    }
                    if let Some(p) = pats.get(3) {
                        self.bind_pat_scalar(p, ok_val, DType::Bool);
                    }
                }
                vec![
                    ReduceOutput::Scalar {
                        dst: primary_val,
                        dtype: DType::F32,
                    },
                    ReduceOutput::Scalar {
                        dst: l_val,
                        dtype: DType::F32,
                    },
                    ReduceOutput::Tensor {
                        dst: acc_tid,
                        view: ViewType {
                            domain: ViewDomain::Rectangular(Vec::new()),
                            layout: Some(TractableLayout {
                                modes: Vec::new(),
                                is_canonical_contiguous: true,
                                min_origin_align_bytes: 4,
                            }),
                            elem: ViewElem::Scalar(DType::F32),
                            granularity: WriteGranularity {
                                data_word_elems: 1,
                                data_word_bytes: 4,
                                scale_block_elems: None,
                                scale_block_bytes: None,
                                packed_axis: None,
                            },
                            backing: ViewBacking::Storage(seismic_lang::program::StorageBacking {
                                access: seismic_lang::entry::TensorAccess::Mutable,
                                slab: None,
                                record_addressed: false,
                                aux_plane_params: Vec::new(),
                            }),
                        },
                    },
                    ReduceOutput::Scalar {
                        dst: ok_val,
                        dtype: DType::Bool,
                    },
                ]
            }
            CertifiedLaw::ProductMonoid { .. }
            | CertifiedLaw::ArgMax { .. }
            | CertifiedLaw::ArgMin { .. } => {
                // A standalone extremum carries the same (value, index) as
                // one component of a product reduction.
                let components = match &certified_law {
                    CertifiedLaw::ProductMonoid { components } => components.as_slice(),
                    law => std::slice::from_ref(law),
                };
                let mut outs = Vec::with_capacity(components.len() + 1);
                let pats_slice: Vec<&Pat> = match bind_pat {
                    Pat::Tuple(ps, _) => ps.iter().collect(),
                    other => vec![other],
                };
                for (ci, comp) in components.iter().enumerate() {
                    match comp {
                        CertifiedLaw::ArgMax {
                            val_dtype,
                            idx_dtype,
                            ..
                        }
                        | CertifiedLaw::ArgMin {
                            val_dtype,
                            idx_dtype,
                            ..
                        } => {
                            let val_v = if ci == 0 {
                                primary_val
                            } else {
                                self.builder.fresh_val()
                            };
                            let idx_v = self.builder.fresh_val();
                            let candidate = pre_prune_body.iter().flat_map(|b| &b.yields)
                                .chain(&element_body.yields).nth(outs.len() + 1);
                            if matches!(comp, CertifiedLaw::ArgMax { tie: TieBreakLaw::LowestIndex, .. }
                                | CertifiedLaw::ArgMin { tie: TieBreakLaw::LowestIndex, .. })
                                && *idx_dtype == DType::U32
                            {
                                if let Some(fact) = candidate.and_then(|value| self.refinements.candidate(value)) {
                                    self.refinements.scalars.insert(idx_v, fact);
                                }
                            }
                            if let Some(p) = pats_slice.get(ci) {
                                self.bind_pat_scalar(p, idx_v, *idx_dtype);
                                if let Pat::Ident(pname, _) = p {
                                    self.tuples.insert(
                                        pname.clone(),
                                        vec![
                                            RegionValue::Scalar(PureExpr::Val(val_v), *val_dtype),
                                            RegionValue::Scalar(PureExpr::Val(idx_v), *idx_dtype),
                                        ],
                                    );
                                }
                            }
                            outs.push(ReduceOutput::Scalar {
                                dst: val_v,
                                dtype: *val_dtype,
                            });
                            outs.push(ReduceOutput::Scalar {
                                dst: idx_v,
                                dtype: *idx_dtype,
                            });
                        }
                        _ => {
                            let v = if ci == 0 {
                                primary_val
                            } else {
                                self.builder.fresh_val()
                            };
                            let dt = match comp {
                                CertifiedLaw::BitOr { dtype }
                                | CertifiedLaw::BitAnd { dtype }
                                | CertifiedLaw::BitXor { dtype }
                                | CertifiedLaw::Sum { dtype }
                                | CertifiedLaw::Prod { dtype }
                                | CertifiedLaw::Max { dtype, .. }
                                | CertifiedLaw::Min { dtype, .. } => *dtype,
                                CertifiedLaw::FirstMatch { idx_dtype } => *idx_dtype,
                                _ => DType::F32,
                            };
                            if let Some(p) = pats_slice.get(ci) {
                                self.bind_pat_scalar(p, v, dt);
                            }
                            outs.push(ReduceOutput::Scalar { dst: v, dtype: dt });
                        }
                    }
                }
                outs
            }
            CertifiedLaw::TopK {
                k,
                val_dtype,
                idx_dtype,
                ..
            } => {
                let make_scratch_view = |dt: DType| ViewType {
                    domain: ViewDomain::Rectangular(Vec::new()),
                    layout: Some(TractableLayout {
                        modes: Vec::new(),
                        is_canonical_contiguous: true,
                        min_origin_align_bytes: 4,
                    }),
                    elem: ViewElem::Scalar(dt),
                    granularity: WriteGranularity {
                        data_word_elems: 1,
                        data_word_bytes: 4,
                        scale_block_elems: None,
                        scale_block_bytes: None,
                        packed_axis: None,
                    },
                    backing: ViewBacking::Storage(seismic_lang::program::StorageBacking {
                        access: seismic_lang::entry::TensorAccess::Mutable,
                        slab: None,
                        record_addressed: false,
                        aux_plane_params: Vec::new(),
                    }),
                };
                let extents = vec![SymExpr::Const(i64::from(*k))];
                let val_tid = self.builder.add_physical_view_decl(
                    registry::dense(*val_dtype),
                    extents.clone(),
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                let idx_tid = self.builder.add_physical_view_decl(
                    registry::dense(*idx_dtype),
                    extents.clone(),
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                self.tensor_reprs.insert(val_tid, registry::dense(*val_dtype));
                self.tensor_dtypes.insert(val_tid, *val_dtype);
                self.tensor_extents.insert(val_tid, extents.clone());
                self.tensor_reprs.insert(idx_tid, registry::dense(*idx_dtype));
                self.tensor_dtypes.insert(idx_tid, *idx_dtype);
                if let Some(fact) = self.full_topk_bound(&iter_domain, &element_body.yields, *k)
                    .filter(|_| prune_cert.is_none())
                    .map(Refinement::Index)
                    .or_else(|| element_body.yields.get(1).and_then(|value| self.refinements.candidate(value)))
                {
                    self.refinements.tensors.insert(idx_tid, fact);
                }
                self.tensor_extents.insert(idx_tid, extents);
                out.local_scratches.push(val_tid);
                out.local_scratches.push(idx_tid);
                if let Pat::Ident(name, _) = bind_pat {
                    self.tensors.insert(name.clone(), val_tid);
                    self.topk_tensors.insert(name.clone(), (val_tid, idx_tid));
                }
                vec![
                    ReduceOutput::Tensor {
                        dst: val_tid,
                        view: make_scratch_view(*val_dtype),
                    },
                    ReduceOutput::Tensor {
                        dst: idx_tid,
                        view: make_scratch_view(*idx_dtype),
                    },
                ]
            }
            CertifiedLaw::Sum { dtype }
            | CertifiedLaw::Prod { dtype }
            | CertifiedLaw::Max { dtype, .. }
            | CertifiedLaw::Min { dtype, .. }
            | CertifiedLaw::BitAnd { dtype }
            | CertifiedLaw::BitOr { dtype }
            | CertifiedLaw::BitXor { dtype }
            | CertifiedLaw::ScatterReduce { dtype, .. }
            | CertifiedLaw::FirstMatch { idx_dtype: dtype } => {
                let dt = *dtype;
                self.bind_pat_scalar(bind_pat, primary_val, dt);
                vec![ReduceOutput::Scalar {
                    dst: primary_val,
                    dtype: dt,
                }]
            }
        };

        let primary_dt = outputs
            .first()
            .and_then(|o| match o {
                ReduceOutput::Scalar { dtype, .. } => Some(*dtype),
                _ => None,
            })
            .unwrap_or(DType::F32);
        self.builder.push_stmt(
            out,
            Statement::Reduce {
                domain: wd,
                iter_domain,
                law: certified_law,
                pre_prune_body,
                prune: prune_cert,
                element_body,
                outputs,
                exact_floor: exact,
                precision_target: None,
            },
        );
        Ok((primary_val, primary_dt))
    }

    #[allow(clippy::too_many_arguments)]
    fn lift_scan(
        &mut self,
        recurrence: &str,
        init: &Expr,
        iter_pat: &Pat,
        domain: &Expr,
        body: &Block,
        bind_pat: &Pat,
        bind_ty: Option<&TypeExpr>,
        is_exact: bool,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let exact = self.effective_exact(is_exact);
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::SequentialCarry, false);
        let state_in_val = if let Some(init_tid) = self.resolve_expr_tensor(init, &self.tensors) {
            RegionValue::Tensor(init_tid)
        } else {
            let (init_expr, init_dt) = self.lift_expr(init, out)?;
            RegionValue::Scalar(init_expr, init_dt)
        };

        let prev_axes = self.axes.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let iter_axes = self.lower_loop_axes(iter_pat, domain, out)?;
        let iter_domain = iter_axes.into_iter().next().ok_or_else(|| {
            LiftError::UnsupportedScan {
                recurrence: recurrence.to_string(),
                reason: "scan domain has no iteration axes".into(),
            }
        })?;

        let state_extents = self.extract_scan_state_extents(bind_ty, init)?;
        let dim0 = state_extents
            .first()
            .cloned()
            .unwrap_or(SymExpr::Const(1));
        let dim1 = state_extents
            .get(1)
            .cloned()
            .unwrap_or_else(|| dim0.clone());

        if matches!(
            recurrence,
            "HouseholderDelta" | "Rank1Affine" | "KimiDelta" | "PerChannelRank1Affine"
        ) && state_extents.len() == 2
        {
            self.axes = prev_axes;
            self.enclosing_par_axes = prev_par;
            return self.lift_rank1_affine_scan(
                recurrence,
                init,
                iter_pat,
                domain,
                body,
                bind_pat,
                &state_extents,
                exact,
                out,
            );
        }

        if matches!(recurrence, "DiagonalSsm" | "DiagonalAffine") && state_extents.len() == 2 {
            self.axes = prev_axes;
            self.enclosing_par_axes = prev_par;
            return self.lift_diagonal_ssm_scan(
                recurrence,
                init,
                iter_pat,
                domain,
                body,
                bind_pat,
                &state_extents,
                exact,
                out,
            );
        }

        let mut local_views = self.tensors.clone();
        self.collect_block_view_aliases(body, &mut local_views);
        let step_args = self.extract_step_call_tensors(body, &local_views);
        let body_tensors = self.collect_block_referenced_tensors(body, &local_views);

        // Extract operand tensors strictly from the scan body (never fall back to an arbitrary
        // unrelated tensor from outer scope, and never string-match function names).
        let resolve_operand = |arg_idx: usize, body_idx: usize, label: &str| -> Result<TensorId, LiftError> {
            step_args
                .get(arg_idx)
                .and_then(|o| *o)
                .or_else(|| body_tensors.get(body_idx).copied())
                .ok_or_else(|| LiftError::UnsupportedScan {
                    recurrence: recurrence.to_string(),
                    reason: format!("missing required `{label}` operand tensor in scan body"),
                })
        };

        let law = match recurrence {
            "HouseholderDelta" | "Rank1Affine" => {
                // Standard 5-arg `(decay, beta, q, k, v)` or 3-arg replay `(decay, v, k)`.
                let (decay, beta, q, k, v) = if step_args.len() == 3 {
                    (
                        resolve_operand(0, 0, "decay")?,
                        resolve_operand(0, 0, "beta")?,
                        resolve_operand(2, 2, "q")?,
                        resolve_operand(2, 2, "k")?,
                        resolve_operand(1, 1, "v")?,
                    )
                } else {
                    (
                        resolve_operand(0, 0, "decay")?,
                        resolve_operand(1, 1, "beta")?,
                        resolve_operand(2, 2, "q")?,
                        resolve_operand(3, 3, "k")?,
                        resolve_operand(4, 4, "v")?,
                    )
                };
                RecurrenceLaw::Rank1Affine {
                    key_dim: dim0,
                    value_dim: dim1,
                    state_dtype: DType::F32,
                    per_channel_decay: false,
                    q,
                    k,
                    v,
                    decay,
                    beta,
                }
            }
            "KimiDelta" | "PerChannelRank1Affine" => {
                let (decay, beta, q, k, v) = if step_args.len() == 3 {
                    (
                        resolve_operand(0, 0, "decay")?,
                        resolve_operand(0, 0, "beta")?,
                        resolve_operand(2, 2, "q")?,
                        resolve_operand(2, 2, "k")?,
                        resolve_operand(1, 1, "v")?,
                    )
                } else {
                    (
                        resolve_operand(0, 0, "decay")?,
                        resolve_operand(1, 1, "beta")?,
                        resolve_operand(2, 2, "q")?,
                        resolve_operand(3, 3, "k")?,
                        resolve_operand(4, 4, "v")?,
                    )
                };
                RecurrenceLaw::Rank1Affine {
                    key_dim: dim0,
                    value_dim: dim1,
                    state_dtype: DType::F32,
                    per_channel_decay: true,
                    q,
                    k,
                    v,
                    decay,
                    beta,
                }
            }
            "DiagonalSsm" | "DiagonalAffine" => {
                let (decay, input, input_proj, output_proj) = if step_args.len() == 3 {
                    (
                        resolve_operand(0, 0, "decay")?,
                        resolve_operand(1, 1, "input")?,
                        resolve_operand(2, 2, "input_proj")?,
                        resolve_operand(2, 2, "output_proj")?,
                    )
                } else {
                    (
                        resolve_operand(0, 0, "decay")?,
                        resolve_operand(2, 1, "input")?,
                        resolve_operand(3, 2, "input_proj")?,
                        resolve_operand(4, 3, "output_proj")?,
                    )
                };
                RecurrenceLaw::DiagonalAffine {
                    state_dim: dim1,
                    channel_dim: dim0,
                    state_dtype: DType::F32,
                    decay,
                    input_proj,
                    output_proj,
                    input,
                }
            }
            _ => {
                let mut step_block = self.builder.new_block(wd);
                if let Some((tail_e, tail_dt)) = self.lift_block_into(body, &mut step_block)? {
                    step_block
                        .yields
                        .push(RegionValue::Scalar(tail_e, tail_dt));
                }
                RecurrenceLaw::OrderedStep {
                    state_dtypes: vec![DType::F32],
                    step_body: step_block,
                }
            }
        };

        // Preserve tape outputs & checkpoints if the scan body writes to a step-indexed tensor.
        let mut tape_outputs: Vec<TapeOutputDesc> = Vec::new();
        let checkpoints: Vec<CheckpointDesc> = Vec::new();
        for stmt in &body.stmts {
            if let Stmt::Assign { target, .. } = stmt {
                if let ExprKind::Index { receiver, indices } = &target.kind {
                    if let Some(tname) = root_ident_of(receiver) {
                        if let Some(&tid) = self.tensors.get(&tname) {
                            let mut idx_exprs = Vec::new();
                            // Tape descriptors contain expressions, with no place to
                            // execute extra statements. Use the normal expression
                            // lowering, including its scalar types and dimension ABI.
                            let mut index_body = self.builder.new_block(wd);
                            for ia in indices {
                                if let IndexArg::Expr(e) = ia {
                                    idx_exprs.push(self.lift_expr(e, &mut index_body)?.0);
                                }
                            }
                            if !index_body.stmts.is_empty() {
                                return Err(LiftError::UnsupportedScan {
                                    recurrence: recurrence.to_string(),
                                    reason: format!("tape index for `{tname}` requires statements"),
                                });
                            }
                            if !idx_exprs.is_empty() {
                                let dt = self
                                    .tensor_dtypes
                                    .get(&tid)
                                    .copied()
                                    .unwrap_or(DType::F32);
                                tape_outputs.push(TapeOutputDesc {
                                    tensor: tid,
                                    indices: idx_exprs,
                                    dtype: dt,
                                    precision_target: None,
                                });
                            }
                        }
                    }
                }
            }
        }

        self.axes = prev_axes;
        self.enclosing_par_axes = prev_par;

        let state_out_val = self.builder.fresh_val();
        self.bind_pat_scalar(bind_pat, state_out_val, DType::F32);

        let mut state_out = vec![RegionParam::Scalar(state_out_val, DType::F32)];
        if !state_extents.is_empty() {
            let state_name = match bind_pat {
                Pat::Ident(n, _) => Some(n.clone()),
                Pat::Tuple(ps, _) => ps.first().and_then(|p| match p {
                    Pat::Ident(n, _) => Some(n.clone()),
                    _ => None,
                }),
                _ => None,
            };
            if let Some(sname) = state_name {
                let st_tid = self.builder.add_physical_view_decl(
                    registry::dense(DType::F32),
                    state_extents.clone(),
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                out.local_scratches.push(st_tid);
                self.tensor_reprs.insert(st_tid, registry::dense(DType::F32));
                self.tensor_dtypes.insert(st_tid, DType::F32);
                self.tensor_extents.insert(st_tid, state_extents.clone());
                self.tensors.insert(sname, st_tid);
                state_out = vec![RegionParam::Tensor(st_tid)];
            }
        }
        if let Pat::Tuple(ps, _) = bind_pat {
            if let Some(Pat::Ident(seq_name, _)) = ps.get(1) {
                let row_ext = self
                    .dims
                    .get("M")
                    .cloned()
                    .unwrap_or(SymExpr::Const(1));
                let elem_ext = state_extents
                    .first()
                    .cloned()
                    .unwrap_or(SymExpr::Const(1));
                let seq_exts = vec![row_ext, elem_ext];
                let seq_tid = self.builder.add_physical_view_decl(
                    registry::dense(DType::F32),
                    seq_exts.clone(),
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                out.local_scratches.push(seq_tid);
                self.tensor_reprs.insert(seq_tid, registry::dense(DType::F32));
                self.tensor_dtypes.insert(seq_tid, DType::F32);
                self.tensor_extents.insert(seq_tid, seq_exts);
                self.tensors.insert(seq_name.clone(), seq_tid);
            }
        }

        self.builder.push_stmt(
            out,
            Statement::Scan {
                domain: wd,
                iter_domain,
                law,
                segment_reset: None,
                state_in: vec![state_in_val],
                state_out,
                tape_outputs,
                checkpoints,
                exact_floor: exact,
                state_precision_target: None,
            },
        );
        Ok(())
    }

    /// Real `[W, W]` matrix-state lifting for `HouseholderDelta` / `KimiDelta` (`Rank1Affine`)
    /// scans: materializes `init` into a `[W, W]` state tensor, lifts the full scan body's
    /// per-step preprocessing (`unpack_tape` / `l2_norm_scaled` / `l2_norm` / sigmoid / softplus /
    /// exp decay) into local scratch operand buffers, emits `Statement::Scan` with
    /// `RecurrenceLaw::Rank1Affine`, and records taped suffix `(innov, k, d)` entries when present.
    #[allow(clippy::too_many_arguments)]
    fn lift_rank1_affine_scan(
        &mut self,
        recurrence: &str,
        init: &Expr,
        iter_pat: &Pat,
        domain: &Expr,
        body: &Block,
        bind_pat: &Pat,
        state_extents: &[SymExpr],
        exact: bool,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let per_channel_decay = matches!(recurrence, "KimiDelta" | "PerChannelRank1Affine");
        let w_sym = state_extents[0].clone();
        let w_pure = self.emit_sym_as_pure(&w_sym, out)?;

        // 1. Obtain or allocate the shared per-`ParFor` scratch pool (`state`, `q/k/v/b/d`, `seq_out`)
        // so `replay` -> `prefix` -> `suffix` reuse the same `[W, W]` state and operand buffers
        // (keeping Metal well below its 31-slot buffer ceiling).
        let m_dim = self.dims.get("M").cloned().unwrap_or(SymExpr::Const(1));
        let t_dim = self.dims.get("T").cloned().unwrap_or(SymExpr::Const(1));
        let pool_step_ext = SymExpr::Max(
            Box::new(m_dim.clone()),
            Box::new(SymExpr::Max(Box::new(t_dim), Box::new(SymExpr::Const(1)))),
        )
        .simplify();

        let pool = if let Some(existing) = self.rank1_scan_pool.clone() {
            if existing.per_channel_decay == per_channel_decay {
                existing
            } else {
                let d_exts = if per_channel_decay {
                    vec![pool_step_ext.clone(), w_sym.clone()]
                } else {
                    vec![pool_step_ext.clone()]
                };
                let new_pool = Rank1ScanScratchPool {
                    state_tid: self.alloc_local_scratch(
                        vec![w_sym.clone(), w_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    seq_out_tid: None,
                    q_buf: self.alloc_local_scratch(
                        vec![pool_step_ext.clone(), w_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    k_buf: self.alloc_local_scratch(
                        vec![pool_step_ext.clone(), w_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    v_buf: self.alloc_local_scratch(
                        vec![pool_step_ext.clone(), w_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    b_buf: self.alloc_local_scratch(vec![pool_step_ext.clone()], DType::F32, out),
                    d_buf: self.alloc_local_scratch(d_exts, DType::F32, out),
                    per_channel_decay,
                };
                self.rank1_scan_pool = Some(new_pool.clone());
                new_pool
            }
        } else {
            let d_exts = if per_channel_decay {
                vec![pool_step_ext.clone(), w_sym.clone()]
            } else {
                vec![pool_step_ext.clone()]
            };
            let new_pool = Rank1ScanScratchPool {
                state_tid: self.alloc_local_scratch(
                    vec![w_sym.clone(), w_sym.clone()],
                    DType::F32,
                    out,
                ),
                seq_out_tid: None,
                q_buf: self.alloc_local_scratch(
                    vec![pool_step_ext.clone(), w_sym.clone()],
                    DType::F32,
                    out,
                ),
                k_buf: self.alloc_local_scratch(
                    vec![pool_step_ext.clone(), w_sym.clone()],
                    DType::F32,
                    out,
                ),
                v_buf: self.alloc_local_scratch(
                    vec![pool_step_ext.clone(), w_sym.clone()],
                    DType::F32,
                    out,
                ),
                b_buf: self.alloc_local_scratch(vec![pool_step_ext.clone()], DType::F32, out),
                d_buf: self.alloc_local_scratch(d_exts, DType::F32, out),
                per_channel_decay,
            };
            self.rank1_scan_pool = Some(new_pool.clone());
            new_pool
        };

        let st_tid = pool.state_tid;

        // 2. Inspect step call at the tail of `body`.
        let tail_expr = body.tail.as_deref().or_else(|| {
            body.stmts.last().and_then(|s| match s {
                Stmt::Expr { expr, .. } => Some(expr),
                _ => None,
            })
        });
        let (step_fname, step_call_args): (&str, &[Expr]) = match tail_expr.map(|e| &e.kind) {
            Some(ExprKind::Call { callee, args, .. }) => {
                let n = match &callee.kind {
                    ExprKind::Ident(s) => s.as_str(),
                    ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
                    _ => "",
                };
                (n, args.as_slice())
            }
            _ => ("", &[]),
        };
        let is_replay = matches!(step_fname, "delta_replay_step" | "kimi_replay_step")
            || step_call_args.len() == 3;
        let is_taped = matches!(step_fname, "householder_step_taped" | "kimi_step_taped")
            && step_call_args.len() >= 8;

        let state_in = match &init.kind {
            ExprKind::Ident(name) if self.tensors.contains_key(name) => {
                let tid = self.tensors[name];
                if self.tensor_extents.get(&tid).is_some_and(|e| e.len() == 2) {
                    vec![RegionValue::Tensor(tid)]
                } else {
                    vec![RegionValue::Tensor(st_tid)]
                }
            }
            ExprKind::Index { receiver, indices } => {
                let src_tid = root_ident_of(receiver)
                    .and_then(|n| self.tensors.get(&n).copied())
                    .ok_or_else(|| LiftError::UnsupportedScan {
                        recurrence: recurrence.to_string(),
                        reason: "unknown tensor in scan init slice".into(),
                    })?;
                let mut prefix = Vec::new();
                for ia in indices {
                    if let IndexArg::Expr(e) = ia {
                        prefix.push(self.lift_expr(e, out)?);
                    }
                }
                let src_dt = self
                    .tensor_dtypes
                    .get(&src_tid)
                    .copied()
                    .unwrap_or(DType::F32);
                // Direct FP32 bank-slice seed binding: bind `[src_tid, prefix...]`
                // directly into `state_in` for ALL `Rank1Affine` scans (not only replay)
                // so lowering and `MatrixChunkedWy`/`FusedDecodeTokenScan` load each
                // seed cell once directly from `delta[src, vh]` with zero `pool.state_tid`
                // 2D copy loop.
                if src_dt == DType::F32 && src_tid != st_tid {
                    std::iter::once(RegionValue::Tensor(src_tid))
                        .chain(prefix.into_iter().map(|(e, dt)| RegionValue::Scalar(e, dt)))
                        .collect()
                } else {
                    let cp_wd = self
                        .builder
                        .add_work_domain(WorkDomainKind::Parallel, true);
                    let r_ax = self.builder.fresh_axis();
                    let c_ax = self.builder.fresh_axis();
                    let mut cp_body = self.builder.new_block(cp_wd);
                    let mut load_idxs: Vec<_> = prefix.into_iter().map(|(e, _)| e).collect();
                    load_idxs.push(PureExpr::Axis(r_ax));
                    load_idxs.push(PureExpr::Axis(c_ax));
                    let ld_v = self.builder.fresh_val();
                    self.builder.push_scoped(&mut cp_body, |scope| Statement::Load {
                        scope,
                        dst: ld_v,
                        tensor: src_tid,
                        indices: load_idxs,
                        dtype: src_dt,
                        component: None,
                    });
                    let val_f = self.ensure_f32(PureExpr::Val(ld_v), src_dt);
                    self.builder.push_scoped(&mut cp_body, |scope| Statement::Store {
                        scope,
                        tensor: st_tid,
                        indices: vec![PureExpr::Axis(r_ax), PureExpr::Axis(c_ax)],
                        value: val_f,
                    });
                    self.builder.push_stmt(
                        out,
                        Statement::ParFor {
                            domain: cp_wd,
                            axes: vec![
                                IterationDomain::Range {
                                    axis: r_ax,
                                    start: SymExpr::Const(0),
                                    end: w_sym.clone(),
                                    step: SymExpr::Const(1),
                                },
                                IterationDomain::Range {
                                    axis: c_ax,
                                    start: SymExpr::Const(0),
                                    end: w_sym.clone(),
                                    step: SymExpr::Const(1),
                                },
                            ],
                            body: cp_body,
                        },
                    );
                    vec![RegionValue::Tensor(st_tid)]
                }
            }
            _ => vec![RegionValue::Tensor(st_tid)],
        };

        // 3. Bind state_out (`st_tid`) and optional shared `seq_tid` (`[M, W] f32`).
        let state_name = match bind_pat {
            Pat::Ident(n, _) => Some(n.clone()),
            Pat::Tuple(ps, _) => ps.first().and_then(|p| match p {
                Pat::Ident(n, _) => Some(n.clone()),
                _ => None,
            }),
            _ => None,
        };
        if let Some(sname) = state_name {
            self.tensors.insert(sname, st_tid);
        }
        let seq_tid = if let Pat::Tuple(ps, _) = bind_pat {
            if let Some(Pat::Ident(seq_name, _)) = ps.get(1) {
                let tid = if let Some(existing_seq) = pool.seq_out_tid {
                    existing_seq
                } else {
                    let t = self.alloc_local_scratch(vec![m_dim, w_sym.clone()], DType::F32, out);
                    if let Some(ref mut p) = self.rank1_scan_pool {
                        p.seq_out_tid = Some(t);
                    }
                    t
                };
                self.tensors.insert(seq_name.clone(), tid);
                Some(tid)
            } else {
                None
            }
        } else {
            None
        };

        // Helper to lower `domain` for a fresh loop pass (preprocessing, scan, or post-tape).
        let lower_domain_once = |this: &mut Self,
                                 pat: &Pat,
                                 out_blk: &mut ComputationBlock|
         -> Result<(IterationDomain, AxisId), LiftError> {
            let axes = this.lower_loop_axes(pat, domain, out_blk)?;
            let dom = axes.into_iter().next().ok_or_else(|| {
                LiftError::UnsupportedScan {
                    recurrence: recurrence.to_string(),
                    reason: "scan domain has no iteration axes".into(),
                }
            })?;
            let ax = match &dom {
                IterationDomain::Range { axis, .. }
                | IterationDomain::RaggedRange { axis, .. }
                | IterationDomain::SpanList { axis, .. } => *axis,
                IterationDomain::Chained { elem_axis, .. } => *elem_axis,
            };
            Ok((dom, ax))
        };

        let nv_sym = self.dims.get("NV").cloned().unwrap_or(SymExpr::Const(1));
        let nk_sym = self.dims.get("NK").cloned().unwrap_or(SymExpr::Const(1));
        let nv_w = SymExpr::Mul(Box::new(nv_sym.clone()), Box::new(w_sym.clone()));
        let nk_w = SymExpr::Mul(Box::new(nk_sym.clone()), Box::new(w_sym.clone()));
        let nv_w_pure = self.emit_sym_as_pure(&nv_w, out)?;
        let decay_base_pure = self.emit_sym_as_pure(
            &SymExpr::Add(Box::new(nv_w), Box::new(nk_w)), out,
        )?;

        // 4. Emit per-step preprocessing `SeqFor` into the pooled operand buffers `(q, k, v, d, b)`.
        let (q_tid, k_tid, v_tid, d_tid, b_tid, taped_meta) = if is_replay {
            let u_buf = pool.v_buf;
            let k_buf = pool.k_buf;
            let d_buf = pool.d_buf;

            let prev_axes = self.axes.clone();
            let prev_par = self.enclosing_par_axes.clone();
            let (prep_dom, prep_ax) = lower_domain_once(self, iter_pat, out)?;
            let prep_wd = self
                .builder
                .add_work_domain(WorkDomainKind::SequentialCarry, true);
            let mut prep_body = self.builder.new_block(prep_wd);

            // Locate `unpack_tape(tape[src, j, ..], vh, kh)` / `unpack_kimi_tape(...)` in `body.stmts`.
            for s in &body.stmts {
                if let Stmt::Let { value, .. } = s {
                    if let ExprKind::Call { callee, args, .. } = &value.kind {
                        let cname = match &callee.kind {
                            ExprKind::Ident(n) => n.as_str(),
                            _ => "",
                        };
                        if matches!(cname, "unpack_tape" | "unpack_kimi_tape") && args.len() == 3 {
                            if let Some(tape_sl) =
                                self.try_resolve_vec_slice(&args[0], &mut prep_body)?
                            {
                                let (vh_e, _) = self.lift_expr(&args[1], &mut prep_body)?;
                                let (kh_e, _) = self.lift_expr(&args[2], &mut prep_body)?;
                                let vh_w = PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(vh_e.clone()),
                                    rhs: Box::new(w_pure.clone()),
                                    dtype: DType::I32,
                                };
                                let kh_w = PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(kh_e),
                                    rhs: Box::new(w_pure.clone()),
                                    dtype: DType::I32,
                                };
                                let k_base = PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(nv_w_pure.clone()),
                                    rhs: Box::new(kh_w),
                                    dtype: DType::I32,
                                };

                                // Copy u_j[0..W] and k_j[0..W] (and d_j[0..W] if per_channel_decay)
                                let inner_wd = self
                                    .builder
                                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                                let c_ax = self.builder.fresh_axis();
                                let mut inner_body = self.builder.new_block(inner_wd);
                                let u_idx = PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(vh_w.clone()),
                                    rhs: Box::new(PureExpr::Axis(c_ax)),
                                    dtype: DType::I32,
                                };
                                let (uv, udt) =
                                    self.emit_vec_slice_load(&tape_sl, u_idx, &mut inner_body);
                                let uf = self.ensure_f32(uv, udt);
                                self.builder.push_scoped(&mut inner_body, |scope| Statement::Store {
                                    scope,
                                    tensor: u_buf,
                                    indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(c_ax)],
                                    value: uf,
                                });
                                let k_idx = PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(k_base),
                                    rhs: Box::new(PureExpr::Axis(c_ax)),
                                    dtype: DType::I32,
                                };
                                let (kv, kdt) =
                                    self.emit_vec_slice_load(&tape_sl, k_idx, &mut inner_body);
                                let kf = self.ensure_f32(kv, kdt);
                                self.builder.push_scoped(&mut inner_body, |scope| Statement::Store {
                                    scope,
                                    tensor: k_buf,
                                    indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(c_ax)],
                                    value: kf,
                                });
                                if per_channel_decay {
                                    let d_idx = PureExpr::Binary {
                                        op: PureBinaryOp::Add,
                                        lhs: Box::new(PureExpr::Binary {
                                            op: PureBinaryOp::Add,
                                            lhs: Box::new(decay_base_pure.clone()),
                                            rhs: Box::new(vh_w.clone()),
                                            dtype: DType::I32,
                                        }),
                                        rhs: Box::new(PureExpr::Axis(c_ax)),
                                        dtype: DType::I32,
                                    };
                                    let (dv, ddt) =
                                        self.emit_vec_slice_load(&tape_sl, d_idx, &mut inner_body);
                                    let df = self.ensure_f32(dv, ddt);
                                    self.builder.push_scoped(&mut inner_body, |scope| {
                                        Statement::Store {
                                            scope,
                                            tensor: d_buf,
                                            indices: vec![
                                                PureExpr::Axis(prep_ax),
                                                PureExpr::Axis(c_ax),
                                            ],
                                            value: df,
                                        }
                                    });
                                }
                                self.builder.push_stmt(
                                    &mut prep_body,
                                    Statement::SeqFor {
                                        domain: inner_wd,
                                        axes: vec![IterationDomain::Range {
                                            axis: c_ax,
                                            start: SymExpr::Const(0),
                                            end: w_sym.clone(),
                                            step: SymExpr::Const(1),
                                        }],
                                        body: inner_body,
                                    },
                                );
                                if !per_channel_decay {
                                    let d_idx = PureExpr::Binary {
                                        op: PureBinaryOp::Add,
                                        lhs: Box::new(decay_base_pure.clone()),
                                        rhs: Box::new(vh_e),
                                        dtype: DType::I32,
                                    };
                                    let (dv, ddt) =
                                        self.emit_vec_slice_load(&tape_sl, d_idx, &mut prep_body);
                                    let df = self.ensure_f32(dv, ddt);
                                    self.builder.push_scoped(&mut prep_body, |scope| {
                                        Statement::Store {
                                            scope,
                                            tensor: d_buf,
                                            indices: vec![PureExpr::Axis(prep_ax)],
                                            value: df,
                                        }
                                    });
                                }
                            }
                        }
                    }
                }
            }
            self.axes = prev_axes;
            self.enclosing_par_axes = prev_par;
            self.builder.push_stmt(
                out,
                Statement::SeqFor {
                    domain: prep_wd,
                    axes: vec![prep_dom],
                    body: prep_body,
                },
            );
            (k_buf, k_buf, u_buf, d_buf, d_buf, None)
        } else {
            let q_buf = pool.q_buf;
            let k_buf = pool.k_buf;
            let v_buf = pool.v_buf;
            let b_buf = pool.b_buf;
            let d_buf = pool.d_buf;

            let prev_axes = self.axes.clone();
            let prev_par = self.enclosing_par_axes.clone();
            let prev_scalars = self.scalars.clone();
            let prev_tensors = self.tensors.clone();
            let prev_views = self.view_slices.clone();
            let (prep_dom, prep_ax) = lower_domain_once(self, iter_pat, out)?;
            let prep_wd = self
                .builder
                .add_work_domain(WorkDomainKind::SequentialCarry, true);
            let mut prep_body = self.builder.new_block(prep_wd);

            for s in &body.stmts {
                self.lift_stmt(s, &mut prep_body)?;
            }

            if step_call_args.len() >= 5 {
                // `step(d, b, q, k, v, ...)`
                let (b_e, b_dt) = self.lift_expr(&step_call_args[1], &mut prep_body)?;
                let bf = self.ensure_f32(b_e, b_dt);
                self.builder
                    .push_scoped(&mut prep_body, |scope| Statement::Store {
                        scope,
                        tensor: b_buf,
                        indices: vec![PureExpr::Axis(prep_ax)],
                        value: bf,
                    });
                if !per_channel_decay {
                    let (d_e, d_dt) = self.lift_expr(&step_call_args[0], &mut prep_body)?;
                    let df = self.ensure_f32(d_e, d_dt);
                    self.builder
                        .push_scoped(&mut prep_body, |scope| Statement::Store {
                            scope,
                            tensor: d_buf,
                            indices: vec![PureExpr::Axis(prep_ax)],
                            value: df,
                        });
                }
                let q_sl = self.try_lift_vector_expr(&step_call_args[2], &mut prep_body)?;
                let k_sl = self.try_lift_vector_expr(&step_call_args[3], &mut prep_body)?;
                let v_sl = self.try_lift_vector_expr(&step_call_args[4], &mut prep_body)?;
                let d_sl = if per_channel_decay {
                    self.try_lift_vector_expr(&step_call_args[0], &mut prep_body)?
                } else {
                    None
                };

                let cp_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                let c_ax = self.builder.fresh_axis();
                let mut cp_body = self.builder.new_block(cp_wd);
                for (sl_opt, dst_t) in [
                    (q_sl.as_ref(), q_buf),
                    (k_sl.as_ref(), k_buf),
                    (v_sl.as_ref(), v_buf),
                ] {
                    if let Some(sl) = sl_opt {
                        let (val, dt) =
                            self.emit_vec_slice_load(sl, PureExpr::Axis(c_ax), &mut cp_body);
                        let vf = self.ensure_f32(val, dt);
                        self.builder
                            .push_scoped(&mut cp_body, |scope| Statement::Store {
                                scope,
                                tensor: dst_t,
                                indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(c_ax)],
                                value: vf,
                            });
                    }
                }
                if let Some(dsl) = d_sl.as_ref() {
                    let (val, dt) =
                        self.emit_vec_slice_load(dsl, PureExpr::Axis(c_ax), &mut cp_body);
                    let vf = self.ensure_f32(val, dt);
                    self.builder
                        .push_scoped(&mut cp_body, |scope| Statement::Store {
                            scope,
                            tensor: d_buf,
                            indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(c_ax)],
                            value: vf,
                        });
                }
                self.builder.push_stmt(
                    &mut prep_body,
                    Statement::SeqFor {
                        domain: cp_wd,
                        axes: vec![IterationDomain::Range {
                            axis: c_ax,
                            start: SymExpr::Const(0),
                            end: w_sym.clone(),
                            step: SymExpr::Const(1),
                        }],
                        body: cp_body,
                    },
                );
            }

            self.axes = prev_axes;
            self.enclosing_par_axes = prev_par;
            self.scalars = prev_scalars;
            self.tensors = prev_tensors;
            self.view_slices = prev_views;
            self.builder.push_stmt(
                out,
                Statement::SeqFor {
                    domain: prep_wd,
                    axes: vec![prep_dom],
                    body: prep_body,
                },
            );

            let taped_meta = if is_taped {
                let tape_sl = self.try_resolve_view_slice(&step_call_args[5], out)?;
                let (vh_e, _) = self.lift_expr(&step_call_args[6], out)?;
                let (kh_e, _) = self.lift_expr(&step_call_args[7], out)?;
                tape_sl.and_then(|(tape_tid, prefix)| {
                    prefix.first().cloned().map(|dst_e| (tape_tid, dst_e, vh_e, kh_e))
                })
            } else {
                None
            };
            (q_buf, k_buf, v_buf, d_buf, b_buf, taped_meta)
        };

        // 5. Emit `Statement::Scan` with `RecurrenceLaw::Rank1Affine`.
        let prev_axes = self.axes.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let (scan_dom, scan_ax) = lower_domain_once(self, iter_pat, out)?;
        self.axes = prev_axes;
        self.enclosing_par_axes = prev_par;

        let suffix_start = match &scan_dom {
            IterationDomain::RaggedRange { start, .. } => start.clone(),
            IterationDomain::Range { start, .. } if start.simplify() == SymExpr::Const(0) => {
                PureExpr::Const(ReferenceScalar::U32(0))
            }
            other => {
                return Err(LiftError::UnsupportedExpr {
                    context: "Rank1Affine scan suffix_start".into(),
                    kind: format!("expected RaggedRange or 0-based Range domain, found {other:?}"),
                });
            }
        };

        let mut tape_outputs = Vec::new();
        if let Some(sq) = seq_tid {
            tape_outputs.push(TapeOutputDesc {
                tensor: sq,
                indices: vec![PureExpr::Axis(scan_ax)],
                dtype: DType::F32,
                precision_target: None,
            });
        }
        if let Some((tape_tid, ref dst_e, ref vh_e, ref kh_e)) = taped_meta {
            let tape_idx = PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(PureExpr::Axis(scan_ax)),
                rhs: Box::new(suffix_start.clone()),
                dtype: DType::U32,
            };
            let vh_w = PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(vh_e.clone()),
                rhs: Box::new(w_pure.clone()),
                dtype: DType::I32,
            };
            let kh_w = PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(kh_e.clone()),
                rhs: Box::new(w_pure.clone()),
                dtype: DType::I32,
            };
            let k_base = PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(nv_w_pure),
                rhs: Box::new(kh_w),
                dtype: DType::I32,
            };
            let d_base = PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(decay_base_pure),
                rhs: Box::new(if per_channel_decay {
                    vh_w.clone()
                } else {
                    vh_e.clone()
                }),
                dtype: DType::I32,
            };
            tape_outputs.push(TapeOutputDesc {
                tensor: tape_tid,
                indices: vec![dst_e.clone(), tape_idx, vh_w, k_base, d_base],
                dtype: DType::F32,
                precision_target: None,
            });
        }

        let scan_wd = self
            .builder
            .add_work_domain(WorkDomainKind::SequentialCarry, false);
        self.builder.push_stmt(
            out,
            Statement::Scan {
                domain: scan_wd,
                iter_domain: scan_dom,
                law: RecurrenceLaw::Rank1Affine {
                    key_dim: w_sym.clone(),
                    value_dim: w_sym.clone(),
                    state_dtype: DType::F32,
                    per_channel_decay,
                    q: q_tid,
                    k: k_tid,
                    v: v_tid,
                    decay: d_tid,
                    beta: b_tid,
                },
                segment_reset: None,
                state_in,
                state_out: vec![RegionParam::Tensor(st_tid)],
                tape_outputs,
                checkpoints: Vec::new(),
                exact_floor: exact,
                state_precision_target: None,
            },
        );

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lift_diagonal_ssm_scan(
        &mut self,
        recurrence: &str,
        init: &Expr,
        iter_pat: &Pat,
        domain: &Expr,
        body: &Block,
        bind_pat: &Pat,
        state_extents: &[SymExpr],
        exact: bool,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let p_sym = state_extents[0].clone();
        let n_sym = state_extents[1].clone();
        let p_pure = self.emit_sym_as_pure(&p_sym, out)?;
        let n_pure = self.emit_sym_as_pure(&n_sym, out)?;

        // 1. Obtain or allocate the shared per-`ParFor` scratch pool (`state`, `d/u/b/c/skip_x`, `seq_out`)
        // so `replay` -> `prefix` -> `suffix` reuse the same `[P, N]` state and operand buffers.
        let m_dim = self.dims.get("M").cloned().unwrap_or(SymExpr::Const(1));
        let t_dim = self.dims.get("T").cloned().unwrap_or(SymExpr::Const(1));
        let pool_step_ext = SymExpr::Max(
            Box::new(m_dim.clone()),
            Box::new(SymExpr::Max(
                Box::new(t_dim.clone()),
                Box::new(SymExpr::Const(1)),
            )),
        )
        .simplify();

        let pool = if let Some(existing) = self.diagonal_ssm_scan_pool.clone() {
            if existing.p_sym == p_sym && existing.n_sym == n_sym {
                existing
            } else {
                let new_pool = DiagonalSsmScanScratchPool {
                    state_tid: self.alloc_local_scratch(
                        vec![p_sym.clone(), n_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    seq_out_tid: None,
                    d_buf: self.alloc_local_scratch(vec![pool_step_ext.clone()], DType::F32, out),
                    u_buf: self.alloc_local_scratch(
                        vec![pool_step_ext.clone(), p_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    b_buf: self.alloc_local_scratch(
                        vec![pool_step_ext.clone(), n_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    c_buf: self.alloc_local_scratch(
                        vec![pool_step_ext.clone(), n_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    skip_x_buf: self.alloc_local_scratch(
                        vec![pool_step_ext.clone(), p_sym.clone()],
                        DType::F32,
                        out,
                    ),
                    p_sym: p_sym.clone(),
                    n_sym: n_sym.clone(),
                };
                self.diagonal_ssm_scan_pool = Some(new_pool.clone());
                new_pool
            }
        } else {
            let new_pool = DiagonalSsmScanScratchPool {
                state_tid: self.alloc_local_scratch(
                    vec![p_sym.clone(), n_sym.clone()],
                    DType::F32,
                    out,
                ),
                seq_out_tid: None,
                d_buf: self.alloc_local_scratch(vec![pool_step_ext.clone()], DType::F32, out),
                u_buf: self.alloc_local_scratch(
                    vec![pool_step_ext.clone(), p_sym.clone()],
                    DType::F32,
                    out,
                ),
                b_buf: self.alloc_local_scratch(
                    vec![pool_step_ext.clone(), n_sym.clone()],
                    DType::F32,
                    out,
                ),
                c_buf: self.alloc_local_scratch(
                    vec![pool_step_ext.clone(), n_sym.clone()],
                    DType::F32,
                    out,
                ),
                skip_x_buf: self.alloc_local_scratch(
                    vec![pool_step_ext.clone(), p_sym.clone()],
                    DType::F32,
                    out,
                ),
                p_sym: p_sym.clone(),
                n_sym: n_sym.clone(),
            };
            self.diagonal_ssm_scan_pool = Some(new_pool.clone());
            new_pool
        };

        let st_tid = pool.state_tid;

        // Materialize `init` into `st_tid` when `init` is a sliced 4D view (`state[src, head, .., ..]`),
        // or pass `init_tid` directly when `init` is already a 2D tensor (`s0`, `s_pub`).
        let init_tid = match &init.kind {
            ExprKind::Ident(name) if self.tensors.contains_key(name) => {
                let tid = self.tensors[name];
                if self.tensor_extents.get(&tid).is_some_and(|e| e.len() == 2) {
                    tid
                } else {
                    st_tid
                }
            }
            ExprKind::Index { receiver, indices } => {
                let src_tid = root_ident_of(receiver)
                    .and_then(|n| self.tensors.get(&n).copied())
                    .ok_or_else(|| LiftError::UnsupportedScan {
                        recurrence: recurrence.to_string(),
                        reason: "unknown tensor in scan init slice".into(),
                    })?;
                let mut prefix = Vec::new();
                for ia in indices {
                    if let IndexArg::Expr(e) = ia {
                        prefix.push(self.lift_expr(e, out)?.0);
                    }
                }
                let src_dt = self
                    .tensor_dtypes
                    .get(&src_tid)
                    .copied()
                    .unwrap_or(DType::F32);
                let cp_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::ControlLoop, true);
                let p_ax = self.builder.fresh_axis();
                let n_ax = self.builder.fresh_axis();
                let mut cp_body = self.builder.new_block(cp_wd);
                let mut load_idxs = prefix;
                load_idxs.push(PureExpr::Axis(p_ax));
                load_idxs.push(PureExpr::Axis(n_ax));
                let ld_v = self.builder.fresh_val();
                self.builder.push_scoped(&mut cp_body, |scope| Statement::Load {
                    scope,
                    dst: ld_v,
                    tensor: src_tid,
                    indices: load_idxs,
                    dtype: src_dt,
                    component: None,
                });
                let val_f = self.ensure_f32(PureExpr::Val(ld_v), src_dt);
                self.builder.push_scoped(&mut cp_body, |scope| Statement::Store {
                    scope,
                    tensor: st_tid,
                    indices: vec![PureExpr::Axis(p_ax), PureExpr::Axis(n_ax)],
                    value: val_f,
                });
                self.builder.push_stmt(
                    out,
                    Statement::SeqFor {
                        domain: cp_wd,
                        axes: vec![
                            IterationDomain::Range {
                                axis: p_ax,
                                start: SymExpr::Const(0),
                                end: p_sym.clone(),
                                step: SymExpr::Const(1),
                            },
                            IterationDomain::Range {
                                axis: n_ax,
                                start: SymExpr::Const(0),
                                end: n_sym.clone(),
                                step: SymExpr::Const(1),
                            },
                        ],
                        body: cp_body,
                    },
                );
                st_tid
            }
            _ => st_tid,
        };

        // 2. Inspect step call at the tail of `body`.
        let tail_expr = body.tail.as_deref().or_else(|| {
            body.stmts.last().and_then(|s| match s {
                Stmt::Expr { expr, .. } => Some(expr),
                _ => None,
            })
        });
        let (step_fname, step_call_args): (&str, &[Expr]) = match tail_expr.map(|e| &e.kind) {
            Some(ExprKind::Call { callee, args, .. }) => {
                let n = match &callee.kind {
                    ExprKind::Ident(s) => s.as_str(),
                    ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
                    _ => "",
                };
                (n, args.as_slice())
            }
            _ => ("", &[]),
        };
        let is_replay = step_fname == "ssm_replay_step" || step_call_args.len() == 3;
        let is_taped = step_fname == "ssm_step_taped" && step_call_args.len() >= 9;

        // 3. Bind state_out (`st_tid`) and optional shared `seq_tid` (`[M, P] f32`).
        let state_name = match bind_pat {
            Pat::Ident(n, _) => Some(n.clone()),
            Pat::Tuple(ps, _) => ps.first().and_then(|p| match p {
                Pat::Ident(n, _) => Some(n.clone()),
                _ => None,
            }),
            _ => None,
        };
        if let Some(sname) = state_name {
            self.tensors.insert(sname, st_tid);
        }
        let seq_tid = if let Pat::Tuple(ps, _) = bind_pat {
            if let Some(Pat::Ident(seq_name, _)) = ps.get(1) {
                let tid = if let Some(existing_seq) = pool.seq_out_tid {
                    existing_seq
                } else {
                    let t = self.alloc_local_scratch(vec![m_dim, p_sym.clone()], DType::F32, out);
                    if let Some(ref mut p) = self.diagonal_ssm_scan_pool {
                        p.seq_out_tid = Some(t);
                    }
                    t
                };
                self.tensors.insert(seq_name.clone(), tid);
                Some(tid)
            } else {
                None
            }
        } else {
            None
        };

        let lower_domain_once = |this: &mut Self,
                                 pat: &Pat,
                                 out_blk: &mut ComputationBlock|
         -> Result<(IterationDomain, AxisId), LiftError> {
            let axes = this.lower_loop_axes(pat, domain, out_blk)?;
            let dom = axes.into_iter().next().ok_or_else(|| {
                LiftError::UnsupportedScan {
                    recurrence: recurrence.to_string(),
                    reason: "scan domain has no iteration axes".into(),
                }
            })?;
            let ax = match &dom {
                IterationDomain::Range { axis, .. }
                | IterationDomain::RaggedRange { axis, .. }
                | IterationDomain::SpanList { axis, .. } => *axis,
                IterationDomain::Chained { elem_axis, .. } => *elem_axis,
            };
            Ok((dom, ax))
        };

        let nh_sym = self.dims.get("NH").cloned().unwrap_or(SymExpr::Const(1));
        let g_sym = self.dims.get("G").cloned().unwrap_or(SymExpr::Const(1));
        let nh_pure = self.emit_sym_as_pure(&nh_sym, out)?;
        let g_pure = self.emit_sym_as_pure(&g_sym, out)?;
        let nh_p = SymExpr::Mul(Box::new(nh_sym.clone()), Box::new(p_sym.clone()));
        let g_n = SymExpr::Mul(Box::new(g_sym.clone()), Box::new(n_sym.clone()));
        let nh_p_pure = self.emit_sym_as_pure(&nh_p, out)?;
        let decay_base_pure = self.emit_sym_as_pure(
            &SymExpr::Add(Box::new(nh_p), Box::new(g_n)), out,
        )?;

        // 4. Emit per-step preprocessing `SeqFor` into `(d_buf, u_buf, b_buf, c_buf, skip_x_buf)`,
        //    preserving every authored expression in `body.stmts` and `step_call_args`.
        let (d_tid, u_tid, b_tid, c_tid, has_skip) = if is_replay {
            let d_buf = pool.d_buf;
            let u_buf = pool.u_buf;
            let b_buf = pool.b_buf;

            let prev_axes = self.axes.clone();
            let prev_par = self.enclosing_par_axes.clone();
            let (prep_dom, prep_ax) = lower_domain_once(self, iter_pat, out)?;
            let prep_wd = self
                .builder
                .add_work_domain(WorkDomainKind::SequentialCarry, true);
            let mut prep_body = self.builder.new_block(prep_wd);

            for s in &body.stmts {
                if let Stmt::Let { value, .. } = s {
                    if let ExprKind::Call { callee, args, .. } = &value.kind {
                        let cname = match &callee.kind {
                            ExprKind::Ident(n) => n.as_str(),
                            _ => "",
                        };
                        if cname == "unpack_ssm_tape" && args.len() == 3 {
                            if let Some(tape_sl) =
                                self.try_resolve_vec_slice(&args[0], &mut prep_body)?
                            {
                                let (head_e, _) = self.lift_expr(&args[1], &mut prep_body)?;
                                let (group_e, _) = self.lift_expr(&args[2], &mut prep_body)?;
                                let head_p = PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(head_e.clone()),
                                    rhs: Box::new(p_pure.clone()),
                                    dtype: DType::I32,
                                };
                                let group_n = PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(group_e),
                                    rhs: Box::new(n_pure.clone()),
                                    dtype: DType::I32,
                                };
                                let b_base = PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(nh_p_pure.clone()),
                                    rhs: Box::new(group_n),
                                    dtype: DType::I32,
                                };

                                // Copy `u_j[0..P]` from `tape[src, j, head * P + p]`.
                                let u_wd = self
                                    .builder
                                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                                let p_ax = self.builder.fresh_axis();
                                let mut u_body = self.builder.new_block(u_wd);
                                let u_idx = PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(head_p),
                                    rhs: Box::new(PureExpr::Axis(p_ax)),
                                    dtype: DType::I32,
                                };
                                let (uv, udt) =
                                    self.emit_vec_slice_load(&tape_sl, u_idx, &mut u_body);
                                let uf = self.ensure_f32(uv, udt);
                                self.builder.push_scoped(&mut u_body, |scope| Statement::Store {
                                    scope,
                                    tensor: u_buf,
                                    indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(p_ax)],
                                    value: uf,
                                });
                                self.builder.push_stmt(
                                    &mut prep_body,
                                    Statement::SeqFor {
                                        domain: u_wd,
                                        axes: vec![IterationDomain::Range {
                                            axis: p_ax,
                                            start: SymExpr::Const(0),
                                            end: p_sym.clone(),
                                            step: SymExpr::Const(1),
                                        }],
                                        body: u_body,
                                    },
                                );

                                // Copy `b_j[0..N]` from `tape[src, j, NH * P + group * N + n]`.
                                let b_wd = self
                                    .builder
                                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                                let n_ax = self.builder.fresh_axis();
                                let mut b_body = self.builder.new_block(b_wd);
                                let b_idx = PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(b_base),
                                    rhs: Box::new(PureExpr::Axis(n_ax)),
                                    dtype: DType::I32,
                                };
                                let (bv, bdt) =
                                    self.emit_vec_slice_load(&tape_sl, b_idx, &mut b_body);
                                let bf = self.ensure_f32(bv, bdt);
                                self.builder.push_scoped(&mut b_body, |scope| Statement::Store {
                                    scope,
                                    tensor: b_buf,
                                    indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(n_ax)],
                                    value: bf,
                                });
                                self.builder.push_stmt(
                                    &mut prep_body,
                                    Statement::SeqFor {
                                        domain: b_wd,
                                        axes: vec![IterationDomain::Range {
                                            axis: n_ax,
                                            start: SymExpr::Const(0),
                                            end: n_sym.clone(),
                                            step: SymExpr::Const(1),
                                        }],
                                        body: b_body,
                                    },
                                );

                                // Copy scalar `d_j` from `tape[src, j, NH * P + G * N + head]`.
                                let d_idx = PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(decay_base_pure.clone()),
                                    rhs: Box::new(head_e),
                                    dtype: DType::I32,
                                };
                                let (dv, ddt) =
                                    self.emit_vec_slice_load(&tape_sl, d_idx, &mut prep_body);
                                let df = self.ensure_f32(dv, ddt);
                                self.builder.push_scoped(&mut prep_body, |scope| {
                                    Statement::Store {
                                        scope,
                                        tensor: d_buf,
                                        indices: vec![PureExpr::Axis(prep_ax)],
                                        value: df,
                                    }
                                });
                            }
                        }
                    }
                }
            }
            self.axes = prev_axes;
            self.enclosing_par_axes = prev_par;
            self.builder.push_stmt(
                out,
                Statement::SeqFor {
                    domain: prep_wd,
                    axes: vec![prep_dom],
                    body: prep_body,
                },
            );
            (d_buf, u_buf, b_buf, b_buf, false)
        } else {
            let d_buf = pool.d_buf;
            let u_buf = pool.u_buf;
            let b_buf = pool.b_buf;
            let c_buf = pool.c_buf;
            let skip_x_buf = pool.skip_x_buf;

            let prev_axes = self.axes.clone();
            let prev_par = self.enclosing_par_axes.clone();
            let prev_scalars = self.scalars.clone();
            let prev_tensors = self.tensors.clone();
            let prev_views = self.view_slices.clone();
            let (prep_dom, prep_ax) = lower_domain_once(self, iter_pat, out)?;
            let prep_start = match &prep_dom {
                IterationDomain::RaggedRange { start, .. } => start.clone(),
                IterationDomain::Range { start, .. } if start.simplify() == SymExpr::Const(0) => {
                    PureExpr::Const(ReferenceScalar::U32(0))
                }
                other => {
                    return Err(LiftError::UnsupportedExpr {
                        context: "DiagonalAffine scan prep_start".into(),
                        kind: format!(
                            "expected RaggedRange or 0-based Range domain, found {other:?}"
                        ),
                    });
                }
            };
            let prep_wd = self
                .builder
                .add_work_domain(WorkDomainKind::SequentialCarry, true);
            let mut prep_body = self.builder.new_block(prep_wd);

            for s in &body.stmts {
                self.lift_stmt(s, &mut prep_body)?;
            }

            let mut has_skip = false;
            if step_call_args.len() >= 5 {
                // `ssm_step(decay, dt, x_vec, b_vec, c_vec, skip_val)` or
                // `ssm_step_taped(decay, dt, x_vec, b_vec, c_vec, skip_val, tape[dst, .., ..], head, group)`
                let (d_e, d_dt) = self.lift_expr(&step_call_args[0], &mut prep_body)?;
                let df = self.ensure_f32(d_e, d_dt);
                self.builder
                    .push_scoped(&mut prep_body, |scope| Statement::Store {
                        scope,
                        tensor: d_buf,
                        indices: vec![PureExpr::Axis(prep_ax)],
                        value: df.clone(),
                    });

                let (dt_e, dt_dt) = self.lift_expr(&step_call_args[1], &mut prep_body)?;
                let dtf = self.ensure_f32(dt_e, dt_dt);

                let skip_f = if let Some(skip_arg) = step_call_args.get(5) {
                    let (sk_e, sk_dt) = self.lift_expr(skip_arg, &mut prep_body)?;
                    has_skip = true;
                    Some(self.ensure_f32(sk_e, sk_dt))
                } else {
                    None
                };

                let x_sl = self.try_lift_vector_expr(&step_call_args[2], &mut prep_body)?;
                let b_sl = self.try_lift_vector_expr(&step_call_args[3], &mut prep_body)?;
                let c_sl = self.try_lift_vector_expr(&step_call_args[4], &mut prep_body)?;

                // Materialize `u[row, p] = dt * x_vec[p]` and `skip_x[row, p] = skip * x_vec[p]`.
                if let Some(ref xsl) = x_sl {
                    let cp_p_wd = self
                        .builder
                        .add_work_domain(WorkDomainKind::SequentialCarry, true);
                    let p_ax = self.builder.fresh_axis();
                    let mut cp_p_body = self.builder.new_block(cp_p_wd);
                    let (xv, xdt) =
                        self.emit_vec_slice_load(xsl, PureExpr::Axis(p_ax), &mut cp_p_body);
                    let xf = self.ensure_f32(xv, xdt);
                    let uf = PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(dtf),
                        rhs: Box::new(xf.clone()),
                        dtype: DType::F32,
                    };
                    self.builder
                        .push_scoped(&mut cp_p_body, |scope| Statement::Store {
                            scope,
                            tensor: u_buf,
                            indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(p_ax)],
                            value: uf,
                        });
                    if let Some(ref sf) = skip_f {
                        let sxf = PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(sf.clone()),
                            rhs: Box::new(xf),
                            dtype: DType::F32,
                        };
                        self.builder
                            .push_scoped(&mut cp_p_body, |scope| Statement::Store {
                                scope,
                                tensor: skip_x_buf,
                                indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(p_ax)],
                                value: sxf,
                            });
                    }
                    self.builder.push_stmt(
                        &mut prep_body,
                        Statement::SeqFor {
                            domain: cp_p_wd,
                            axes: vec![IterationDomain::Range {
                                axis: p_ax,
                                start: SymExpr::Const(0),
                                end: p_sym.clone(),
                                step: SymExpr::Const(1),
                            }],
                            body: cp_p_body,
                        },
                    );
                }

                // Materialize `b[row, n] = b_vec[n]` and `c[row, n] = c_vec[n]`.
                let cp_n_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                let n_ax = self.builder.fresh_axis();
                let mut cp_n_body = self.builder.new_block(cp_n_wd);
                for (sl_opt, dst_t) in [(b_sl.as_ref(), b_buf), (c_sl.as_ref(), c_buf)] {
                    if let Some(sl) = sl_opt {
                        let (val, dt) =
                            self.emit_vec_slice_load(sl, PureExpr::Axis(n_ax), &mut cp_n_body);
                        let vf = self.ensure_f32(val, dt);
                        self.builder
                            .push_scoped(&mut cp_n_body, |scope| Statement::Store {
                                scope,
                                tensor: dst_t,
                                indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(n_ax)],
                                value: vf,
                            });
                    }
                }
                self.builder.push_stmt(
                    &mut prep_body,
                    Statement::SeqFor {
                        domain: cp_n_wd,
                        axes: vec![IterationDomain::Range {
                            axis: n_ax,
                            start: SymExpr::Const(0),
                            end: n_sym.clone(),
                            step: SymExpr::Const(1),
                        }],
                        body: cp_n_body,
                    },
                );

                // For `ssm_step_taped`, record `(u, b, decay)` into `tape[dst, row - suffix_start, ..]`
                // when `row - suffix_start < T`.
                if is_taped {
                    if let Some((tape_tid, tape_prefix)) =
                        self.try_resolve_view_slice(&step_call_args[6], &mut prep_body)?
                    {
                        if let Some(dst_e) = tape_prefix.first().cloned() {
                            let (head_e, _) =
                                self.lift_expr(&step_call_args[7], &mut prep_body)?;
                            let (group_e, _) =
                                self.lift_expr(&step_call_args[8], &mut prep_body)?;
                            let tape_idx = PureExpr::Binary {
                                op: PureBinaryOp::Sub,
                                lhs: Box::new(PureExpr::Axis(prep_ax)),
                                rhs: Box::new(prep_start),
                                dtype: DType::U32,
                            };
                            let t_pure = super::symbolic::lower(
                                &t_dim,
                                DType::U32,
                                &mut super::lift::SymbolicLift {
                                    builder: self.builder,
                                    block: &mut prep_body,
                                    locals: &self.scalars,
                                },
                            )
                            .map_err(LiftError::UnsupportedNatExpr)?;
                            let in_bounds = PureExpr::Binary {
                                op: PureBinaryOp::Lt,
                                lhs: Box::new(tape_idx.clone()),
                                rhs: Box::new(t_pure),
                                dtype: DType::Bool,
                            };

                            let then_wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::StraightLine, true);
                            let mut then_block = self.builder.new_block(then_wd);
                            let else_wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::StraightLine, true);
                            let else_block = self.builder.new_block(else_wd);

                            let d_off = PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(decay_base_pure),
                                rhs: Box::new(head_e.clone()),
                                dtype: DType::I32,
                            };
                            self.builder
                                .push_scoped(&mut then_block, |scope| Statement::Store {
                                    scope,
                                    tensor: tape_tid,
                                    indices: vec![dst_e.clone(), tape_idx.clone(), d_off],
                                    value: df,
                                });

                            let head_p = PureExpr::Binary {
                                op: PureBinaryOp::Mul,
                                lhs: Box::new(head_e.clone()),
                                rhs: Box::new(p_pure),
                                dtype: DType::I32,
                            };
                            let tp_wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::SequentialCarry, true);
                            let tp_ax = self.builder.fresh_axis();
                            let mut tp_body = self.builder.new_block(tp_wd);
                            let u_ld = self.builder.fresh_val();
                            self.builder.push_scoped(&mut tp_body, |scope| Statement::Load {
                                scope,
                                dst: u_ld,
                                tensor: u_buf,
                                indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(tp_ax)],
                                dtype: DType::F32,
                                component: None,
                            });
                            let u_off = PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(head_p),
                                rhs: Box::new(PureExpr::Axis(tp_ax)),
                                dtype: DType::I32,
                            };
                            self.builder
                                .push_scoped(&mut tp_body, |scope| Statement::Store {
                                    scope,
                                    tensor: tape_tid,
                                    indices: vec![dst_e.clone(), tape_idx.clone(), u_off],
                                    value: PureExpr::Val(u_ld),
                                });
                            self.builder.push_stmt(
                                &mut then_block,
                                Statement::SeqFor {
                                    domain: tp_wd,
                                    axes: vec![IterationDomain::Range {
                                        axis: tp_ax,
                                        start: SymExpr::Const(0),
                                        end: p_sym.clone(),
                                        step: SymExpr::Const(1),
                                    }],
                                    body: tp_body,
                                },
                            );

                            // Only the group-leader head (`G > 0 && head * G == group * NH`) writes
                            // the shared group `b_vec` into `tape[dst, t_idx, NH*P + group*N + n]`,
                            // preventing parallel races across heads in the same group.
                            let g_pos = PureExpr::Binary {
                                op: PureBinaryOp::Gt,
                                lhs: Box::new(g_pure.clone()),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                                dtype: DType::Bool,
                            };
                            let leader_eq = PureExpr::Binary {
                                op: PureBinaryOp::Eq,
                                lhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(head_e),
                                    rhs: Box::new(g_pure),
                                    dtype: DType::I32,
                                }),
                                rhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(group_e.clone()),
                                    rhs: Box::new(nh_pure),
                                    dtype: DType::I32,
                                }),
                                dtype: DType::Bool,
                            };
                            let is_group_leader = PureExpr::Binary {
                                op: PureBinaryOp::LogicalAnd,
                                lhs: Box::new(g_pos),
                                rhs: Box::new(leader_eq),
                                dtype: DType::Bool,
                            };
                            let b_then_wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::StraightLine, true);
                            let mut b_then_block = self.builder.new_block(b_then_wd);
                            let b_else_wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::StraightLine, true);
                            let b_else_block = self.builder.new_block(b_else_wd);

                            let group_n = PureExpr::Binary {
                                op: PureBinaryOp::Mul,
                                lhs: Box::new(group_e),
                                rhs: Box::new(n_pure),
                                dtype: DType::I32,
                            };
                            let b_base = PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(nh_p_pure),
                                rhs: Box::new(group_n),
                                dtype: DType::I32,
                            };
                            let tn_wd = self
                                .builder
                                .add_work_domain(WorkDomainKind::SequentialCarry, true);
                            let tn_ax = self.builder.fresh_axis();
                            let mut tn_body = self.builder.new_block(tn_wd);
                            let b_ld = self.builder.fresh_val();
                            self.builder.push_scoped(&mut tn_body, |scope| Statement::Load {
                                scope,
                                dst: b_ld,
                                tensor: b_buf,
                                indices: vec![PureExpr::Axis(prep_ax), PureExpr::Axis(tn_ax)],
                                dtype: DType::F32,
                                component: None,
                            });
                            let b_off = PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(b_base),
                                rhs: Box::new(PureExpr::Axis(tn_ax)),
                                dtype: DType::I32,
                            };
                            self.builder
                                .push_scoped(&mut tn_body, |scope| Statement::Store {
                                    scope,
                                    tensor: tape_tid,
                                    indices: vec![dst_e, tape_idx, b_off],
                                    value: PureExpr::Val(b_ld),
                                });
                            self.builder.push_stmt(
                                &mut b_then_block,
                                Statement::SeqFor {
                                    domain: tn_wd,
                                    axes: vec![IterationDomain::Range {
                                        axis: tn_ax,
                                        start: SymExpr::Const(0),
                                        end: n_sym.clone(),
                                        step: SymExpr::Const(1),
                                    }],
                                    body: tn_body,
                                },
                            );
                            self.builder.push_stmt(
                                &mut then_block,
                                Statement::If {
                                    cond: is_group_leader,
                                    then_block: b_then_block,
                                    else_block: b_else_block,
                                    joins: Vec::new(),
                                },
                            );

                            self.builder.push_stmt(
                                &mut prep_body,
                                Statement::If {
                                    cond: in_bounds,
                                    then_block,
                                    else_block,
                                    joins: Vec::new(),
                                },
                            );
                        }
                    }
                }
            }

            self.axes = prev_axes;
            self.enclosing_par_axes = prev_par;
            self.scalars = prev_scalars;
            self.tensors = prev_tensors;
            self.view_slices = prev_views;
            self.builder.push_stmt(
                out,
                Statement::SeqFor {
                    domain: prep_wd,
                    axes: vec![prep_dom],
                    body: prep_body,
                },
            );
            (d_buf, u_buf, b_buf, c_buf, has_skip)
        };

        // 5. Emit `Statement::Scan` with `RecurrenceLaw::DiagonalAffine`.
        let prev_axes = self.axes.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let (scan_dom, scan_ax) = lower_domain_once(self, iter_pat, out)?;
        self.axes = prev_axes;
        self.enclosing_par_axes = prev_par;

        let mut tape_outputs = Vec::new();
        if let Some(sq) = seq_tid {
            tape_outputs.push(TapeOutputDesc {
                tensor: sq,
                indices: vec![PureExpr::Axis(scan_ax)],
                dtype: DType::F32,
                precision_target: None,
            });
        }

        let scan_wd = self
            .builder
            .add_work_domain(WorkDomainKind::SequentialCarry, false);
        self.builder.push_stmt(
            out,
            Statement::Scan {
                domain: scan_wd,
                iter_domain: scan_dom,
                law: RecurrenceLaw::DiagonalAffine {
                    state_dim: n_sym,
                    channel_dim: p_sym.clone(),
                    state_dtype: DType::F32,
                    decay: d_tid,
                    input_proj: b_tid,
                    output_proj: c_tid,
                    input: u_tid,
                },
                segment_reset: None,
                state_in: vec![RegionValue::Tensor(init_tid)],
                state_out: vec![RegionParam::Tensor(st_tid)],
                tape_outputs,
                checkpoints: Vec::new(),
                exact_floor: exact,
                state_precision_target: None,
            },
        );

        // 6. Add the authored skip connection `skip * x_vec` to `seq_out[row, p]`.
        if has_skip {
            if let Some(sq) = seq_tid {
                let prev_axes = self.axes.clone();
                let prev_par = self.enclosing_par_axes.clone();
                let (post_dom, post_ax) = lower_domain_once(self, iter_pat, out)?;
                self.axes = prev_axes;
                self.enclosing_par_axes = prev_par;

                let post_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                let mut post_body = self.builder.new_block(post_wd);
                let p_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                let p_ax = self.builder.fresh_axis();
                let mut p_body = self.builder.new_block(p_wd);
                let y_v = self.builder.fresh_val();
                self.builder.push_scoped(&mut p_body, |scope| Statement::Load {
                    scope,
                    dst: y_v,
                    tensor: sq,
                    indices: vec![PureExpr::Axis(post_ax), PureExpr::Axis(p_ax)],
                    dtype: DType::F32,
                    component: None,
                });
                let sx_v = self.builder.fresh_val();
                self.builder.push_scoped(&mut p_body, |scope| Statement::Load {
                    scope,
                    dst: sx_v,
                    tensor: pool.skip_x_buf,
                    indices: vec![PureExpr::Axis(post_ax), PureExpr::Axis(p_ax)],
                    dtype: DType::F32,
                    component: None,
                });
                let sum_e = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(y_v)),
                    rhs: Box::new(PureExpr::Val(sx_v)),
                    dtype: DType::F32,
                };
                self.builder.push_scoped(&mut p_body, |scope| Statement::Store {
                    scope,
                    tensor: sq,
                    indices: vec![PureExpr::Axis(post_ax), PureExpr::Axis(p_ax)],
                    value: sum_e,
                });
                self.builder.push_stmt(
                    &mut post_body,
                    Statement::SeqFor {
                        domain: p_wd,
                        axes: vec![IterationDomain::Range {
                            axis: p_ax,
                            start: SymExpr::Const(0),
                            end: p_sym,
                            step: SymExpr::Const(1),
                        }],
                        body: p_body,
                    },
                );
                self.builder.push_stmt(
                    out,
                    Statement::SeqFor {
                        domain: post_wd,
                        axes: vec![post_dom],
                        body: post_body,
                    },
                );
            }
        }

        Ok(())
    }

    /// Unsuffixed integers take their type from the concrete operand on either
    /// side. Loop indices and dimensions are nonnegative in source, even though
    /// axes and dimension parameters use signed slots in the computation IR.
    /// Resolve these operands before constructing the operation for all consumers.
    fn binary_operands(
        &self,
        lhs: &Expr,
        left: (PureExpr, DType),
        rhs: &Expr,
        right: (PureExpr, DType),
    ) -> Result<(PureExpr, PureExpr, DType, DType), LiftError> {
        use seismic_lang::program::lexer::IntSuffix;
        // An entry dimension occupies its scalar ABI slot as well as binding
        // a shape symbol. A local shadowing that name has a different value.
        let is_dimension = |source: &Expr| {
            let ExprKind::Ident(name) = &source.kind else { return false };
            match (self.dims.get(name), self.scalars.get(name)) {
                (Some(SymExpr::Param(id)), Some((bound, _))) => id == bound,
                (Some(_), None) => true,
                _ => false,
            }
        };
        let contextual = |source: &Expr, (value, dtype): (PureExpr, DType), peer: DType| -> Result<_, LiftError> {
            if let ExprKind::IntLit(n, IntSuffix::None) = source.kind {
                let scalar = match peer {
                    DType::U32 => ReferenceScalar::U32(u32::try_from(n).map_err(|_| {
                        LiftError::UnsupportedExpr {
                            context: "u32 operand".into(),
                            kind: format!("integer literal {n} out of range"),
                        }
                    })?),
                    DType::U64 => ReferenceScalar::U64(n),
                    _ => return Ok((value, dtype)),
                };
                return Ok((PureExpr::Const(scalar), peer));
            }
            if dtype == DType::I32
                && matches!(peer, DType::U32 | DType::U64)
                && (matches!(value, PureExpr::Axis(_)) || is_dimension(source))
            {
                // Recover the unsigned index before widening. An i32-to-u64
                // cast would sign-extend an index with its high bit set.
                let index = cast_pure_if_needed(value, dtype, DType::U32);
                return Ok((cast_pure_if_needed(index, DType::U32, peer), peer));
            }
            Ok((value, dtype))
        };
        let (left, dtype) = contextual(lhs, left, right.1)?;
        let (right, right_dtype) = contextual(rhs, right, dtype)?;
        Ok((left, right, dtype, right_dtype))
    }

    fn lift_expr(
        &mut self,
        expr: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        self.at_source(expr.span, |this| this.lift_expr_inner(expr, out))
    }

    // Refinements can fail after their operand was lowered. Restore the
    // enclosing operation's site even when an inlined helper was visited.
    fn at_source<T>(&mut self, span: seismic_lang::Span, lower: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.source_span, span);
        let value = lower(self);
        self.source_span = outer;
        value
    }

    fn lift_expr_inner(
        &mut self,
        expr: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        match &expr.kind {
            ExprKind::IntLit(n, suffix) => {
                let value = seismic_lang::program::integer_literal(*n, suffix, None, expr.span)
                    .map_err(|err| LiftError::UnsupportedExpr {
                        context: "integer literal".into(),
                        kind: err.to_string(),
                    })?;
                Ok((PureExpr::Const(value), value.dtype()))
            }
            ExprKind::Unary { op: UnaryOp::Neg, expr: inner }
                if seismic_lang::program::signed_minimum(inner) =>
            {
                Ok((PureExpr::Const(ReferenceScalar::I32(i32::MIN)), DType::I32))
            }
            ExprKind::FloatLit(s, _) => {
                let f = s.parse::<f32>().map_err(|_| LiftError::UnsupportedExpr {
                    context: "FloatLit".into(),
                    kind: s.clone(),
                })?;
                Ok((PureExpr::Const(ReferenceScalar::F32(f.to_bits())), DType::F32))
            }
            ExprKind::BoolLit(b) => Ok((PureExpr::Const(ReferenceScalar::Bool(*b)), DType::Bool)),
            ExprKind::Inf => Ok((
                PureExpr::Const(ReferenceScalar::F32(f32::INFINITY.to_bits())),
                DType::F32,
            )),
            ExprKind::Ident(name) => {
                if name == "None" {
                    return Ok((
                        PureExpr::Const(crate::compute::interp::absent_index_sentinel(DType::U32)),
                        DType::U32,
                    ));
                }
                if let Some(&ax) = self.axes.get(name) {
                    let index = offset_index(self.contract_offsets.get(&ax).cloned(), PureExpr::Axis(ax));
                    return Ok((index, DType::I32));
                }
                if let Some(&(val, dt)) = self.scalars.get(name) {
                    return Ok((PureExpr::Val(val), dt));
                }
                if let Some(se) = self.dims.get(name).cloned() {
                    return Ok((self.emit_sym_as_pure(&se, out)?, DType::I32));
                }
                if let Some(cval) = self.consts.get(name) {
                    return Ok(match cval {
                        ConstValue::Bool(b) => {
                            (PureExpr::Const(ReferenceScalar::Bool(*b)), DType::Bool)
                        }
                        ConstValue::U32(v) => {
                            (PureExpr::Const(ReferenceScalar::U32(*v)), DType::U32)
                        }
                        ConstValue::U64(v) => {
                            (PureExpr::Const(ReferenceScalar::U64(*v)), DType::U64)
                        }
                        ConstValue::I32(v) => {
                            (PureExpr::Const(ReferenceScalar::I32(*v)), DType::I32)
                        }
                        ConstValue::F32Bits(bits) => (
                            PureExpr::Const(ReferenceScalar::F32(*bits)),
                            DType::F32,
                        ),
                        ConstValue::EnumVariant { ordinal, .. } => (
                            PureExpr::Const(ReferenceScalar::U32(*ordinal)),
                            DType::U32,
                        ),
                    });
                }
                // Returning a live linear lease (e.g. `Ready(r) => Some(r)` in `routed_round`).
                if let Some(&(lid, _)) = self.leases.get(name) {
                    self.builder.add_lease_return(lid);
                    return Ok((PureExpr::Const(ReferenceScalar::U32(lid.0)), DType::U32));
                }
                if self.view_slices.contains_key(name)
                    || self.tensors.contains_key(name)
                    || self.tuples.contains_key(name)
                {
                    return Err(LiftError::UnsupportedExpr {
                        context: "aggregate used in scalar position".into(),
                        kind: name.clone(),
                    });
                }
                Err(LiftError::UnboundIdent(name.clone()))
            }
            ExprKind::Path(segments) => {
                let full = segments.join("::");
                if let Some(cval) = self.consts.get(&full) {
                    return Ok(match cval {
                        ConstValue::Bool(b) => {
                            (PureExpr::Const(ReferenceScalar::Bool(*b)), DType::Bool)
                        }
                        ConstValue::U32(v) => {
                            (PureExpr::Const(ReferenceScalar::U32(*v)), DType::U32)
                        }
                        ConstValue::U64(v) => {
                            (PureExpr::Const(ReferenceScalar::U64(*v)), DType::U64)
                        }
                        ConstValue::I32(v) => {
                            (PureExpr::Const(ReferenceScalar::I32(*v)), DType::I32)
                        }
                        ConstValue::F32Bits(bits) => (
                            PureExpr::Const(ReferenceScalar::F32(*bits)),
                            DType::F32,
                        ),
                        ConstValue::EnumVariant { ordinal, .. } => (
                            PureExpr::Const(ReferenceScalar::U32(*ordinal)),
                            DType::U32,
                        ),
                    });
                }
                if let Some(tag) = resolve_enum_variant_tag(segments, self.module_enums) {
                    return Ok((PureExpr::Const(ReferenceScalar::U32(tag)), DType::U32));
                }
                Err(LiftError::UnboundIdent(full))
            }
            ExprKind::Unary { op, expr: inner } => {
                let (e, dt) = self.lift_expr(inner, out)?;
                let uop = match op {
                    UnaryOp::Neg => LangUnaryOp::Neg,
                    UnaryOp::Not => LangUnaryOp::Not,
                    UnaryOp::RefMut => return Ok((e, dt)),
                };
                Ok((
                    PureExpr::Unary {
                        op: uop,
                        arg: Box::new(e),
                        dtype: dt,
                    },
                    dt,
                ))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let left = self.lift_expr(lhs, out)?;
                let right = self.lift_expr(rhs, out)?;
                let (l, r, ldt, rdt) = self.binary_operands(lhs, left, rhs, right)?;
                if matches!(op, BinaryOp::Div | BinaryOp::Rem) {
                    let r = if ldt.is_int() && rdt.is_int() {
                        cast_pure_if_needed(r, rdt, ldt)
                    } else {
                        r
                    };
                    let value = self.div_rem(l, r, ldt, matches!(op, BinaryOp::Rem), out);
                    return Ok((value, ldt));
                }
                if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
                    self.check_shift(ldt, &r, rdt, out);
                }
                let (bop, out_dt) = match op {
                    BinaryOp::Add => (PureBinaryOp::Add, ldt),
                    BinaryOp::Sub => (PureBinaryOp::Sub, ldt),
                    BinaryOp::Mul => (PureBinaryOp::Mul, ldt),
                    BinaryOp::BitAnd => (PureBinaryOp::BitAnd, ldt),
                    BinaryOp::BitOr => (PureBinaryOp::BitOr, ldt),
                    BinaryOp::BitXor => (PureBinaryOp::BitXor, ldt),
                    BinaryOp::Shl => (PureBinaryOp::Shl, ldt),
                    BinaryOp::Shr => (PureBinaryOp::Shr, ldt),
                    BinaryOp::Eq => (PureBinaryOp::Eq, DType::Bool),
                    BinaryOp::Ne => (PureBinaryOp::Ne, DType::Bool),
                    BinaryOp::Lt => (PureBinaryOp::Lt, DType::Bool),
                    BinaryOp::Le => (PureBinaryOp::Le, DType::Bool),
                    BinaryOp::Gt => (PureBinaryOp::Gt, DType::Bool),
                    BinaryOp::Ge => (PureBinaryOp::Ge, DType::Bool),
                    BinaryOp::And => (PureBinaryOp::LogicalAnd, DType::Bool),
                    BinaryOp::Or => (PureBinaryOp::LogicalOr, DType::Bool),
                    BinaryOp::Div | BinaryOp::Rem => unreachable!(),
                };
                Ok((
                    PureExpr::Binary {
                        op: bop,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                        dtype: out_dt,
                    },
                    out_dt,
                ))
            }
            ExprKind::Index { receiver, indices } => {
                let tname = root_ident_of(receiver).ok_or_else(|| {
                    LiftError::UnknownTensor("Index receiver is not a tensor".into())
                })?;
                let (tid, mut idx_exprs, mut start_offset) =
                    if let Some(slice) = self.view_slices.get(&tname).cloned() {
                        (slice.tid, slice.prefix, slice.start_offset)
                    } else if let Some(&tid) = self.tensors.get(&tname) {
                        (tid, Vec::with_capacity(indices.len()), None)
                    } else if let Some(&(val_id, dt)) = self.scalars.get(&tname) {
                        // Indexing into a scalar/vector local (e.g. `y_a[c]`, `members[m]`, `k_vec[c]`).
                        for ia in indices {
                            match ia {
                                IndexArg::Expr(e) => {
                                    let _ = self.lift_expr(e, out)?;
                                }
                                IndexArg::RangeSlice(a, b) => {
                                    let _ = self.lift_expr(a, out)?;
                                    let _ = self.lift_expr(b, out)?;
                                }
                                IndexArg::FullSlice => {}
                            }
                        }
                        return Ok((PureExpr::Val(val_id), dt));
                    } else {
                        return Err(LiftError::UnknownTensor(tname));
                    };
                for ia in indices {
                    let raw_idx = match ia {
                        IndexArg::Expr(e) => self.lift_expr(e, out)?.0,
                        IndexArg::FullSlice => PureExpr::Const(ReferenceScalar::U32(0)),
                        IndexArg::RangeSlice(start, _) => self.lift_expr(start, out)?.0,
                    };
                    idx_exprs.push(offset_index(start_offset.take(), raw_idx));
                }
                if let Some(kv_meta) = self.tensor_kv_multi_plane.get(&tid).cloned() {
                    return Ok(self.emit_kv_multi_plane_load(tid, &kv_meta, &idx_exprs, out));
                }
                let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
                let dst = self.builder.fresh_val();
                self.builder.push_scoped(out, |scope| Statement::Load {
                    scope,
                    dst,
                    tensor: tid,
                    indices: idx_exprs,
                    dtype: dt,
                    component: None,
                });
                self.loaded_value(tid, dst, dt, out)?;
                Ok((PureExpr::Val(dst), dt))
            }
            ExprKind::Field { receiver, field } => {
                // `top[r].value` / `top[r].index` from `reduce(TopK<K, ...>)`:
                // route `.value` to the value scratch tensor and `.index` to the index scratch tensor.
                if let ExprKind::Index {
                    receiver: idx_base,
                    indices,
                } = &receiver.kind
                {
                    if let ExprKind::Ident(bname) = &idx_base.kind {
                        if let Some(&(val_tid, idx_tid)) = self.topk_tensors.get(bname) {
                            let tid = match field.as_str() {
                                "index" => Some(idx_tid),
                                "value" => Some(val_tid),
                                _ => None,
                            };
                            if let Some(tid) = tid {
                                let mut idx_exprs = Vec::with_capacity(indices.len());
                                for ia in indices {
                                    if let IndexArg::Expr(e) = ia {
                                        let (ie, _) = self.lift_expr(e, out)?;
                                        idx_exprs.push(ie);
                                    }
                                }
                                let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
                                let dst = self.builder.fresh_val();
                                self.builder.push_scoped(out, |scope| Statement::Load {
                                    scope,
                                    dst,
                                    tensor: tid,
                                    indices: idx_exprs,
                                    dtype: dt,
                                    component: None,
                                });
                                self.loaded_value(tid, dst, dt, out)?;
                                return Ok((PureExpr::Val(dst), dt));
                            }
                        }
                    }
                }
                // Support tuple field access (`t.0`, `t.1`) and known struct/view projections.
                if let ExprKind::Ident(rname) = &receiver.kind {
                    if let Some(elems) = self.tuples.get(rname) {
                        if let Ok(idx) = field.parse::<usize>() {
                            if let Some(RegionValue::Scalar(expr, dtype)) = elems.get(idx) {
                                return Ok((expr.clone(), *dtype));
                            }
                        }
                    }
                }
                // `r.view().field_name` -> resolve field as a ready-view tensor if present.
                if let Some(&tid) = self.tensors.get(field) {
                    let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
                    let dst = self.builder.fresh_val();
                    self.builder.push_scoped(out, |scope| Statement::Load {
                        scope,
                        dst,
                        tensor: tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        dtype: dt,
                        component: None,
                    });
                    return Ok((PureExpr::Val(dst), dt));
                }
                let (e, dt) = self.lift_expr(receiver, out)?;
                if dt == DType::U64 && matches!(field.as_str(), "start" | "end") {
                    let [start, end] = range::bounds(e);
                    return Ok((if field == "start" { start } else { end }, DType::U32));
                }
                Ok((e, dt))
            }
            ExprKind::Call {
                callee,
                type_args,
                args,
            } => self.lift_call(callee, type_args, args, out),
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => self.lift_method_call(receiver, method, args, out),
            ExprKind::Block(b) => Ok(self
                .lift_block_into(b, out)?
                .unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32))),
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => self.lift_if(cond, then_branch, else_branch.as_deref(), out),
            ExprKind::IfLet {
                pat,
                scrutinee,
                then_branch,
                else_branch,
            } => self.lift_if_let(pat, scrutinee, then_branch, else_branch.as_deref(), out),
            ExprKind::Match { scrutinee, arms } => self.lift_match(scrutinee, arms, out),
            ExprKind::ParFor { pat, domain, body } => {
                let wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::Parallel, true);
                let prev_axes = self.axes.clone();
                let prev_par = self.enclosing_par_axes.clone();
                let prev_pool = self.rank1_scan_pool.take();
                let prev_ssm_pool = self.diagonal_ssm_scan_pool.take();
                let iter_axes = self.lower_loop_axes(pat, domain, out)?;
                let mut child = self.builder.new_block(wd);
                self.lift_block_into(body, &mut child)?;
                self.axes = prev_axes;
                self.enclosing_par_axes = prev_par;
                self.rank1_scan_pool = prev_pool;
                self.diagonal_ssm_scan_pool = prev_ssm_pool;
                self.builder.push_stmt(
                    out,
                    Statement::ParFor {
                        domain: wd,
                        axes: iter_axes,
                        body: child,
                    },
                );
                Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32))
            }
            ExprKind::Reduce {
                law,
                prune,
                pat,
                domain,
                body,
            } => {
                let dummy_pat = Pat::Wildcard(expr.span);
                let (v, dt) = self.lift_reduce(
                    law,
                    prune.as_ref(),
                    pat,
                    domain,
                    body,
                    &dummy_pat,
                    None,
                    false,
                    out,
                )?;
                Ok((PureExpr::Val(v), dt))
            }
            ExprKind::Contract {
                pat,
                domain,
                lhs,
                rhs,
            } => {
                let (v, dt) = self.lift_contract(pat, domain, lhs, rhs, None, false, out)?;
                Ok((PureExpr::Val(v), dt))
            }
            ExprKind::Scan {
                recurrence,
                init,
                pat,
                domain,
                body,
            } => {
                let dummy_pat = Pat::Wildcard(expr.span);
                self.lift_scan(recurrence, init, pat, domain, body, &dummy_pat, None, false, out)?;
                Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32))
            }
            ExprKind::Tuple(elems) => {
                if elems.is_empty() {
                    return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
                }
                let mut lifted = Vec::with_capacity(elems.len());
                for e in elems {
                    lifted.push(self.lift_expr(e, out)?);
                }
                Ok(lifted.remove(0))
            }
            ExprKind::Range { start, end } => self.lift_range(start, end, out),
            ExprKind::StructLit { name, fields } => {
                let mut first = None;
                for (_, val_opt) in fields {
                    if let Some(ve) = val_opt {
                        let lifted = self.lift_expr(ve, out)?;
                        if first.is_none() {
                            first = Some(lifted);
                        }
                    }
                }
                first.ok_or_else(|| LiftError::UnsupportedExpr {
                    context: "StructLit".into(),
                    kind: name.clone(),
                })
            }
            ExprKind::StreamFor { .. } => Err(LiftError::UnsupportedExpr {
                context: "StreamFor in value position".into(),
                kind: "StreamFor must be bound by `let outcome = stream for ...`".into(),
            }),
        }
    }

    fn lift_call(
        &mut self,
        callee: &Expr,
        type_args: &[GenericArgAst],
        args: &[Expr],
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        let fname = match &callee.kind {
            ExprKind::Ident(n) => n.as_str(),
            ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
            other => {
                return Err(LiftError::UnsupportedCall {
                    callee: format!("{other:?}"),
                });
            }
        };

        // Enum variant tuple constructors (`Enum::Variant(x, ...)`), e.g. `ExpertSlot::Bank(s)`.
        if let ExprKind::Path(segs) = &callee.kind {
            if segs.len() >= 2 {
                let mut first = None;
                for a in args {
                    let v = self.lift_expr(a, out)?;
                    if first.is_none() {
                        first = Some(v);
                    }
                }
                if let Some(base) = index_variant_base(segs, self.module_enums) {
                    let (value, dt) = first.ok_or_else(|| LiftError::UnsupportedExpr {
                        context: "index variant".into(),
                        kind: "missing index".into(),
                    })?;
                    return Ok((index_variant_value(base, value, dt), DType::I32));
                }
                return Ok(first.unwrap_or((
                    PureExpr::Const(ReferenceScalar::U32(0)),
                    DType::U32,
                )));
            }
        }

        // `Some(x)` -> unwrap inner value (preserves `Some(ring.signal(...))` side effect!)
        if fname == "Some" && args.len() == 1 {
            let (payload, dt) = self.lift_expr(&args[0], out)?;
            if dt.is_int() {
                if self.refinements.index_bound(&payload).is_some() {
                    return Ok((payload, dt));
                }
                let word = self.checked_word(payload, dt, true, out)?;
                return Ok((word, DType::U32));
            }
            return Ok((payload, dt));
        }

        // A view's representation fixes the activation recipe, including
        // when the view arrived through a slice or an inlined helper.
        if let ("operands", [weight]) = (fname, args) {
            let Some((tid, _)) = self.try_resolve_view_slice(weight, out)? else {
                return Err(LiftError::UnsupportedExpr {
                    context: "operands requires a tensor view".into(),
                    kind: format!("{:?}", weight.kind),
                });
            };
            let repr = self.tensor_reprs.get(&tid).ok_or_else(|| {
                LiftError::UnknownTensor(format!("missing representation for {tid:?}"))
            })?;
            let recipe = registry::representation_info(*repr).operands.code();
            let code = i32::try_from(recipe).expect("operand recipe code must fit i32");
            return Ok((PureExpr::Const(ReferenceScalar::I32(code)), DType::I32));
        }

        // User-defined helper functions declared in the same module: inline the actual body
        // with full lexical hygiene, staged parameter binding, and recursion rejection.
        if let Some(fn_decl) = self.module_fn_decls.get(fname).cloned() {
            return self.inline_module_fn(fname, &fn_decl, type_args, args, out, |this, tail, out| {
                match tail {
                    Some(expr) => {
                        let (value, dt) = this.lift_scope_result(expr, out)?;
                        if let Some(seismic_lang::program::ast::ReturnSpec::Single { ty, .. }) = &fn_decl.return_spec {
                            if let Some(r) = this.refinement(ty)? {
                                let checked = this.refine(&r, value, dt, out)?;
                                let id = this.emit_let(checked, r.storage(), out);
                                let dt = r.storage();
                                this.refinements.scalars.insert(id, r);
                                return Ok((PureExpr::Val(id), dt));
                            }
                        }
                        Ok((value, dt))
                    },
                    None if fn_decl.return_spec.is_none() => {
                        Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32))
                    }
                    None => Err(LiftError::UnsupportedCall {
                        callee: format!("{fname} missing result"),
                    }),
                }
            });
        }

        // Semantic scalar/repr casts (`f32(x)`, `f16(x)`, `A(x)`, `u32(x)`).
        if args.len() == 1 {
            if let Some(dt) = DType::from_name(fname) {
                let (arg_e, from_dt) = self.lift_expr(&args[0], out)?;
                return Ok((
                    PureExpr::Cast {
                        arg: Box::new(arg_e),
                        from: from_dt,
                        to: dt,
                    },
                    dt,
                ));
            }
            if let Some(&repr) = self.reprs.get(fname) {
                let to = registry::representation_info(repr).decoded;
                let (arg_e, _) = self.lift_expr(&args[0], out)?;
                return Ok((
                    PureExpr::RoundTo {
                        arg: Box::new(arg_e),
                        repr,
                        dtype: to,
                    },
                    to,
                ));
            }
        }

        // Direct `PureMathOp` builtins.
        if let Some(math_op) = match fname {
            "abs" => Some(PureMathOp::Abs),
            "min" => Some(PureMathOp::Min),
            "max" => Some(PureMathOp::Max),
            "sqrt" => Some(PureMathOp::Sqrt),
            "rsqrt" => Some(PureMathOp::Rsqrt),
            "exp" => Some(PureMathOp::Exp),
            "exp2" => Some(PureMathOp::Exp2),
            "log" => Some(PureMathOp::Log),
            "sin" => Some(PureMathOp::Sin),
            "cos" => Some(PureMathOp::Cos),
            "tanh" => Some(PureMathOp::Tanh),
            "rint" | "round" => Some(PureMathOp::Rint),
            _ => None,
        } {
            let mut lifted_args = Vec::with_capacity(args.len());
            let mut dt = DType::F32;
            for (i, a) in args.iter().enumerate() {
                let (ae, adt) = self.lift_expr(a, out)?;
                if i == 0 {
                    dt = adt;
                }
                lifted_args.push(ae);
            }
            return Ok((
                PureExpr::Math {
                    op: math_op,
                    args: lifted_args,
                    dtype: dt,
                },
                dt,
            ));
        }

        // Composite pure math intrinsics lowered to exact `PureExpr` primitives.
        match fname {
            "clamp" if args.len() == 3 => {
                let (x, dt) = self.lift_expr(&args[0], out)?;
                let (lo, _) = self.lift_expr(&args[1], out)?;
                let (hi, _) = self.lift_expr(&args[2], out)?;
                let clamped_lo = PureExpr::Math {
                    op: PureMathOp::Max,
                    args: vec![x, lo],
                    dtype: dt,
                };
                return Ok((
                    PureExpr::Math {
                        op: PureMathOp::Min,
                        args: vec![clamped_lo, hi],
                        dtype: dt,
                    },
                    dt,
                ));
            }
            "fma" if args.len() == 3 => {
                let (a, dt) = self.lift_expr(&args[0], out)?;
                let (b, _) = self.lift_expr(&args[1], out)?;
                let (c, _) = self.lift_expr(&args[2], out)?;
                return Ok((
                    PureExpr::Fma {
                        a: Box::new(a),
                        b: Box::new(b),
                        c: Box::new(c),
                        dtype: dt,
                    },
                    dt,
                ));
            }
            "silu" | "silu_f32" if args.len() == 1 => {
                let (x, _) = self.lift_expr(&args[0], out)?;
                let x = self.ensure_f32(x, DType::F32);
                let neg_x = PureExpr::Unary {
                    op: LangUnaryOp::Neg,
                    arg: Box::new(x.clone()),
                    dtype: DType::F32,
                };
                let exp_neg = PureExpr::Math {
                    op: PureMathOp::Exp,
                    args: vec![neg_x],
                    dtype: DType::F32,
                };
                let denom = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                    rhs: Box::new(exp_neg),
                    dtype: DType::F32,
                };
                let dst = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    Statement::DivRem {
                        dst,
                        is_rem: false,
                        lhs: x,
                        rhs: denom,
                        dtype: DType::F32,
                    },
                );
                return Ok((PureExpr::Val(dst), DType::F32));
            }
            "sigmoid" | "sigmoid_f32" if args.len() == 1 => {
                let (x, _) = self.lift_expr(&args[0], out)?;
                let neg_x = PureExpr::Unary {
                    op: LangUnaryOp::Neg,
                    arg: Box::new(x),
                    dtype: DType::F32,
                };
                let exp_neg = PureExpr::Math {
                    op: PureMathOp::Exp,
                    args: vec![neg_x],
                    dtype: DType::F32,
                };
                let denom = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                    rhs: Box::new(exp_neg),
                    dtype: DType::F32,
                };
                let dst = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    Statement::DivRem {
                        dst,
                        is_rem: false,
                        lhs: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                        rhs: denom,
                        dtype: DType::F32,
                    },
                );
                return Ok((PureExpr::Val(dst), DType::F32));
            }
            "gelu" | "gelu_f32" | "gelu_tanh_f32" if args.len() == 1 => {
                // Standard tanh approximation: 0.5 * x * (1 + tanh(0.79788456 * (x + 0.044715 * x^3)))
                let (x, _) = self.lift_expr(&args[0], out)?;
                let x2 = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(x.clone()),
                    rhs: Box::new(x.clone()),
                    dtype: DType::F32,
                };
                let x3 = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(x2),
                    rhs: Box::new(x.clone()),
                    dtype: DType::F32,
                };
                let inner = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(x.clone()),
                    rhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                            0.044_715f32.to_bits(),
                        ))),
                        rhs: Box::new(x3),
                        dtype: DType::F32,
                    }),
                    dtype: DType::F32,
                };
                let scaled = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                        0.797_884_56f32.to_bits(),
                    ))),
                    rhs: Box::new(inner),
                    dtype: DType::F32,
                };
                let th = PureExpr::Math {
                    op: PureMathOp::Tanh,
                    args: vec![scaled],
                    dtype: DType::F32,
                };
                let one_plus = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                    rhs: Box::new(th),
                    dtype: DType::F32,
                };
                let half_x = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(0.5f32.to_bits()))),
                    rhs: Box::new(x),
                    dtype: DType::F32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(half_x),
                        rhs: Box::new(one_plus),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "softplus" | "softplus_f32" if args.len() == 1 => {
                // Numerically stable softplus: max(x, 0) + log(1 + exp(-abs(x)))
                let (x, dt) = self.lift_expr(&args[0], out)?;
                let xf = self.ensure_f32(x, dt);
                return Ok((Self::build_softplus_f32(xf), DType::F32));
            }
            "sqrt_softplus" if args.len() == 1 => {
                let (x, dt) = self.lift_expr(&args[0], out)?;
                let xf = self.ensure_f32(x, dt);
                let sp = Self::build_softplus_f32(xf);
                return Ok((
                    PureExpr::Math {
                        op: PureMathOp::Sqrt,
                        args: vec![sp],
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "rope_cos" | "rope_sin" if (2..=4).contains(&args.len()) => {
                let (pos_e, pos_dt) = self.lift_expr(&args[0], out)?;
                let pos = self.ensure_f32(pos_e, pos_dt);
                let angle = if args.len() == 2 {
                    let (freq_e, freq_dt) = self.lift_expr(&args[1], out)?;
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(pos),
                        rhs: Box::new(self.ensure_f32(freq_e, freq_dt)),
                        dtype: DType::F32,
                    }
                } else {
                    let (pair_e, pair_dt) = self.lift_expr(&args[1], out)?;
                    let (dim_e, dim_dt) = self.lift_expr(&args[2], out)?;
                    let theta = if args.len() == 4 {
                        let (th_e, th_dt) = self.lift_expr(&args[3], out)?;
                        self.ensure_f32(th_e, th_dt)
                    } else {
                        PureExpr::Const(ReferenceScalar::F32(10000.0f32.to_bits()))
                    };
                    let two_pair = PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Const(ReferenceScalar::F32((-2.0f32).to_bits()))),
                        rhs: Box::new(self.ensure_f32(pair_e, pair_dt)),
                        dtype: DType::F32,
                    };
                    let frac = self.builder.fresh_val();
                    self.builder.push_stmt(
                        out,
                        Statement::DivRem {
                            dst: frac,
                            is_rem: false,
                            lhs: two_pair,
                            rhs: self.ensure_f32(dim_e, dim_dt),
                            dtype: DType::F32,
                        },
                    );
                    let log_theta = PureExpr::Math {
                        op: PureMathOp::Log,
                        args: vec![theta],
                        dtype: DType::F32,
                    };
                    let freq = PureExpr::Math {
                        op: PureMathOp::Exp,
                        args: vec![PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(frac)),
                            rhs: Box::new(log_theta),
                            dtype: DType::F32,
                        }],
                        dtype: DType::F32,
                    };
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(pos),
                        rhs: Box::new(freq),
                        dtype: DType::F32,
                    }
                };
                let op = if fname == "rope_cos" {
                    PureMathOp::Cos
                } else {
                    PureMathOp::Sin
                };
                return Ok((
                    PureExpr::Math {
                        op,
                        args: vec![angle],
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "alibi_slope" if args.len() == 2 => {
                // exp2(-8.0 * f32(head + 1) / f32(num_heads))
                let (h_e, h_dt) = self.lift_expr(&args[0], out)?;
                let (n_e, n_dt) = self.lift_expr(&args[1], out)?;
                let h_plus_1 = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(self.ensure_f32(h_e, h_dt)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                    dtype: DType::F32,
                };
                let num = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Const(ReferenceScalar::F32((-8.0f32).to_bits()))),
                    rhs: Box::new(h_plus_1),
                    dtype: DType::F32,
                };
                let exp_arg = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    Statement::DivRem {
                        dst: exp_arg,
                        is_rem: false,
                        lhs: num,
                        rhs: self.ensure_f32(n_e, n_dt),
                        dtype: DType::F32,
                    },
                );
                return Ok((
                    PureExpr::Math {
                        op: PureMathOp::Exp2,
                        args: vec![PureExpr::Val(exp_arg)],
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "log2" if args.len() == 1 => {
                let (x, _) = self.lift_expr(&args[0], out)?;
                let lnx = PureExpr::Math {
                    op: PureMathOp::Log,
                    args: vec![x],
                    dtype: DType::F32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(lnx),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                            std::f32::consts::LOG2_E.to_bits(),
                        ))),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "is_nan" if args.len() == 1 => {
                let (x, _) = self.lift_expr(&args[0], out)?;
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Ne,
                        lhs: Box::new(x.clone()),
                        rhs: Box::new(x),
                        dtype: DType::Bool,
                    },
                    DType::Bool,
                ));
            }
            "is_finite" if args.len() == 1 => {
                // Real IEEE-754 check: exponent bits != all-ones (false for +inf, -inf, and NaN).
                let (x, dt) = self.lift_expr(&args[0], out)?;
                let xf = self.ensure_f32(x, dt);
                let bits = PureExpr::Bitcast {
                    arg: Box::new(xf),
                    to: DType::U32,
                };
                let exp_mask = PureExpr::Const(ReferenceScalar::U32(0x7f80_0000u32));
                let exp_bits = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(bits),
                    rhs: Box::new(exp_mask.clone()),
                    dtype: DType::U32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Ne,
                        lhs: Box::new(exp_bits),
                        rhs: Box::new(exp_mask),
                        dtype: DType::Bool,
                    },
                    DType::Bool,
                ));
            }
            "is_inf" if args.len() == 1 => {
                // Real IEEE-754 check: |bits| == inf_bits (true ONLY for +inf and -inf, false for 0.0 and NaN).
                let (x, dt) = self.lift_expr(&args[0], out)?;
                let xf = self.ensure_f32(x, dt);
                let bits = PureExpr::Bitcast {
                    arg: Box::new(xf),
                    to: DType::U32,
                };
                let abs_bits = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(bits),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0x7fff_ffffu32))),
                    dtype: DType::U32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(abs_bits),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0x7f80_0000u32))),
                        dtype: DType::Bool,
                    },
                    DType::Bool,
                ));
            }
            "bitcast_u32" if args.len() == 1 => {
                let (x, _) = self.lift_expr(&args[0], out)?;
                return Ok((
                    PureExpr::Bitcast {
                        arg: Box::new(x),
                        to: DType::U32,
                    },
                    DType::U32,
                ));
            }
            "bitcast_f32" if args.len() == 1 => {
                let (x, _) = self.lift_expr(&args[0], out)?;
                return Ok((
                    PureExpr::Bitcast {
                        arg: Box::new(x),
                        to: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "popcnt" if args.len() == 1 => {
                let (x, dt) = self.lift_expr(&args[0], out)?;
                let xu = self.ensure_u32(x, dt);
                let res = self.emit_popcnt_u32(xu, out);
                return Ok((res, DType::U32));
            }
            "clz" if args.len() == 1 => {
                // Branchless SWAR 32-bit clz: smear MSB right, then 32 - popcnt(smeared).
                let (x, dt) = self.lift_expr(&args[0], out)?;
                let xu = self.ensure_u32(x, dt);
                let mut v = self.emit_let(xu, DType::U32, out);
                for shift in [1u32, 2, 4, 8, 16] {
                    let shifted = PureExpr::Binary {
                        op: PureBinaryOp::Shr,
                        lhs: Box::new(PureExpr::Val(v)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(shift))),
                        dtype: DType::U32,
                    };
                    let ored = PureExpr::Binary {
                        op: PureBinaryOp::BitOr,
                        lhs: Box::new(PureExpr::Val(v)),
                        rhs: Box::new(shifted),
                        dtype: DType::U32,
                    };
                    v = self.emit_let(ored, DType::U32, out);
                }
                let pop = self.emit_popcnt_u32(PureExpr::Val(v), out);
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Sub,
                        lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(32))),
                        rhs: Box::new(pop),
                        dtype: DType::U32,
                    },
                    DType::U32,
                ));
            }
            "ctz" if args.len() == 1 => {
                // Branchless SWAR 32-bit ctz: x == 0 ? 32 : popcnt((x - 1) & ~x)
                let (x, dt) = self.lift_expr(&args[0], out)?;
                let xu = self.ensure_u32(x, dt);
                let xv = self.emit_let(xu, DType::U32, out);
                let is_zero = PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(PureExpr::Val(xv)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                    dtype: DType::Bool,
                };
                let safe_x = self.emit_let(
                    PureExpr::Select {
                        cond: Box::new(is_zero.clone()),
                        then_val: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                        else_val: Box::new(PureExpr::Val(xv)),
                        dtype: DType::U32,
                    },
                    DType::U32,
                    out,
                );
                let minus_one = PureExpr::Binary {
                    op: PureBinaryOp::Sub,
                    lhs: Box::new(PureExpr::Val(safe_x)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                    dtype: DType::U32,
                };
                let inv_x = PureExpr::Binary {
                    op: PureBinaryOp::BitXor,
                    lhs: Box::new(PureExpr::Val(safe_x)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0xFFFF_FFFFu32))),
                    dtype: DType::U32,
                };
                let trail_mask = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(minus_one),
                    rhs: Box::new(inv_x),
                    dtype: DType::U32,
                };
                let cnt = self.emit_popcnt_u32(trail_mask, out);
                return Ok((
                    PureExpr::Select {
                        cond: Box::new(is_zero),
                        then_val: Box::new(PureExpr::Const(ReferenceScalar::U32(32))),
                        else_val: Box::new(cnt),
                        dtype: DType::U32,
                    },
                    DType::U32,
                ));
            }
            "align_up" | "ceil_div" if args.len() == 2 => {
                let (a, adt) = self.lift_expr(&args[0], out)?;
                let (b, bdt) = self.lift_expr(&args[1], out)?;
                let a = self.ensure_u32(a, adt);
                let b = self.ensure_u32(b, bdt);
                let result = self.ceil_div(a, b, fname == "align_up", out);
                return Ok((result, DType::U32));
            }
            "select_bit" if args.len() == 2 => {
                let (w, wdt) = self.lift_expr(&args[0], out)?;
                let (b, bdt) = self.lift_expr(&args[1], out)?;
                let wu = self.ensure_u32(w, wdt);
                self.check_shift(DType::U32, &b, bdt, out);
                let bu = self.ensure_u32(b, bdt);
                let bit = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Shr,
                        lhs: Box::new(wu),
                        rhs: Box::new(bu),
                        dtype: DType::U32,
                    }),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                    dtype: DType::U32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Ne,
                        lhs: Box::new(bit),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                        dtype: DType::Bool,
                    },
                    DType::Bool,
                ));
            }
            "pack_bits" if args.len() == 2 => {
                let (a, adt) = self.lift_expr(&args[0], out)?;
                let (b, bdt) = self.lift_expr(&args[1], out)?;
                let au = self.ensure_u32(a, adt);
                let bu = self.ensure_u32(b, bdt);
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::BitOr,
                        lhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Shl,
                            lhs: Box::new(au),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            dtype: DType::U32,
                        }),
                        rhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::BitAnd,
                            lhs: Box::new(bu),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            dtype: DType::U32,
                        }),
                        dtype: DType::U32,
                    },
                    DType::U32,
                ));
            }
            "philox" | "philox_u32" if !args.is_empty() => {
                let mut words = Vec::with_capacity(args.len());
                for a in args {
                    let (e, dt) = self.lift_expr(a, out)?;
                    words.push(self.ensure_u32(e, dt));
                }
                let h = self.emit_philox_hash_u32(&words, out);
                return Ok((h, DType::U32));
            }
            "gumbel" if args.len() == 1 => {
                let (u_e, u_dt) = self.lift_expr(&args[0], out)?;
                let uf = self.ensure_f32(u_e, u_dt);
                return Ok((super::prune::gumbel(uf), DType::F32));
            }
            "philox_gumbel" if !args.is_empty() => {
                enum PhiloxWordSrc {
                    DrawSlice(TensorId, Vec<PureExpr>, usize, DType),
                    Scalar(PureExpr),
                }
                let mut word_srcs = Vec::new();
                let mut use_gumbel_cond: Option<PureExpr> = None;
                for a in args {
                    if let Some((tid, mut prefix)) = self.try_resolve_view_slice(a, out)? {
                        // Match `sample_rows` draw layout: `draws[row, 0] == 1u32` enables Gumbel
                        // noise; words `draws[row, 1..=5]` are `(seed.0, seed.1, step.0, step.1, step.2)`.
                        let rank = self.tensor_extents.get(&tid).map(|v| v.len()).unwrap_or(1);
                        let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::U32);
                        while prefix.len() + 1 < rank {
                            prefix.push(PureExpr::Const(ReferenceScalar::I32(0)));
                        }
                        {
                            let mut idxs = prefix.clone();
                            if idxs.len() < rank {
                                idxs.push(PureExpr::Const(ReferenceScalar::I32(0)));
                            }
                            let flag_dst = self.builder.fresh_val();
                            self.builder.push_scoped(out, |scope| Statement::Load {
                                scope,
                                dst: flag_dst,
                                tensor: tid,
                                indices: idxs,
                                dtype: dt,
                                component: None,
                            });
                            let flag_u32 = self.ensure_u32(PureExpr::Val(flag_dst), dt);
                            use_gumbel_cond = Some(PureExpr::Binary {
                                op: PureBinaryOp::Eq,
                                lhs: Box::new(flag_u32),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                                dtype: DType::Bool,
                            });
                        }
                        word_srcs.push(PhiloxWordSrc::DrawSlice(tid, prefix, rank, dt));
                    } else if let Ok((e, dt)) = self.lift_expr(a, out) {
                        word_srcs.push(PhiloxWordSrc::Scalar(self.ensure_u32(e, dt)));
                    }
                }
                let emit_gumbel = |this: &mut Self, target: &mut ComputationBlock| -> PureExpr {
                    let mut words = Vec::new();
                    for src in &word_srcs {
                        match src {
                            PhiloxWordSrc::DrawSlice(tid, prefix, rank, dt) => {
                                for word_idx in [1i32, 2i32, 3i32, 4i32, 5i32] {
                                    let mut idxs = prefix.clone();
                                    if idxs.len() < *rank {
                                        idxs.push(PureExpr::Const(ReferenceScalar::I32(word_idx)));
                                    }
                                    let dst = this.builder.fresh_val();
                                    this.builder.push_scoped(target, |scope| Statement::Load {
                                        scope,
                                        dst,
                                        tensor: *tid,
                                        indices: idxs,
                                        dtype: *dt,
                                        component: None,
                                    });
                                    words.push(this.ensure_u32(PureExpr::Val(dst), *dt));
                                }
                            }
                            PhiloxWordSrc::Scalar(expr) => words.push(expr.clone()),
                        }
                    }
                    let h = this.emit_philox_hash_u32(&words, target);
                    this.emit_gumbel_from_u32(h, target)
                };
                if let Some(cond) = use_gumbel_cond {
                    // Guard the 10-round Philox hash + `-log(-log(u))` behind an actual
                    // control-flow `Statement::If` so greedy rows (`draws[row, 0] != 1`) skip
                    // all Philox loads and transcendental math.
                    let then_wd = self
                        .builder
                        .add_work_domain(WorkDomainKind::StraightLine, false);
                    let else_wd = self
                        .builder
                        .add_work_domain(WorkDomainKind::StraightLine, false);
                    let mut tb = self.builder.new_block(then_wd);
                    let g = emit_gumbel(self, &mut tb);
                    let eb = self.builder.new_block(else_wd);
                    let join_val = self.builder.fresh_val();
                    self.builder.push_stmt(
                        out,
                        Statement::If {
                            cond,
                            then_block: tb,
                            else_block: eb,
                            joins: vec![(
                                RegionParam::Scalar(join_val, DType::F32),
                                RegionValue::Scalar(g, DType::F32),
                                RegionValue::Scalar(
                                    PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                                    DType::F32,
                                ),
                            )],
                        },
                    );
                    return Ok((PureExpr::Val(join_val), DType::F32));
                }
                let g = emit_gumbel(self, out);
                return Ok((g, DType::F32));
            }
            "gumbel_candidate" if !args.is_empty() => {
                let (base, dt) = self.lift_expr(&args[0], out)?;
                let mut words = Vec::new();
                for a in &args[1..] {
                    if let ExprKind::Ident(n) = &a.kind {
                        if let Some(elems) = self.tuples.get(n).cloned() {
                            for elem in elems {
                                let RegionValue::Scalar(e, edt) = elem else {
                                    return Err(LiftError::UnsupportedExpr {
                                        context: "gumbel_candidate".into(),
                                        kind: "expected scalar seed words".into(),
                                    });
                                };
                                words.push(self.ensure_u32(e, edt));
                            }
                            continue;
                        }
                    }
                    let (e, edt) = self.lift_expr(a, out)?;
                    words.push(self.ensure_u32(e, edt));
                }
                let h = self.emit_philox_hash_u32(&words, out);
                let g = self.emit_gumbel_from_u32(h, out);
                let base_f = self.ensure_f32(base, dt);
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(base_f),
                        rhs: Box::new(g),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "rht_sign" => return self.lift_rht_sign(args, out),
            "quantized_code" if args.len() >= 2 => {
                let tname = root_ident_of(&args[0]).ok_or_else(|| {
                    LiftError::UnknownTensor("quantized_code expects tensor argument".into())
                })?;
                let &tid = self
                    .tensors
                    .get(&tname)
                    .ok_or_else(|| LiftError::UnknownTensor(tname))?;
                let mut idxs = Vec::with_capacity(args.len() - 1);
                for a in &args[1..] {
                    idxs.push(self.lift_expr(a, out)?.0);
                }
                let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::I32);
                let dst = self.builder.fresh_val();
                self.builder.push_scoped(out, |scope| Statement::Load {
                    scope,
                    dst,
                    tensor: tid,
                    indices: idxs,
                    dtype: dt,
                    component: None,
                });
                let as_i32 = if dt == DType::I32 {
                    PureExpr::Val(dst)
                } else {
                    PureExpr::Cast {
                        arg: Box::new(PureExpr::Val(dst)),
                        from: dt,
                        to: DType::I32,
                    }
                };
                return Ok((as_i32, DType::I32));
            }
            "quantized_code_min" | "quantized_code_max" if !args.is_empty() => {
                let tname = root_ident_of(&args[0]).ok_or_else(|| {
                    LiftError::UnknownTensor(format!("{fname} expects tensor argument"))
                })?;
                let &tid = self
                    .tensors
                    .get(&tname)
                    .ok_or_else(|| LiftError::UnknownTensor(tname))?;
                for a in &args[1..] {
                    let _ = self.lift_expr(a, out)?;
                }
                let repr = self
                    .tensor_reprs
                    .get(&tid)
                    .copied()
                    .unwrap_or_else(|| registry::dense(DType::I32));
                let (lo, hi) = code_bounds_for_repr(repr);
                let bound = if fname == "quantized_code_min" { lo } else { hi };
                return Ok((PureExpr::Const(ReferenceScalar::I32(bound)), DType::I32));
            }
            "select" if args.len() == 3 => {
                let (c, _) = self.lift_expr(&args[0], out)?;
                let (t, dt) = self.lift_expr(&args[1], out)?;
                let (e, _) = self.lift_expr(&args[2], out)?;
                return Ok((
                    PureExpr::Select {
                        cond: Box::new(c),
                        then_val: Box::new(t),
                        else_val: Box::new(e),
                        dtype: dt,
                    },
                    dt,
                ));
            }
            "online_softmax_term" if !args.is_empty() => {
                if let Some(v_arg) = args.get(1) {
                    if let Some(vsl) = self.try_resolve_vec_slice(v_arg, out)? {
                        if vsl.prefix.is_empty() && vsl.start_offset.is_none() {
                            self.online_softmax_v_tid = Some(vsl.tid);
                        } else {
                            let tmp = self.alloc_local_scratch(
                                vec![vsl.extent.clone()],
                                DType::F32,
                                out,
                            );
                            self.emit_copy_vec_slice(&vsl, tmp, DType::F32, out)?;
                            self.online_softmax_v_tid = Some(tmp);
                        }
                    }
                }
                return self.lift_expr(&args[0], out);
            }
            "online_softmax_identity" => {
                self.has_softmax_identity = true;
                return Ok((
                    PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())),
                    DType::F32,
                ));
            }
            "softmax_sink" if args.len() == 3 => {
                let (m, _) = self.lift_expr(&args[0], out)?;
                let (l, _) = self.lift_expr(&args[1], out)?;
                let (s, _) = self.lift_expr(&args[2], out)?;
                let diff = PureExpr::Binary {
                    op: PureBinaryOp::Sub,
                    lhs: Box::new(s),
                    rhs: Box::new(m),
                    dtype: DType::F32,
                };
                let w = PureExpr::Math {
                    op: PureMathOp::Exp,
                    args: vec![diff],
                    dtype: DType::F32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(l),
                        rhs: Box::new(w),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "encode" | "decode" if args.len() == 1 => {
                return self.lift_expr(&args[0], out);
            }
            "exact_candidate" if !args.is_empty() => {
                return self.lift_expr(&args[0], out);
            }
            "publish_site" => {
                for a in args {
                    let _ = self.lift_expr(a, out)?;
                }
                return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
            }
            "cap_logit" | "logit_softcap" if args.len() == 2 => {
                let (z, _) = self.lift_expr(&args[0], out)?;
                let (cap, _) = self.lift_expr(&args[1], out)?;
                let scaled = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    Statement::DivRem {
                        dst: scaled,
                        is_rem: false,
                        lhs: z,
                        rhs: cap.clone(),
                        dtype: DType::F32,
                    },
                );
                let t = PureExpr::Math {
                    op: PureMathOp::Tanh,
                    args: vec![PureExpr::Val(scaled)],
                    dtype: DType::F32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(cap),
                        rhs: Box::new(t),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "range" if args.len() == 2 => return self.lift_range(&args[0], &args[1], out),
            "prepare_head" | "norm_head" | "rotate_head" | "layer_norm" | "l2_norm"
            | "l2_norm_scaled" => {
                // Materialize the full vector result into a local scratch tensor and return element 0
                // only when called in a scalar expression position (vector let/assign/helper positions
                // route through `try_lift_vector_expr`).
                if let Some(slice) = self.try_lift_vector_expr(
                    &Expr {
                        kind: ExprKind::Call {
                            callee: Box::new(Expr {
                                kind: ExprKind::Ident(fname.to_string()),
                                span: args.first().map(|a| a.span).unwrap_or_default(),
                            }),
                            type_args: type_args.to_vec(),
                            args: args.to_vec(),
                        },
                        span: args.first().map(|a| a.span).unwrap_or_default(),
                    },
                    out,
                )? {
                    let (v, dt) = self.emit_vec_slice_load(
                        &slice,
                        PureExpr::Const(ReferenceScalar::I32(0)),
                        out,
                    );
                    return Ok((self.ensure_f32(v, dt), DType::F32));
                }
                return self.lift_expr(&args[0], out);
            }
            "progressive_coarse_weight"
            | "progressive_mid_weight"
            | "progressive_exact_weight"
                if args.len() >= 5 =>
            {
                // Scalar fallback outside `contract`: load `scales[token, k / 32]` * `top[token, k / 32, 0]`.
                let n = args.len();
                let (tok_e, _) = self.lift_expr(&args[n - 3], out)?;
                let (k_e, _) = self.lift_expr(&args[n - 2], out)?;
                let blk = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    Statement::DivRem {
                        dst: blk,
                        is_rem: false,
                        lhs: k_e,
                        rhs: PureExpr::Const(ReferenceScalar::I32(32)),
                        dtype: DType::I32,
                    },
                );
                if let (Some(tname), Some(sname)) =
                    (root_ident_of(&args[0]), root_ident_of(&args[n - 4]))
                {
                    if let (Some(&ttid), Some(&stid)) =
                        (self.tensors.get(&tname), self.tensors.get(&sname))
                    {
                        let s_val = self.builder.fresh_val();
                        let sdt = self.tensor_dtypes.get(&stid).copied().unwrap_or(DType::F16);
                        self.builder.push_scoped(out, |scope| Statement::Load {
                            scope,
                            dst: s_val,
                            tensor: stid,
                            indices: vec![tok_e.clone(), PureExpr::Val(blk)],
                            dtype: sdt,
                            component: None,
                        });
                        let w_val = self.builder.fresh_val();
                        let tdt = self.tensor_dtypes.get(&ttid).copied().unwrap_or(DType::U32);
                        self.builder.push_scoped(out, |scope| Statement::Load {
                            scope,
                            dst: w_val,
                            tensor: ttid,
                            indices: vec![
                                tok_e,
                                PureExpr::Val(blk),
                                PureExpr::Const(ReferenceScalar::I32(0)),
                            ],
                            dtype: tdt,
                            component: None,
                        });
                        return Ok((
                            PureExpr::Binary {
                                op: PureBinaryOp::Mul,
                                lhs: Box::new(self.ensure_f32(PureExpr::Val(w_val), tdt)),
                                rhs: Box::new(self.ensure_f32(PureExpr::Val(s_val), sdt)),
                                dtype: DType::F32,
                            },
                            DType::F32,
                        ));
                    }
                }
                return Err(LiftError::UnsupportedCall {
                    callee: fname.to_string(),
                });
            }
            _ => {}
        }

        // Fail closed on any unimplemented builtin or unknown callee (ZERO silent stubs!).
        Err(LiftError::UnsupportedCall {
            callee: fname.to_string(),
        })
    }

    fn inline_module_fn<R>(
        &mut self,
        fname: &str,
        decl: &FnDecl,
        type_args: &[GenericArgAst],
        args: &[Expr],
        out: &mut ComputationBlock,
        finish: impl FnOnce(&mut Self, Option<&Expr>, &mut ComputationBlock) -> Result<R, LiftError>,
    ) -> Result<R, LiftError> {
        if self.inline_call_stack.iter().any(|n| n == fname) || self.inline_call_stack.len() >= 16 {
            return Err(LiftError::UnsupportedCall {
                callee: format!("recursive call to `{fname}`"),
            });
        }
        if args.len() != decl.params.len() {
            return Err(LiftError::UnsupportedCall {
                callee: format!(
                    "{fname} (arity mismatch: expected {}, got {})",
                    decl.params.len(),
                    args.len()
                ),
            });
        }

        // Evaluate all arguments in the caller's lexical scope before switching to the callee's scope.
        let mut callee_scalars: BTreeMap<String, (ValId, DType)> = BTreeMap::new();
        let mut callee_tuples: BTreeMap<String, Vec<RegionValue>> = BTreeMap::new();
        let mut callee_tensors: BTreeMap<String, TensorId> = BTreeMap::new();
        let mut callee_view_slices: BTreeMap<String, ResolvedVecSlice> =
            BTreeMap::new();
        let mut callee_optional_ports: BTreeMap<String, bool> = BTreeMap::new();
        let mut callee_option_presence: BTreeMap<String, PureExpr> = BTreeMap::new();
        let mut callee_dims: BTreeMap<String, SymExpr> = BTreeMap::new();

        for (param, arg_expr) in decl.params.iter().zip(args.iter()) {
            let is_view_param = is_view_type_expr(&param.ty);
            if is_view_param {
                // Some(view) and a direct borrow denote the same present
                // port. Never manufacture a tagged scalar for a borrowed view.
                let arg_expr = match &arg_expr.kind {
                    ExprKind::Call { callee, args, .. }
                        if matches!(&callee.kind, ExprKind::Ident(n) if n == "Some")
                            && args.len() == 1 => &args[0],
                    _ => arg_expr,
                };
                let is_absent_opt = matches!(&arg_expr.kind, ExprKind::Ident(n) if n == "None" || self.optional_ports.get(n) == Some(&false));
                if is_absent_opt {
                    callee_optional_ports.insert(param.name.clone(), false);
                    continue;
                }
                if let Some(slice) = self.try_resolve_vec_slice(arg_expr, out)? {
                    let mut extents = self.tensor_extents[&slice.tid][slice.prefix.len()..].to_vec();
                    if let [extent] = extents.as_mut_slice() {
                        *extent = slice.extent.clone();
                    }
                    infer_dims_from_view_type(&param.ty, &extents, &mut callee_dims);
                    // Retain the caller's backing storage for mutable subviews.
                    if slice.prefix.is_empty() && slice.start_offset.is_none()
                        && self.tensor_extents[&slice.tid] == extents
                    {
                        callee_tensors.insert(param.name.clone(), slice.tid);
                    } else {
                        callee_view_slices.insert(param.name.clone(), slice);
                    }
                } else if let Some(RegionValue::Tensor(id)) = self.aggregate_call(arg_expr, out)? {
                    infer_dims_from_view_type(&param.ty, &self.tensor_extents[&id], &mut callee_dims);
                    callee_tensors.insert(param.name.clone(), id);
                } else {
                    return Err(LiftError::UnsupportedExpr {
                        context: format!("tensor argument `{}` of `{fname}`", param.name),
                        kind: format!("{:?}", arg_expr.kind),
                    });
                }
                callee_optional_ports.insert(param.name.clone(), true);
                continue;
            }

            // Scalar / Option<Index> / Tuple argument.
            if matches!(param.ty, TypeExpr::Tuple(_)) {
                let parts = self.tuple_argument(&param.ty, arg_expr, &mut callee_dims, out)?;
                callee_tuples.insert(param.name.clone(), parts);
                continue;
            }
            if let ExprKind::Ident(aname) = &arg_expr.kind {
                if let Some(parts) = self.tuples.get(aname).cloned() {
                    callee_tuples.insert(param.name.clone(), parts);
                }
                if let Some(pres) = self.option_presence.get(aname).cloned() {
                    callee_option_presence.insert(param.name.clone(), pres);
                }
            }
            let (val_expr, val_dt) = self.lift_expr(arg_expr, out)?;
            let v = self.emit_let(val_expr, val_dt, out);
            callee_scalars.insert(param.name.clone(), (v, val_dt));
        }

        // Bind callee staged params (`dim`, `const`, `repr`) from `type_args`, inferred dims,
        // and caller environment.
        let mut callee_consts = self.consts.clone();
        let mut callee_reprs = self.reprs.clone();

        let non_dim_params: Vec<&StagedParamAst> = decl
            .staged_params
            .iter()
            .filter(|sp| !matches!(sp, StagedParamAst::Dim { .. }))
            .collect();
        let param_target_list: Vec<&StagedParamAst> = if type_args.len() == decl.staged_params.len()
        {
            decl.staged_params.iter().collect()
        } else {
            non_dim_params
        };

        for (sp, ga) in param_target_list.iter().zip(type_args.iter()) {
            match sp {
                StagedParamAst::Dim { name, .. } => {
                    let value = match ga {
                        GenericArgAst::Expr(e) => self.eval_sym_expr(e)?,
                        GenericArgAst::Type(TypeExpr::Named { name, .. }) => self.symbolic_name(name, true)?,
                        GenericArgAst::Wildcard => continue,
                        _ => return Err(LiftError::UnsupportedNatExpr(format!("invalid dimension {name}"))),
                    };
                    callee_dims.insert(name.clone(), value);
                }
                StagedParamAst::Const { name, ty, .. } => {
                    let value = match ga {
                        GenericArgAst::Expr(Expr { kind: ExprKind::IntLit(n, suffix), span }) => {
                            Some(ConstValue::integer_argument(*n, suffix, ty, *span)
                                .map_err(|err| LiftError::UnsupportedExpr {
                                    context: format!("staged parameter {name}"),
                                    kind: err.to_string(),
                                })?)
                        }
                        _ => self.resolve_generic_const_arg(ga),
                    };
                    if let Some(cv) = value {
                        callee_consts.insert(name.clone(), cv);
                    }
                }
                StagedParamAst::Repr { name, .. } => {
                    if let GenericArgAst::Type(TypeExpr::Named { name: rn, .. }) = ga {
                        if let Some(&r) = self.reprs.get(rn) {
                            callee_reprs.insert(name.clone(), r);
                        } else if let Some(r) = registry::representation(rn) {
                            callee_reprs.insert(name.clone(), r);
                        }
                    }
                }
            }
        }

        // A helper's dimension names are local. Explicit arguments and view
        // shapes fix their bounds first, then refined scalar arguments supply
        // any remaining direct bindings before the same-name fallback.
        for param in &decl.params {
            if let Some(&(id, _)) = callee_scalars.get(&param.name) {
                if let Some(fact) = self.refinements.scalars.get(&id) {
                    if let Some((name, bound)) = fact.dimension_binding(&param.ty) {
                        if decl.staged_params.iter().any(|sp| {
                            matches!(sp, StagedParamAst::Dim { name: dim, .. } if dim == name)
                        }) {
                            callee_dims.entry(name.to_owned()).or_insert_with(|| bound.clone());
                        }
                    }
                }
            }
        }

        // Fill any unbound callee `dim` params from caller's `dims` if identically named.
        for sp in &decl.staged_params {
            if let StagedParamAst::Dim { name, .. } = sp {
                if !callee_dims.contains_key(name) {
                    if let Ok(sym) = self.symbolic_name(name, false) {
                        callee_dims.insert(name.clone(), sym);
                    }
                }
            }
        }

        // Save caller lexical state for strict SSA & lexical hygiene.
        let prev_scalars = std::mem::replace(&mut self.scalars, callee_scalars);
        let prev_tuples = std::mem::replace(&mut self.tuples, callee_tuples);
        let prev_tensors = std::mem::replace(&mut self.tensors, callee_tensors);
        let prev_view_slices = std::mem::replace(&mut self.view_slices, callee_view_slices);
        let prev_optional_ports =
            std::mem::replace(&mut self.optional_ports, callee_optional_ports);
        let prev_option_presence =
            std::mem::replace(&mut self.option_presence, callee_option_presence);
        let prev_dims = std::mem::replace(&mut self.dims, callee_dims);
        let prev_consts = std::mem::replace(&mut self.consts, callee_consts);
        let prev_reprs = std::mem::replace(&mut self.reprs, callee_reprs);
        let prev_axes = std::mem::take(&mut self.axes);
        let prev_exact = self.builder.in_exact_scope;
        self.builder.in_exact_scope = prev_exact || decl.is_exact || decl.body.is_exact;

        // Resolve bounds only after the callee's staged substitutions are in scope.
        for param in &decl.params {
            let name = &param.name;
            if let Some((id, dt)) = self.scalars.get(name).copied() {
                let mut value = RegionValue::Scalar(PureExpr::Val(id), dt);
                self.refine_value(&param.ty, &mut value, out)?;
                let RegionValue::Scalar(PureExpr::Val(id), dt) = value else { unreachable!() };
                self.scalars.insert(name.clone(), (id, dt));
            }
            if let Some(parts) = self.tuples.remove(name) {
                let mut tuple = RegionValue::Tuple(parts);
                self.refine_value(&param.ty, &mut tuple, out)?;
                let RegionValue::Tuple(parts) = tuple else { unreachable!() };
                self.tuples.insert(name.clone(), parts);
            }
            if let Some(id) = self.tensors.get(name).copied() {
                let mut value = RegionValue::Tensor(id);
                self.refine_value(&param.ty, &mut value, out)?;
                let RegionValue::Tensor(refined) = value else { unreachable!() };
                self.tensors.insert(name.clone(), refined);
            } else if let Some(slice) = self.view_slices.get(name) {
                // A slice may cover only part of the backing. Checking all
                // elements would spuriously reject invalid data outside it.
                let ty = match &param.ty {
                    TypeExpr::Option(inner) => inner.as_ref(),
                    ty => ty,
                };
                if let TypeExpr::ViewRef { elem, .. } | TypeExpr::Shaped { elem, .. } = ty {
                    if let Some(expected) = self.refinement(elem)? {
                        if !self.refinements.tensors.get(&slice.tid).is_some_and(|r| r.implies(&expected)) {
                            return Err(LiftError::InvalidSlice {
                                reason: format!("cannot prove {name} satisfies {expected:?}"),
                            });
                        }
                    }
                }
            }
        }

        self.inline_call_stack.push(fname.to_string());
        let body_res = self.function_tail(&decl.body, out).and_then(|tail| {
            self.builder.in_exact_scope |= matches!(
                &decl.return_spec,
                Some(seismic_lang::program::ast::ReturnSpec::Single { is_exact: true, .. })
            );
            finish(self, tail, out)
        });
        self.inline_call_stack.pop();

        // Always restore caller lexical state.
        self.scalars = prev_scalars;
        self.tuples = prev_tuples;
        self.tensors = prev_tensors;
        self.view_slices = prev_view_slices;
        self.optional_ports = prev_optional_ports;
        self.option_presence = prev_option_presence;
        self.dims = prev_dims;
        self.consts = prev_consts;
        self.reprs = prev_reprs;
        self.axes = prev_axes;
        self.builder.in_exact_scope = prev_exact;

        body_res
    }

    fn resolve_generic_const_arg(&self, ga: &GenericArgAst) -> Option<ConstValue> {
        match ga {
            GenericArgAst::Type(TypeExpr::Named { name: n, .. }) => self.consts.get(n).cloned(),
            GenericArgAst::Expr(e) => match &e.kind {
                ExprKind::Ident(n) => self.consts.get(n).cloned(),
                ExprKind::BoolLit(b) => Some(ConstValue::Bool(*b)),
                ExprKind::FloatLit(f, _) => f.parse::<f32>().ok().map(ConstValue::from_f32),
                ExprKind::Path(segs) if segs.len() == 2 => {
                    let enum_name = &segs[0];
                    let variant_name = &segs[1];
                    let ord = self
                        .module_enums
                        .get(enum_name)
                        .and_then(|decl| decl.variants.iter().position(|v| &v.name == variant_name))?
                        as u32;
                    Some(ConstValue::EnumVariant {
                        enum_name: enum_name.clone(),
                        ordinal: ord,
                    })
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn try_resolve_view_slice(
        &mut self,
        expr: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<Option<(TensorId, Vec<PureExpr>)>, LiftError> {
        let Some(slice) = self.try_resolve_vec_slice(expr, out)? else {
            return Ok(None);
        };
        if slice.start_offset.is_some() {
            return Err(LiftError::InvalidSlice {
                reason: "expected a complete row".into(),
            });
        }
        Ok(Some((slice.tid, slice.prefix)))
    }

    fn alloc_local_scratch(
        &mut self,
        extents: Vec<SymExpr>,
        dtype: DType,
        out: &mut ComputationBlock,
    ) -> TensorId {
        let repr = registry::dense(dtype);
        let tid = self.builder.add_physical_view_decl(
            repr,
            extents.clone(),
            StorageAccess::DeviceReadWrite,
            TensorRole::Scratch,
        );
        out.local_scratches.push(tid);
        self.tensor_reprs.insert(tid, repr);
        self.tensor_dtypes.insert(tid, dtype);
        self.tensor_extents.insert(tid, extents);
        tid
    }

    fn try_resolve_vec_slice(
        &mut self,
        expr: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<Option<ResolvedVecSlice>, LiftError> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(slice) = self.view_slices.get(name) {
                    return Ok(Some(slice.clone()));
                }
                if let Some(&tid) = self.tensors.get(name) {
                    let ext = self
                        .tensor_extents
                        .get(&tid)
                        .and_then(|v| v.last())
                        .cloned()
                        .unwrap_or(SymExpr::Const(1));
                    return Ok(Some(ResolvedVecSlice {
                        tid,
                        prefix: Vec::new(),
                        start_offset: None,
                        extent: ext,
                    }));
                }
                Ok(None)
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if method == "unwrap" && args.is_empty() => self.try_resolve_vec_slice(receiver, out),
            ExprKind::Index { receiver, indices }
                if indices
                    .iter()
                    .any(|ia| matches!(ia, IndexArg::FullSlice | IndexArg::RangeSlice(_, _))) =>
            {
                let Some(mut slice) = self.try_resolve_vec_slice(receiver, out)? else {
                    return Ok(None);
                };
                let rank = self.tensor_extents[&slice.tid].len();
                let base_axis = slice.prefix.len();
                for (i, index) in indices.iter().enumerate() {
                    let axis = base_axis + i;
                    match index {
                        IndexArg::Expr(e) if axis == slice.prefix.len() => {
                            let index = self.lift_expr(e, out)?.0;
                            slice.prefix.push(offset_index(slice.start_offset.take(), index));
                        }
                        IndexArg::FullSlice if axis < rank => {}
                        IndexArg::RangeSlice(a, b) if axis + 1 == rank && axis == slice.prefix.len() => {
                            let start = self.eval_sym_expr(a)?;
                            let end = self.eval_sym_expr(b)?;
                            if start != SymExpr::Const(0) {
                                let index = self.lift_expr(a, out)?.0;
                                slice.start_offset = Some(offset_index(slice.start_offset.take(), index));
                            }
                            slice.extent = SymExpr::Sub(Box::new(end), Box::new(start)).simplify();
                        }
                        _ => return Err(LiftError::InvalidSlice {
                            reason: "expected leading indices and a contiguous trailing slice".into(),
                        }),
                    }
                }
                Ok(Some(slice))
            }
            _ => Ok(None),
        }
    }

    fn emit_vec_slice_load(
        &mut self,
        slice: &ResolvedVecSlice,
        idx: PureExpr,
        out: &mut ComputationBlock,
    ) -> (PureExpr, DType) {
        let mut full_indices = slice.prefix.clone();
        full_indices.push(offset_index(slice.start_offset.clone(), idx));
        if let Some(kv_meta) = self.tensor_kv_multi_plane.get(&slice.tid).cloned() {
            return self.emit_kv_multi_plane_load(slice.tid, &kv_meta, &full_indices, out);
        }
        let dt = self
            .tensor_dtypes
            .get(&slice.tid)
            .copied()
            .unwrap_or(DType::F32);
        let dst = self.builder.fresh_val();
        self.builder.push_scoped(out, |scope| Statement::Load {
            scope,
            dst,
            tensor: slice.tid,
            indices: full_indices,
            dtype: dt,
            component: None,
        });
        (PureExpr::Val(dst), dt)
    }

    fn emit_copy_vec_slice(
        &mut self,
        src: &ResolvedVecSlice,
        dst_tid: TensorId,
        dst_dtype: DType,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let c_ax = self.builder.fresh_axis();
        let mut body = self.builder.new_block(wd);
        let (v, dt) = self.emit_vec_slice_load(src, PureExpr::Axis(c_ax), &mut body);
        let cast_v = self.store_value(dst_tid, v, dt, dst_dtype, &mut body)?;
        self.builder.push_scoped(&mut body, |scope| Statement::Store {
            scope,
            tensor: dst_tid,
            indices: vec![PureExpr::Axis(c_ax)],
            value: cast_v,
        });
        self.builder.push_stmt(
            out,
            Statement::SeqFor {
                domain: wd,
                axes: vec![IterationDomain::Range {
                    axis: c_ax,
                    start: SymExpr::Const(0),
                    end: src.extent.clone(),
                    step: SymExpr::Const(1),
                }],
                body,
            },
        );
        Ok(())
    }

    fn emit_norm_head(
        &mut self,
        raw_slice: &ResolvedVecSlice,
        norm_arg: &Expr,
        eps_expr: PureExpr,
        force_alloc: bool,
        out: &mut ComputationBlock,
    ) -> Result<ResolvedVecSlice, LiftError> {
        let w_sym = raw_slice.extent.clone();
        let is_absent = matches!(&norm_arg.kind, ExprKind::Ident(n) if n == "None" || self.optional_ports.get(n) == Some(&false));
        let norm_slice = if is_absent {
            None
        } else {
            self.try_resolve_vec_slice(norm_arg, out)?
        };
        if norm_slice.is_none() && !force_alloc {
            return Ok(raw_slice.clone());
        }
        let (out_tid, out_prefix) = self.target_vec_scratch.take().unwrap_or_else(|| {
            (
                self.alloc_local_scratch(vec![w_sym.clone()], DType::F32, out),
                Vec::new(),
            )
        });
        if let Some(ns) = norm_slice {
            // 1. Accumulate sum of squares in a scalar register carry (zero global-DRAM RMW).
            let sum_wd = self
                .builder
                .add_work_domain(WorkDomainKind::ControlLoop, true);
            let c_ax = self.builder.fresh_axis();
            let mut sum_body = self.builder.new_block(sum_wd);
            let (raw_v, raw_dt) =
                self.emit_vec_slice_load(raw_slice, PureExpr::Axis(c_ax), &mut sum_body);
            let xf = self.ensure_f32(raw_v, raw_dt);
            let x_val = self.emit_let(xf, DType::F32, &mut sum_body);
            let sq_term = self.emit_let(
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(x_val)),
                    rhs: Box::new(PureExpr::Val(x_val)),
                    dtype: DType::F32,
                },
                DType::F32,
                &mut sum_body,
            );
            sum_body
                .yields
                .push(RegionValue::Scalar(PureExpr::Val(sq_term), DType::F32));
            let sq_v = self.builder.fresh_val();
            self.builder.push_stmt(
                out,
                Statement::Reduce {
                    domain: sum_wd,
                    iter_domain: IterationDomain::Range {
                        axis: c_ax,
                        start: SymExpr::Const(0),
                        end: w_sym.clone(),
                        step: SymExpr::Const(1),
                    },
                    law: CertifiedLaw::Sum { dtype: DType::F32 },
                    pre_prune_body: None,
                    prune: None,
                    element_body: sum_body,
                    outputs: vec![ReduceOutput::Scalar {
                        dst: sq_v,
                        dtype: DType::F32,
                    }],
                    exact_floor: false,
                    precision_target: None,
                },
            );

            // 2. inv = rsqrt(sq / f32(W) + eps)
            let w_f32 = PureExpr::Cast {
                arg: Box::new(self.emit_sym_as_pure(&w_sym, out)?),
                from: DType::I32,
                to: DType::F32,
            };
            let mean_sq_v = self.builder.fresh_val();
            self.builder.push_stmt(
                out,
                Statement::DivRem {
                    dst: mean_sq_v,
                    is_rem: false,
                    lhs: PureExpr::Val(sq_v),
                    rhs: w_f32,
                    dtype: DType::F32,
                },
            );
            let inv_v = self.emit_let(
                PureExpr::Math {
                    op: PureMathOp::Rsqrt,
                    args: vec![PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(mean_sq_v)),
                        rhs: Box::new(eps_expr),
                        dtype: DType::F32,
                    }],
                    dtype: DType::F32,
                },
                DType::F32,
                out,
            );

            // 3. out[c] = f32(raw[c]) * inv * f32(norm[c])
            let norm_wd = self
                .builder
                .add_work_domain(WorkDomainKind::ControlLoop, true);
            let n_ax = self.builder.fresh_axis();
            let mut norm_body = self.builder.new_block(norm_wd);
            let (rv, rdt) =
                self.emit_vec_slice_load(raw_slice, PureExpr::Axis(n_ax), &mut norm_body);
            let (wv, wdt) = self.emit_vec_slice_load(&ns, PureExpr::Axis(n_ax), &mut norm_body);
            let scaled = PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(self.ensure_f32(rv, rdt)),
                    rhs: Box::new(PureExpr::Val(inv_v)),
                    dtype: DType::F32,
                }),
                rhs: Box::new(self.ensure_f32(wv, wdt)),
                dtype: DType::F32,
            };
            let mut out_indices = out_prefix.clone();
            out_indices.push(PureExpr::Axis(n_ax));
            self.builder
                .push_scoped(&mut norm_body, |scope| Statement::Store {
                    scope,
                    tensor: out_tid,
                    indices: out_indices,
                    value: scaled,
                });
            self.builder.push_stmt(
                out,
                Statement::SeqFor {
                    domain: norm_wd,
                    axes: vec![IterationDomain::Range {
                        axis: n_ax,
                        start: SymExpr::Const(0),
                        end: w_sym.clone(),
                        step: SymExpr::Const(1),
                    }],
                    body: norm_body,
                },
            );
        } else if out_prefix.is_empty() {
            self.emit_copy_vec_slice(raw_slice, out_tid, DType::F32, out)?;
        } else {
            let cp_wd = self
                .builder
                .add_work_domain(WorkDomainKind::ControlLoop, true);
            let cp_ax = self.builder.fresh_axis();
            let mut cp_body = self.builder.new_block(cp_wd);
            let (rv, rdt) =
                self.emit_vec_slice_load(raw_slice, PureExpr::Axis(cp_ax), &mut cp_body);
            let cp_val = self.ensure_f32(rv, rdt);
            let mut out_indices = out_prefix.clone();
            out_indices.push(PureExpr::Axis(cp_ax));
            self.builder
                .push_scoped(&mut cp_body, |scope| Statement::Store {
                    scope,
                    tensor: out_tid,
                    indices: out_indices,
                    value: cp_val,
                });
            self.builder.push_stmt(
                out,
                Statement::SeqFor {
                    domain: cp_wd,
                    axes: vec![IterationDomain::Range {
                        axis: cp_ax,
                        start: SymExpr::Const(0),
                        end: w_sym.clone(),
                        step: SymExpr::Const(1),
                    }],
                    body: cp_body,
                },
            );
        }
        Ok(ResolvedVecSlice {
            tid: out_tid,
            prefix: out_prefix,
            start_offset: None,
            extent: w_sym,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_rotate_head(
        &mut self,
        in_slice: &ResolvedVecSlice,
        type_args: &[GenericArgAst],
        coord_arg: &Expr,
        comp_arg: &Expr,
        freq_arg: &Expr,
        amp_arg: &Expr,
        sign_expr: PureExpr,
        in_place: bool,
        out: &mut ComputationBlock,
    ) -> Result<ResolvedVecSlice, LiftError> {
        let is_adjacent = matches!(
            type_args
                .first()
                .and_then(|ga| self.resolve_generic_const_arg(ga)),
            Some(ConstValue::EnumVariant { ordinal: 1, .. })
        );
        let is_trailing = matches!(
            type_args
                .get(1)
                .and_then(|ga| self.resolve_generic_const_arg(ga)),
            Some(ConstValue::EnumVariant { ordinal: 1, .. })
        );

        let coord_slice = self.try_resolve_vec_slice(coord_arg, out)?.ok_or_else(|| {
            LiftError::UnsupportedCall {
                callee: "rotate_head (invalid coordinates slice)".into(),
            }
        })?;
        let comp_slice = self.try_resolve_vec_slice(comp_arg, out)?.ok_or_else(|| {
            LiftError::UnsupportedCall {
                callee: "rotate_head (invalid rotary_components slice)".into(),
            }
        })?;
        let freq_slice = self.try_resolve_vec_slice(freq_arg, out)?.ok_or_else(|| {
            LiftError::UnsupportedCall {
                callee: "rotate_head (invalid rotary_frequencies slice)".into(),
            }
        })?;
        let amp_slice = self.try_resolve_vec_slice(amp_arg, out)?.ok_or_else(|| {
            LiftError::UnsupportedCall {
                callee: "rotate_head (invalid rotary_amplitudes slice)".into(),
            }
        })?;

        let w_sym = in_slice.extent.clone();
        let p_sym = freq_slice.extent.clone();
        let (out_tid, out_prefix) = if in_place && in_slice.start_offset.is_none() {
            (in_slice.tid, in_slice.prefix.clone())
        } else {
            let tid = self.alloc_local_scratch(vec![w_sym.clone()], DType::F32, out);
            // Copy all W elements first so unrotated S pass-through elements are preserved.
            self.emit_copy_vec_slice(in_slice, tid, DType::F32, out)?;
            (tid, Vec::new())
        };

        if p_sym.simplify() != SymExpr::Const(0) {
            let rot_wd = self
                .builder
                .add_work_domain(WorkDomainKind::ControlLoop, true);
            let pair_ax = self.builder.fresh_axis();
            let mut rot_body = self.builder.new_block(rot_wd);

            let (comp_e, comp_dt) =
                self.emit_vec_slice_load(&comp_slice, PureExpr::Axis(pair_ax), &mut rot_body);
            let comp_idx = if comp_dt == DType::I32 || comp_dt == DType::U32 {
                comp_e
            } else {
                PureExpr::Cast {
                    arg: Box::new(comp_e),
                    from: comp_dt,
                    to: DType::I32,
                }
            };
            let (coord_e, coord_dt) =
                self.emit_vec_slice_load(&coord_slice, comp_idx, &mut rot_body);
            let (freq_e, freq_dt) =
                self.emit_vec_slice_load(&freq_slice, PureExpr::Axis(pair_ax), &mut rot_body);
            let (amp_e, amp_dt) =
                self.emit_vec_slice_load(&amp_slice, PureExpr::Axis(pair_ax), &mut rot_body);

            let angle_v = self.emit_let(
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(sign_expr),
                        rhs: Box::new(self.ensure_f32(coord_e, coord_dt)),
                        dtype: DType::F32,
                    }),
                    rhs: Box::new(self.ensure_f32(freq_e, freq_dt)),
                    dtype: DType::F32,
                },
                DType::F32,
                &mut rot_body,
            );
            let amp_f = self.emit_let(self.ensure_f32(amp_e, amp_dt), DType::F32, &mut rot_body);
            let cos_v = self.emit_let(
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Math {
                        op: PureMathOp::Cos,
                        args: vec![PureExpr::Val(angle_v)],
                        dtype: DType::F32,
                    }),
                    rhs: Box::new(PureExpr::Val(amp_f)),
                    dtype: DType::F32,
                },
                DType::F32,
                &mut rot_body,
            );
            let sin_v = self.emit_let(
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Math {
                        op: PureMathOp::Sin,
                        args: vec![PureExpr::Val(angle_v)],
                        dtype: DType::F32,
                    }),
                    rhs: Box::new(PureExpr::Val(amp_f)),
                    dtype: DType::F32,
                },
                DType::F32,
                &mut rot_body,
            );

            let first_sym = if is_trailing {
                SymExpr::Sub(
                    Box::new(w_sym.clone()),
                    Box::new(SymExpr::Mul(
                        Box::new(SymExpr::Const(2)),
                        Box::new(p_sym.clone()),
                    )),
                )
                .simplify()
            } else {
                SymExpr::Const(0)
            };
            let first_e = self.emit_sym_as_pure(&first_sym, out)?;
            let (lo_idx, hi_idx) = if is_adjacent {
                let two_p = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Axis(pair_ax)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(2))),
                    dtype: DType::I32,
                };
                let lo = if first_sym == SymExpr::Const(0) {
                    two_p
                } else {
                    PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(first_e),
                        rhs: Box::new(two_p),
                        dtype: DType::I32,
                    }
                };
                let hi = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(lo.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                    dtype: DType::I32,
                };
                (lo, hi)
            } else {
                let lo = if first_sym == SymExpr::Const(0) {
                    PureExpr::Axis(pair_ax)
                } else {
                    PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(first_e),
                        rhs: Box::new(PureExpr::Axis(pair_ax)),
                        dtype: DType::I32,
                    }
                };
                let hi = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(lo.clone()),
                    rhs: Box::new(self.emit_sym_as_pure(&p_sym, out)?),
                    dtype: DType::I32,
                };
                (lo, hi)
            };

            let (x_lo_e, x_lo_dt) =
                self.emit_vec_slice_load(in_slice, lo_idx.clone(), &mut rot_body);
            let (x_hi_e, x_hi_dt) =
                self.emit_vec_slice_load(in_slice, hi_idx.clone(), &mut rot_body);
            let x_lo = self.emit_let(self.ensure_f32(x_lo_e, x_lo_dt), DType::F32, &mut rot_body);
            let x_hi = self.emit_let(self.ensure_f32(x_hi_e, x_hi_dt), DType::F32, &mut rot_body);

            let out_lo = PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(x_lo)),
                    rhs: Box::new(PureExpr::Val(cos_v)),
                    dtype: DType::F32,
                }),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(x_hi)),
                    rhs: Box::new(PureExpr::Val(sin_v)),
                    dtype: DType::F32,
                }),
                dtype: DType::F32,
            };
            let out_hi = PureExpr::Fma {
                a: Box::new(PureExpr::Val(x_lo)),
                b: Box::new(PureExpr::Val(sin_v)),
                c: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(x_hi)),
                    rhs: Box::new(PureExpr::Val(cos_v)),
                    dtype: DType::F32,
                }),
                dtype: DType::F32,
            };
            let mut lo_indices = out_prefix.clone();
            lo_indices.push(lo_idx);
            let mut hi_indices = out_prefix.clone();
            hi_indices.push(hi_idx);
            self.builder
                .push_scoped(&mut rot_body, |scope| Statement::Store {
                    scope,
                    tensor: out_tid,
                    indices: lo_indices,
                    value: out_lo,
                });
            self.builder
                .push_scoped(&mut rot_body, |scope| Statement::Store {
                    scope,
                    tensor: out_tid,
                    indices: hi_indices,
                    value: out_hi,
                });
            self.builder.push_stmt(
                out,
                Statement::SeqFor {
                    domain: rot_wd,
                    axes: vec![IterationDomain::Range {
                        axis: pair_ax,
                        start: SymExpr::Const(0),
                        end: p_sym,
                        step: SymExpr::Const(1),
                    }],
                    body: rot_body,
                },
            );
        }

        Ok(ResolvedVecSlice {
            tid: out_tid,
            prefix: out_prefix,
            start_offset: None,
            extent: w_sym,
        })
    }

    fn emit_layer_norm(
        &mut self,
        x_slice: &ResolvedVecSlice,
        weight_arg: &Expr,
        bias_arg: &Expr,
        eps_expr: PureExpr,
        out: &mut ComputationBlock,
    ) -> Result<ResolvedVecSlice, LiftError> {
        let w_sym = x_slice.extent.clone();
        let weight_slice = self.try_resolve_vec_slice(weight_arg, out)?.ok_or_else(|| {
            LiftError::UnsupportedCall {
                callee: "layer_norm (invalid weight slice)".into(),
            }
        })?;
        let bias_slice = self.try_resolve_vec_slice(bias_arg, out)?.ok_or_else(|| {
            LiftError::UnsupportedCall {
                callee: "layer_norm (invalid bias slice)".into(),
            }
        })?;
        let out_tid = self.alloc_local_scratch(vec![w_sym.clone()], DType::F32, out);

        // 1. mean = sum(x[c]) / f32(W) in a scalar register carry (zero global-DRAM RMW).
        let m_wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let m_ax = self.builder.fresh_axis();
        let mut m_body = self.builder.new_block(m_wd);
        let (xv, xdt) = self.emit_vec_slice_load(x_slice, PureExpr::Axis(m_ax), &mut m_body);
        let xf_m = self.emit_let(self.ensure_f32(xv, xdt), DType::F32, &mut m_body);
        m_body
            .yields
            .push(RegionValue::Scalar(PureExpr::Val(xf_m), DType::F32));
        let sum_v = self.builder.fresh_val();
        self.builder.push_stmt(
            out,
            Statement::Reduce {
                domain: m_wd,
                iter_domain: IterationDomain::Range {
                    axis: m_ax,
                    start: SymExpr::Const(0),
                    end: w_sym.clone(),
                    step: SymExpr::Const(1),
                },
                law: CertifiedLaw::Sum { dtype: DType::F32 },
                pre_prune_body: None,
                prune: None,
                element_body: m_body,
                outputs: vec![ReduceOutput::Scalar {
                    dst: sum_v,
                    dtype: DType::F32,
                }],
                exact_floor: false,
                precision_target: None,
            },
        );
        let w_f32 = PureExpr::Cast {
            arg: Box::new(self.emit_sym_as_pure(&w_sym, out)?),
            from: DType::I32,
            to: DType::F32,
        };
        let mean_v = self.builder.fresh_val();
        self.builder.push_stmt(
            out,
            Statement::DivRem {
                dst: mean_v,
                is_rem: false,
                lhs: PureExpr::Val(sum_v),
                rhs: w_f32.clone(),
                dtype: DType::F32,
            },
        );

        // 2. var = sum((x[c] - mean)^2) / f32(W) in a scalar register carry.
        let v_wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let v_ax = self.builder.fresh_axis();
        let mut v_body = self.builder.new_block(v_wd);
        let (xv2, xdt2) = self.emit_vec_slice_load(x_slice, PureExpr::Axis(v_ax), &mut v_body);
        let diff_v = self.emit_let(
            PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(self.ensure_f32(xv2, xdt2)),
                rhs: Box::new(PureExpr::Val(mean_v)),
                dtype: DType::F32,
            },
            DType::F32,
            &mut v_body,
        );
        let diff_sq = self.emit_let(
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Val(diff_v)),
                rhs: Box::new(PureExpr::Val(diff_v)),
                dtype: DType::F32,
            },
            DType::F32,
            &mut v_body,
        );
        v_body
            .yields
            .push(RegionValue::Scalar(PureExpr::Val(diff_sq), DType::F32));
        let var_sum_v = self.builder.fresh_val();
        self.builder.push_stmt(
            out,
            Statement::Reduce {
                domain: v_wd,
                iter_domain: IterationDomain::Range {
                    axis: v_ax,
                    start: SymExpr::Const(0),
                    end: w_sym.clone(),
                    step: SymExpr::Const(1),
                },
                law: CertifiedLaw::Sum { dtype: DType::F32 },
                pre_prune_body: None,
                prune: None,
                element_body: v_body,
                outputs: vec![ReduceOutput::Scalar {
                    dst: var_sum_v,
                    dtype: DType::F32,
                }],
                exact_floor: false,
                precision_target: None,
            },
        );
        let var_v = self.builder.fresh_val();
        self.builder.push_stmt(
            out,
            Statement::DivRem {
                dst: var_v,
                is_rem: false,
                lhs: PureExpr::Val(var_sum_v),
                rhs: w_f32,
                dtype: DType::F32,
            },
        );
        let inv_v = self.emit_let(
            PureExpr::Math {
                op: PureMathOp::Rsqrt,
                args: vec![PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(var_v)),
                    rhs: Box::new(eps_expr),
                    dtype: DType::F32,
                }],
                dtype: DType::F32,
            },
            DType::F32,
            out,
        );

        // 3. out[c] = (x[c] - mean) * inv * weight[c] + bias[c]
        let o_wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let o_ax = self.builder.fresh_axis();
        let mut o_body = self.builder.new_block(o_wd);
        let (xv3, xdt3) = self.emit_vec_slice_load(x_slice, PureExpr::Axis(o_ax), &mut o_body);
        let (wv, wdt) = self.emit_vec_slice_load(&weight_slice, PureExpr::Axis(o_ax), &mut o_body);
        let (bv, bdt) = self.emit_vec_slice_load(&bias_slice, PureExpr::Axis(o_ax), &mut o_body);
        let norm_val = PureExpr::Fma {
            a: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Sub,
                    lhs: Box::new(self.ensure_f32(xv3, xdt3)),
                    rhs: Box::new(PureExpr::Val(mean_v)),
                    dtype: DType::F32,
                }),
                rhs: Box::new(PureExpr::Val(inv_v)),
                dtype: DType::F32,
            }),
            b: Box::new(self.ensure_f32(wv, wdt)),
            c: Box::new(self.ensure_f32(bv, bdt)),
            dtype: DType::F32,
        };
        self.builder.push_scoped(&mut o_body, |scope| Statement::Store {
            scope,
            tensor: out_tid,
            indices: vec![PureExpr::Axis(o_ax)],
            value: norm_val,
        });
        self.builder.push_stmt(
            out,
            Statement::SeqFor {
                domain: o_wd,
                axes: vec![IterationDomain::Range {
                    axis: o_ax,
                    start: SymExpr::Const(0),
                    end: w_sym.clone(),
                    step: SymExpr::Const(1),
                }],
                body: o_body,
            },
        );
        Ok(ResolvedVecSlice {
            tid: out_tid,
            prefix: Vec::new(),
            start_offset: None,
            extent: w_sym,
        })
    }

    fn emit_l2_norm(
        &mut self,
        x_slice: &ResolvedVecSlice,
        eps_expr: PureExpr,
        scale_opt: Option<PureExpr>,
        out: &mut ComputationBlock,
    ) -> Result<ResolvedVecSlice, LiftError> {
        let w_sym = x_slice.extent.clone();
        let out_tid = self.alloc_local_scratch(vec![w_sym.clone()], DType::F32, out);
        let s_wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let s_ax = self.builder.fresh_axis();
        let mut s_body = self.builder.new_block(s_wd);
        let (xv, xdt) = self.emit_vec_slice_load(x_slice, PureExpr::Axis(s_ax), &mut s_body);
        let xf = self.emit_let(self.ensure_f32(xv, xdt), DType::F32, &mut s_body);
        let sq_term = self.emit_let(
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Val(xf)),
                rhs: Box::new(PureExpr::Val(xf)),
                dtype: DType::F32,
            },
            DType::F32,
            &mut s_body,
        );
        s_body
            .yields
            .push(RegionValue::Scalar(PureExpr::Val(sq_term), DType::F32));
        let sq_v = self.builder.fresh_val();
        self.builder.push_stmt(
            out,
            Statement::Reduce {
                domain: s_wd,
                iter_domain: IterationDomain::Range {
                    axis: s_ax,
                    start: SymExpr::Const(0),
                    end: w_sym.clone(),
                    step: SymExpr::Const(1),
                },
                law: CertifiedLaw::Sum { dtype: DType::F32 },
                pre_prune_body: None,
                prune: None,
                element_body: s_body,
                outputs: vec![ReduceOutput::Scalar {
                    dst: sq_v,
                    dtype: DType::F32,
                }],
                exact_floor: false,
                precision_target: None,
            },
        );
        let inv_base = PureExpr::Math {
            op: PureMathOp::Rsqrt,
            args: vec![PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(sq_v)),
                rhs: Box::new(eps_expr),
                dtype: DType::F32,
            }],
            dtype: DType::F32,
        };
        let inv_e = match scale_opt {
            Some(sc) => PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(inv_base),
                rhs: Box::new(sc),
                dtype: DType::F32,
            },
            None => inv_base,
        };
        let inv_v = self.emit_let(inv_e, DType::F32, out);
        let n_wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let n_ax = self.builder.fresh_axis();
        let mut n_body = self.builder.new_block(n_wd);
        let (xv2, xdt2) = self.emit_vec_slice_load(x_slice, PureExpr::Axis(n_ax), &mut n_body);
        let xf2 = self.ensure_f32(xv2, xdt2);
        self.builder.push_scoped(&mut n_body, |scope| Statement::Store {
            scope,
            tensor: out_tid,
            indices: vec![PureExpr::Axis(n_ax)],
            value: PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(xf2),
                rhs: Box::new(PureExpr::Val(inv_v)),
                dtype: DType::F32,
            },
        });
        self.builder.push_stmt(
            out,
            Statement::SeqFor {
                domain: n_wd,
                axes: vec![IterationDomain::Range {
                    axis: n_ax,
                    start: SymExpr::Const(0),
                    end: w_sym.clone(),
                    step: SymExpr::Const(1),
                }],
                body: n_body,
            },
        );
        Ok(ResolvedVecSlice {
            tid: out_tid,
            prefix: Vec::new(),
            start_offset: None,
            extent: w_sym,
        })
    }

    /// Lower any vector-producing expression (head norm/rotary/layer_norm/l2_norm, vector cast,
    /// `encode`/`decode`, helper function returning a vector, static `if`, block, or view slice)
    /// into a `ResolvedVecSlice` backed by a real tensor or local scratch.
    fn try_lift_vector_expr(
        &mut self,
        expr: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<Option<ResolvedVecSlice>, LiftError> {
        match &expr.kind {
            ExprKind::Call {
                callee,
                type_args,
                args,
            } => {
                let fname = match &callee.kind {
                    ExprKind::Ident(n) => n.as_str(),
                    ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
                    _ => "",
                };
                match fname {
                    "fwht_256" if args.len() == 1 => {
                        return self.lift_fwht(&args[0], out).map(Some);
                    }
                    "norm_head" if args.len() == 3 => {
                        let Some(raw) = self.try_lift_vector_expr(&args[0], out)? else {
                            return Ok(None);
                        };
                        let (eps_e, eps_dt) = self.lift_expr(&args[2], out)?;
                        let eps_f = self.ensure_f32(eps_e, eps_dt);
                        return Ok(Some(self.emit_norm_head(&raw, &args[1], eps_f, false, out)?));
                    }
                    "rotate_head" if args.len() == 6 => {
                        let Some(inp) = self.try_lift_vector_expr(&args[0], out)? else {
                            return Ok(None);
                        };
                        let (sign_e, sign_dt) = self.lift_expr(&args[5], out)?;
                        let sign_f = self.ensure_f32(sign_e, sign_dt);
                        return Ok(Some(self.emit_rotate_head(
                            &inp,
                            type_args,
                            &args[1],
                            &args[2],
                            &args[3],
                            &args[4],
                            sign_f,
                            false,
                            out,
                        )?));
                    }
                    "prepare_head" if args.len() == 7 => {
                        if matches!(
                            type_args
                                .get(2)
                                .and_then(|ga| self.resolve_generic_const_arg(ga)),
                            Some(ConstValue::Bool(true))
                        ) {
                            return Err(LiftError::UnsupportedCall {
                                callee: "prepare_head (KEY_ROUNDING = true is not supported)"
                                    .into(),
                            });
                        }
                        let Some(raw) = self.try_lift_vector_expr(&args[0], out)? else {
                            return Ok(None);
                        };
                        let (eps_e, eps_dt) = self.lift_expr(&args[6], out)?;
                        let eps_f = self.ensure_f32(eps_e, eps_dt);
                        let normed = self.emit_norm_head(&raw, &args[1], eps_f, true, out)?;
                        let rotated = self.emit_rotate_head(
                            &normed,
                            type_args,
                            &args[2],
                            &args[3],
                            &args[4],
                            &args[5],
                            PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                            true,
                            out,
                        )?;
                        return Ok(Some(rotated));
                    }
                    "layer_norm" if args.len() == 4 => {
                        let Some(x_sl) = self.try_lift_vector_expr(&args[0], out)? else {
                            return Ok(None);
                        };
                        let (eps_e, eps_dt) = self.lift_expr(&args[3], out)?;
                        let eps_f = self.ensure_f32(eps_e, eps_dt);
                        return Ok(Some(
                            self.emit_layer_norm(&x_sl, &args[1], &args[2], eps_f, out)?,
                        ));
                    }
                    "l2_norm" if args.len() == 2 => {
                        let Some(x_sl) = self.try_lift_vector_expr(&args[0], out)? else {
                            return Ok(None);
                        };
                        let (eps_e, eps_dt) = self.lift_expr(&args[1], out)?;
                        let eps_f = self.ensure_f32(eps_e, eps_dt);
                        return Ok(Some(self.emit_l2_norm(&x_sl, eps_f, None, out)?));
                    }
                    "l2_norm_scaled" if args.len() == 3 => {
                        let Some(x_sl) = self.try_lift_vector_expr(&args[0], out)? else {
                            return Ok(None);
                        };
                        let (eps_e, eps_dt) = self.lift_expr(&args[1], out)?;
                        let eps_f = self.ensure_f32(eps_e, eps_dt);
                        let (sc_e, sc_dt) = self.lift_expr(&args[2], out)?;
                        let sc_f = self.ensure_f32(sc_e, sc_dt);
                        return Ok(Some(self.emit_l2_norm(&x_sl, eps_f, Some(sc_f), out)?));
                    }
                    "encode" | "decode" if args.len() == 1 => {
                        return self.try_lift_vector_expr(&args[0], out);
                    }
                    _ => {
                        // Vector cast `A(vec)` / `f32(vec)` when the argument is a vector slice.
                        if args.len() == 1
                            && (self.reprs.contains_key(fname) || DType::from_name(fname).is_some())
                        {
                            if let Some(src) = self.try_resolve_vec_slice(&args[0], out)? {
                                let dst_dt = self
                                    .reprs
                                    .get(fname)
                                    .and_then(|&r| match registry::representation_info(r).kind {
                                        RepresentationKind::Dense(dt) => Some(dt),
                                        _ => None,
                                    })
                                    .or_else(|| DType::from_name(fname))
                                    .unwrap_or(DType::F32);
                                let src_dt = self
                                    .tensor_dtypes
                                    .get(&src.tid)
                                    .copied()
                                    .unwrap_or(DType::F32);
                                if src_dt == dst_dt {
                                    return Ok(Some(src));
                                }
                                let out_tid =
                                    self.alloc_local_scratch(vec![src.extent.clone()], dst_dt, out);
                                self.emit_copy_vec_slice(&src, out_tid, dst_dt, out)?;
                                return Ok(Some(ResolvedVecSlice {
                                    tid: out_tid,
                                    prefix: Vec::new(),
                                    start_offset: None,
                                    extent: src.extent,
                                }));
                            }
                        }
                        // Module helper function returning a shaped vector (e.g. `prepare_encode_key`).
                        if let Some(decl) = self.module_fn_decls.get(fname).cloned() {
                            if matches!(
                                decl.return_spec,
                                Some(seismic_lang::program::ast::ReturnSpec::Single {
                                    ty: TypeExpr::Shaped { .. },
                                    ..
                                })
                            ) {
                                return self.inline_module_fn(
                                    fname, &decl, type_args, args, out,
                                    |this, tail, out| match tail {
                                        Some(expr) => this.try_lift_vector_expr(expr, out),
                                        None => Ok(None),
                                    },
                                );
                            }
                        }
                        Ok(None)
                    }
                }
            }
            ExprKind::If {
                cond,
                then_branch,
                else_branch: Some(eb),
            } => {
                let (c_expr, _) = self.lift_expr(cond, out)?;
                if let Some(taken) = self.eval_static_bool(&c_expr) {
                    if taken {
                        for s in &then_branch.stmts {
                            self.lift_stmt(s, out)?;
                        }
                        if let Some(tail) = &then_branch.tail {
                            return self.try_lift_vector_expr(tail, out);
                        }
                        return Ok(None);
                    } else {
                        return self.try_lift_vector_expr(eb, out);
                    }
                }
                Ok(None)
            }
            ExprKind::IfLet {
                pat,
                scrutinee,
                then_branch,
                else_branch,
            } => {
                if let ExprKind::Ident(port_name) = &scrutinee.kind {
                    if let Some(&present) = self.optional_ports.get(port_name) {
                        if present {
                            let prev_tensors = self.tensors.clone();
                            if let Some(&tid) = self.tensors.get(port_name) {
                                let mut names = Vec::new();
                                collect_pat_names(pat, &mut names);
                                if let Some(bound) = names.first() {
                                    self.tensors.insert(bound.clone(), tid);
                                }
                            }
                            for s in &then_branch.stmts {
                                self.lift_stmt(s, out)?;
                            }
                            let res = if let Some(tail) = &then_branch.tail {
                                self.try_lift_vector_expr(tail, out)?
                            } else {
                                None
                            };
                            self.tensors = prev_tensors;
                            return Ok(res);
                        } else if let Some(eb) = else_branch {
                            return self.try_lift_vector_expr(eb, out);
                        }
                    }
                }
                Ok(None)
            }
            ExprKind::Block(b) => {
                for s in &b.stmts {
                    self.lift_stmt(s, out)?;
                }
                if let Some(tail) = &b.tail {
                    self.try_lift_vector_expr(tail, out)
                } else {
                    Ok(None)
                }
            }
            _ => self.try_resolve_vec_slice(expr, out),
        }
    }

    fn ensure_f32(&self, expr: PureExpr, dt: DType) -> PureExpr {
        if dt == DType::F32 {
            expr
        } else {
            PureExpr::Cast {
                arg: Box::new(expr),
                from: dt,
                to: DType::F32,
            }
        }
    }

    fn ensure_u32(&self, expr: PureExpr, dt: DType) -> PureExpr {
        if dt == DType::U32 {
            expr
        } else if dt == DType::F32 {
            PureExpr::Bitcast {
                arg: Box::new(expr),
                to: DType::U32,
            }
        } else {
            PureExpr::Cast {
                arg: Box::new(expr),
                from: dt,
                to: DType::U32,
            }
        }
    }

    fn build_softplus_f32(x: PureExpr) -> PureExpr {
        let pos = PureExpr::Math {
            op: PureMathOp::Max,
            args: vec![
                x.clone(),
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            ],
            dtype: DType::F32,
        };
        let neg_abs = PureExpr::Unary {
            op: LangUnaryOp::Neg,
            arg: Box::new(PureExpr::Math {
                op: PureMathOp::Abs,
                args: vec![x],
                dtype: DType::F32,
            }),
            dtype: DType::F32,
        };
        let log1p = PureExpr::Math {
            op: PureMathOp::Log,
            args: vec![PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                rhs: Box::new(PureExpr::Math {
                    op: PureMathOp::Exp,
                    args: vec![neg_abs],
                    dtype: DType::F32,
                }),
                dtype: DType::F32,
            }],
            dtype: DType::F32,
        };
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(pos),
            rhs: Box::new(log1p),
            dtype: DType::F32,
        }
    }

    fn emit_popcnt_u32(&mut self, x: PureExpr, out: &mut ComputationBlock) -> PureExpr {
        // Branchless SWAR 32-bit popcnt (overflow-free, exact for all u32).
        let x0 = self.emit_let(x, DType::U32, out);
        let s1 = PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(PureExpr::Val(x0)),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::BitAnd,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(x0)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                    dtype: DType::U32,
                }),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0x5555_5555u32))),
                dtype: DType::U32,
            }),
            dtype: DType::U32,
        };
        let x1 = self.emit_let(s1, DType::U32, out);
        let s2 = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::BitAnd,
                lhs: Box::new(PureExpr::Val(x1)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0x3333_3333u32))),
                dtype: DType::U32,
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::BitAnd,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(x1)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(2))),
                    dtype: DType::U32,
                }),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0x3333_3333u32))),
                dtype: DType::U32,
            }),
            dtype: DType::U32,
        };
        let x2 = self.emit_let(s2, DType::U32, out);
        let s3 = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(x2)),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(x2)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(4))),
                    dtype: DType::U32,
                }),
                dtype: DType::U32,
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0x0F0F_0F0Fu32))),
            dtype: DType::U32,
        };
        let x3 = self.emit_let(s3, DType::U32, out);
        let x4 = self.emit_let(
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(x3)),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(x3)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(8))),
                    dtype: DType::U32,
                }),
                dtype: DType::U32,
            },
            DType::U32,
            out,
        );
        let x5 = self.emit_let(
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(x4)),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(x4)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(16))),
                    dtype: DType::U32,
                }),
                dtype: DType::U32,
            },
            DType::U32,
            out,
        );
        PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(PureExpr::Val(x5)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0x3Fu32))),
            dtype: DType::U32,
        }
    }

    fn emit_philox_hash_u32(&mut self, words: &[PureExpr], out: &mut ComputationBlock) -> PureExpr {
        // Deterministic Philox-inspired 32-bit bijective mixer over all input words.
        let mut h = self.emit_let(
            PureExpr::Const(ReferenceScalar::U32(0x9E37_79B9u32)),
            DType::U32,
            out,
        );
        for w in words {
            let xored = PureExpr::Binary {
                op: PureBinaryOp::BitXor,
                lhs: Box::new(PureExpr::Val(h)),
                rhs: Box::new(w.clone()),
                dtype: DType::U32,
            };
            let v0 = self.emit_let(xored, DType::U32, out);
            let shifted1 = PureExpr::Binary {
                op: PureBinaryOp::BitXor,
                lhs: Box::new(PureExpr::Val(v0)),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(v0)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(16))),
                    dtype: DType::U32,
                }),
                dtype: DType::U32,
            };
            let v1 = self.emit_let(shifted1, DType::U32, out);
            let mul1 = PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Val(v1)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0xD251_1F53u32))),
                dtype: DType::U32,
            };
            let mixed = self.emit_let(mul1, DType::U32, out);
            let shifted2 = PureExpr::Binary {
                op: PureBinaryOp::BitXor,
                lhs: Box::new(PureExpr::Val(mixed)),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(mixed)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(13))),
                    dtype: DType::U32,
                }),
                dtype: DType::U32,
            };
            h = self.emit_let(shifted2, DType::U32, out);
        }
        PureExpr::Val(h)
    }

    fn emit_gumbel_from_u32(&mut self, h: PureExpr, out: &mut ComputationBlock) -> PureExpr {
        let u = self.emit_let(super::prune::uniform(h), DType::F32, out);
        super::prune::gumbel(PureExpr::Val(u))
    }

    fn lift_method_call(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        // An explicit constructor supplies its own presence. Evaluate the
        // payload once, including its checks, even for a presence-only query.
        if args.is_empty() && matches!(method, "unwrap" | "is_some" | "is_none") {
            if let Some(payload) = some_payload(receiver) {
                let value = self.lift_expr(payload, out)?;
                return if method == "unwrap" {
                    Ok(value)
                } else {
                    Ok((PureExpr::Const(ReferenceScalar::Bool(method == "is_some")), DType::Bool))
                };
            }
        }
        if let ExprKind::Ident(rname) = &receiver.kind {
            if method == "signal" {
                if let Some(&ring) = self.rings.get(rname) {
                    let lease_out = self.emit_ring_signal(ring, args, out)?;
                    // Expression-position `ring.signal(...)` (e.g. `Some(ring.signal(...))` returned
                    // from a producer entry) hands the InFlight lease off to the caller.
                    self.builder.add_lease_return(lease_out);
                    return Ok((
                        PureExpr::Const(ReferenceScalar::U32(lease_out.0)),
                        DType::U32,
                    ));
                }
            } else if method == "peek" {
                if let Some(&ring) = self.rings.get(rname) {
                    let status_out = self.emit_ring_peek(ring, args, out)?;
                    return Ok((PureExpr::Val(status_out), DType::U64));
                }
            } else if method == "retire" {
                let (lease_in, ring) = self.leases.remove(rname).ok_or_else(|| {
                    LiftError::InvalidRingOp {
                        reason: format!("`{rname}.retire()` called on unknown or consumed lease"),
                    }
                })?;
                self.builder.push_scoped(out, |scope| Statement::RingRetire {
                    scope,
                    ring,
                    lease_in,
                });
                return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
            } else if method == "drain_and_retire" || method == "drain" {
                let (lease_in, ring) = self.leases.remove(rname).ok_or_else(|| {
                    LiftError::InvalidRingOp {
                        reason: format!("`{rname}.{method}()` called on unknown or consumed lease"),
                    }
                })?;
                self.builder.push_scoped(out, |scope| Statement::RingDrain {
                    scope,
                    ring,
                    lease_in,
                });
                return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
            } else if method == "view" && args.is_empty() {
                if let Some(views) = self.lease_views.get(rname) {
                    let handle = views.first().map(|t| t.0).unwrap_or_else(|| {
                        self.leases.get(rname).map(|(l, _)| l.0).unwrap_or(0)
                    });
                    return Ok((PureExpr::Const(ReferenceScalar::U32(handle)), DType::U32));
                }
                if let Some(&(lease_id, _)) = self.leases.get(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::U32(lease_id.0)), DType::U32));
                }
                if let Some(&ax) = self.axes.get(rname) {
                    return Ok((PureExpr::Axis(ax), DType::I32));
                }
                return Err(LiftError::InvalidRingOp {
                    reason: format!("`{rname}.view()` called on unknown or non-ready lease"),
                });
            } else if method == "meta" && args.is_empty() {
                if let Some(&ax) = self.axes.get(rname) {
                    return Ok((PureExpr::Axis(ax), DType::I32));
                }
                if let Some(&(lease_id, _)) = self.leases.get(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::U32(lease_id.0)), DType::U32));
                }
                return Err(LiftError::InvalidRingOp {
                    reason: format!("`{rname}.meta()` called on unknown stream item or lease"),
                });
            } else if method == "unwrap" && args.is_empty() {
                if self.optional_ports.get(rname) == Some(&false) {
                    return Err(LiftError::UnknownTensor(format!(
                        "cannot unwrap absent optional port `{rname}`"
                    )));
                }
                if let Some(&tid) = self.tensors.get(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::U32(tid.0)), DType::U32));
                }
                if let Some(pres) = self.option_presence.get(rname).cloned() {
                    self.check(pres, CheckReason::MissingValue, out);
                    return self.lift_expr(receiver, out);
                }
            } else if method == "is_some" && args.is_empty() {
                if let Some(&present) = self.optional_ports.get(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::Bool(present)), DType::Bool));
                }
                if let Some(pres) = self.option_presence.get(rname).cloned() {
                    return Ok((pres, DType::Bool));
                }
                if self.tensors.contains_key(rname) || self.view_slices.contains_key(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::Bool(true)), DType::Bool));
                }
            } else if method == "is_none" && args.is_empty() {
                if let Some(&present) = self.optional_ports.get(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::Bool(!present)), DType::Bool));
                }
                if let Some(pres) = self.option_presence.get(rname).cloned() {
                    return Ok((
                        PureExpr::Unary {
                            op: LangUnaryOp::Not,
                            arg: Box::new(pres),
                            dtype: DType::Bool,
                        },
                        DType::Bool,
                    ));
                }
                if self.tensors.contains_key(rname) || self.view_slices.contains_key(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::Bool(false)), DType::Bool));
                }
            }
        }
        if (method == "is_some" || method == "is_none") && args.is_empty() {
            let (val, dt) = self.lift_expr(receiver, out)?;
            if dt == DType::Bool {
                if method == "is_some" {
                    return Ok((val, DType::Bool));
                }
                return Ok((
                    PureExpr::Unary {
                        op: LangUnaryOp::Not,
                        arg: Box::new(val),
                        dtype: DType::Bool,
                    },
                    DType::Bool,
                ));
            }
            let op = if method == "is_some" { PureBinaryOp::Ne } else { PureBinaryOp::Eq };
            let absent = PureExpr::Const(option_word_sentinel(dt)?);
            return Ok((refinement::predicate(op, val, absent), DType::Bool));
        }
        if method == "len" && args.is_empty() {
            let (e, dt) = self.lift_expr(receiver, out)?;
            if dt == DType::U64 {
                return Ok((range::length(e), DType::U32));
            }
            return Ok((e, dt));
        }
        if method == "enumerate" || method == "flatten" {
            return self.lift_expr(receiver, out);
        }
        if method == "unwrap" && args.is_empty() {
            let (value, dt) = self.lift_expr(receiver, out)?;
            let absent = PureExpr::Const(option_word_sentinel(dt)?);
            self.check(refinement::predicate(PureBinaryOp::Ne, value.clone(), absent), CheckReason::MissingValue, out);
            if let PureExpr::Val(id) = value {
                let (payload, dt) = self.present_payload(id, dt, out);
                return Ok((PureExpr::Val(payload), dt));
            }
            return Ok((value, dt));
        }
        Err(LiftError::UnsupportedCall {
            callee: format!(".{method}()"),
        })
    }

    fn lift_if(
        &mut self,
        cond: &Expr,
        then_branch: &Block,
        else_branch: Option<&Expr>,
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        let (c_expr, _) = self.lift_expr(cond, out)?;

        // Static boolean specialization: if `cond` resolves statically (e.g. `present && !absent`
        // from an optional port's `.is_some()` / `.is_none()`), lift ONLY the taken branch so
        // dead `.unwrap()` arms on absent optional ports are never emitted.
        if let Some(taken) = self.eval_static_bool(&c_expr) {
            if taken {
                let scalars_before = self.scalars.clone();
                let mut assigned_outer = BTreeSet::new();
                collect_assigned_scalars_in_block(
                    then_branch,
                    &scalars_before,
                    &BTreeSet::new(),
                    &mut assigned_outer,
                );
                let res = self.lift_block_into(then_branch, out)?;
                self.commit_scoped_scalar_updates(scalars_before, &assigned_outer);
                return Ok(res.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)));
            }
            if let Some(eb) = else_branch {
                let scalars_before = self.scalars.clone();
                let mut assigned_outer = BTreeSet::new();
                collect_assigned_scalars_in_expr(
                    eb,
                    &scalars_before,
                    &BTreeSet::new(),
                    &mut assigned_outer,
                );
                let res = self.lift_expr(eb, out)?;
                self.commit_scoped_scalar_updates(scalars_before, &assigned_outer);
                return Ok(res);
            }
            return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
        }

        let then_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);
        let else_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);

        let leases_before = self.leases.clone();
        let scalars_before = self.scalars.clone();
        let mut assigned_outer = BTreeSet::new();
        collect_assigned_scalars_in_block(
            then_branch,
            &scalars_before,
            &BTreeSet::new(),
            &mut assigned_outer,
        );
        if let Some(eb) = else_branch {
            collect_assigned_scalars_in_expr(
                eb,
                &scalars_before,
                &BTreeSet::new(),
                &mut assigned_outer,
            );
        }

        let previous = self.take_contribution();
        let mut tb = self.builder.new_block(then_wd);
        let t_res = self.lift_true_arm(&c_expr, then_branch, &mut tb)?;
        let then_values = self.take_contribution();
        let leases_after_then = self.leases.clone();
        let scalars_after_then = self.scalars.clone();

        self.leases = leases_before;
        self.scalars = scalars_before.clone();
        let mut eb = self.builder.new_block(else_wd);
        let e_res = match else_branch {
            Some(e) => Some(self.lift_expr(e, &mut eb)?),
            None => None,
        };
        let leases_after_else = self.leases.clone();
        let scalars_after_else = self.scalars.clone();

        // Linear lease merge: a lease remains live after `if` only if it was NOT consumed in either arm.
        self.leases = leases_after_then
            .into_iter()
            .filter(|(k, _)| leases_after_else.contains_key(k))
            .collect();

        let mut joins = Vec::new();
        self.merge_contributions(previous, then_values, &mut joins)?;
        let res = if let (Some(left), Some(right)) = (t_res, e_res) {
            let joined = self.join_scalar(left, right, &mut joins);
            if let (PureExpr::Val(id), DType::F32) = &joined {
                let (_, RegionValue::Scalar(a, _), RegionValue::Scalar(b, _)) =
                    joins.last().expect("new scalar join") else { unreachable!() };
                self.refinements.record_float_join(*id, &c_expr, a, b);
            }
            joined
        } else {
            (PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)
        };
        self.merge_branch_scalars(
            &scalars_before,
            &scalars_after_then,
            &scalars_after_else,
            &assigned_outer,
            &mut joins,
        );
        // Compare-and-pick between already available F32 operands. The
        // exact-scope tail may have bound one identity Let. Neither arm
        // may issue work or have any other observable effect. Preserve
        // ordered comparison and operand bits, including NaNs and -0.
        if let (
            PureExpr::Binary { op: PureBinaryOp::Lt | PureBinaryOp::Gt, lhs, rhs, .. },
            [(RegionParam::Scalar(dst, DType::F32), RegionValue::Scalar(yes, DType::F32),
                RegionValue::Scalar(no, DType::F32))],
        ) = (&c_expr, joins.as_slice()) {
            let picks = |block: &ComputationBlock, value: &PureExpr, operand: &PureExpr| {
                block.local_scratches.is_empty()
                    && matches!(operand, PureExpr::Val(_) | PureExpr::Const(ReferenceScalar::F32(_)))
                    && match block.stmts.as_slice() {
                        [] => value == operand,
                        [(_, Statement::Let { dst, expr, dtype: DType::F32 })] =>
                            value == &PureExpr::Val(*dst) && expr == operand,
                        _ => false,
                    }
            };
            if picks(&tb, yes, rhs) && picks(&eb, no, lhs) {
                self.builder.push_stmt(out, Statement::Let {
                    dst: *dst, dtype: DType::F32,
                    expr: PureExpr::Select {
                        cond: Box::new(c_expr.clone()), then_val: rhs.clone(),
                        else_val: lhs.clone(), dtype: DType::F32,
                    },
                });
                return Ok(res);
            }
        }
        self.builder.push_stmt(
            out,
            Statement::If {
                cond: c_expr,
                then_block: tb,
                else_block: eb,
                joins,
            },
        );
        Ok(res)
    }

    fn pattern_input(&mut self, input: &Expr, out: &mut ComputationBlock) -> Result<PatternInput, LiftError> {
        let (payload, presence) = if let Some(payload) = some_payload(input) {
            (payload, Some(PureExpr::Const(ReferenceScalar::Bool(true))))
        } else {
            let tag = match &input.kind {
                ExprKind::Ident(name) => self.option_presence.get(name).cloned(),
                _ => None,
            };
            (input, tag)
        };
        let (expr, dtype) = self.lift_expr(payload, out)?;
        Ok(PatternInput { value: self.emit_let(expr, dtype, out), dtype, presence })
    }

    /// Split a pattern into staged aliases and run-time tags. A view's
    /// presence is static, while each indexed Option<Index> is an independent
    /// load whose value and presence must both survive destructuring.
    fn if_let_inputs<'p>(
        &mut self,
        pat: &'p Pat,
        input: &Expr,
        views: &mut Vec<(String, TensorId)>,
        scalars: &mut Vec<(&'p Pat, PatternInput)>,
        out: &mut ComputationBlock,
    ) -> Result<bool, LiftError> {
        if let (Pat::Tuple(pats, _), ExprKind::Tuple(inputs)) = (pat, &input.kind) {
            if pats.len() != inputs.len() {
                return Err(LiftError::UnsupportedExpr {
                    context: "if let tuple arity".into(),
                    kind: format!("{} patterns for {} inputs", pats.len(), inputs.len()),
                });
            }
            let mut matches = true;
            for (part, value) in pats.iter().zip(inputs) {
                matches &= self.if_let_inputs(part, value, views, scalars, out)?;
            }
            return Ok(matches);
        }
        let view = match &input.kind {
            ExprKind::Ident(name) => Some(name.clone()),
            _ => view_field_of(input),
        };
        if let Some(name) = view {
            if let Some(&tid) = self.tensors.get(&name) {
                let binding = match pat {
                    Pat::None(_) => return Ok(false),
                    Pat::Some(inner, _) => inner.as_ref(),
                    other => other,
                };
                if let Pat::Ident(alias, _) = binding {
                    views.push((alias.clone(), tid));
                }
                return Ok(true);
            }
            if self.optional_ports.get(&name) == Some(&false) {
                return Ok(matches!(pat, Pat::None(_) | Pat::Wildcard(_)));
            }
        }
        scalars.push((pat, self.pattern_input(input, out)?));
        Ok(true)
    }

    fn lift_if_let(
        &mut self,
        pat: &Pat,
        scrutinee: &Expr,
        then_branch: &Block,
        else_branch: Option<&Expr>,
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        // Case 1: Staged optional linear lease (`if let Some(st) = site_ticket { ... }`).
        // Monomorphization only keeps present optional ports, so the lease is statically live:
        // consume it linearly into `then_branch` (NEVER restore `self.leases` after!).
        if let ExprKind::Ident(sname) = &scrutinee.kind {
            if let Some((lid, rid)) = self.leases.remove(sname) {
                let prev_scalars = self.scalars.clone();
                let mut pat_shadowed = BTreeSet::new();
                insert_pat_names(pat, &mut pat_shadowed);
                let mut assigned_outer = BTreeSet::new();
                collect_assigned_scalars_in_block(
                    then_branch,
                    &prev_scalars,
                    &pat_shadowed,
                    &mut assigned_outer,
                );
                match pat {
                    Pat::Some(inner, _) => {
                        if let Pat::Ident(bname, _) = inner.as_ref() {
                            self.leases.insert(bname.clone(), (lid, rid));
                        }
                    }
                    Pat::Ident(bname, _) => {
                        self.leases.insert(bname.clone(), (lid, rid));
                    }
                    _ => {}
                }
                let t_res = self.lift_block_into(then_branch, out)?;
                self.commit_scoped_scalar_updates(prev_scalars, &assigned_outer);
                return Ok(
                    t_res.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32))
                );
            }
        }

        let mut views = Vec::new();
        let mut scalars = Vec::new();
        if !self.if_let_inputs(pat, scrutinee, &mut views, &mut scalars, out)? {
            return match else_branch {
                Some(eb) => self.lift_expr(eb, out),
                None => Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)),
            };
        }
        let prev_tensors = (!views.is_empty()).then(|| self.tensors.clone());
        self.tensors.extend(views);

        // A tuple of Some(_) tests presence without binding any aliases.
        // Empty scalar inputs mean the entire guard was resolved at staging.
        if scalars.is_empty() {
            let prev_scalars = self.scalars.clone();
            let mut pat_shadowed = BTreeSet::new();
            insert_pat_names(pat, &mut pat_shadowed);
            let mut assigned_outer = BTreeSet::new();
            collect_assigned_scalars_in_block(
                then_branch,
                &prev_scalars,
                &pat_shadowed,
                &mut assigned_outer,
            );
            let result = self.lift_block_into(then_branch, out)?;
            if let Some(previous) = prev_tensors {
                self.tensors = previous;
            }
            self.commit_scoped_scalar_updates(prev_scalars, &assigned_outer);
            return Ok(result.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)));
        }

        let guards = scalars.iter().map(|(part, input)| {
            build_pattern_cond(part, input, &self.consts, self.module_enums)
        }).collect::<Result<Vec<_>, _>>()?;
        let cond = conjoin_guards(&guards);

        let then_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);
        let else_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);

        let prev_scalars = self.scalars.clone();
        let leases_before = self.leases.clone();
        let mut pat_shadowed = BTreeSet::new();
        insert_pat_names(pat, &mut pat_shadowed);
        let mut assigned_outer = BTreeSet::new();
        collect_assigned_scalars_in_block(
            then_branch,
            &prev_scalars,
            &pat_shadowed,
            &mut assigned_outer,
        );
        if let Some(eb) = else_branch {
            collect_assigned_scalars_in_expr(
                eb,
                &prev_scalars,
                &BTreeSet::new(),
                &mut assigned_outer,
            );
        }

        let previous = self.take_contribution();
        let mut tb = self.builder.new_block(then_wd);
        for (part, input) in &scalars {
            self.bind_pattern_in_block(part, input.value, input.dtype, &mut tb);
        }
        let t_res = self.lift_block_into(then_branch, &mut tb)?;
        let then_values = self.take_contribution();
        let leases_after_then = self.leases.clone();
        let scalars_after_then = self.scalars.clone();

        if let Some(previous) = prev_tensors {
            self.tensors = previous;
        }
        self.scalars = prev_scalars.clone();
        self.leases = leases_before;

        let mut eb = self.builder.new_block(else_wd);
        let e_res = match else_branch {
            Some(e) => Some(self.lift_expr(e, &mut eb)?),
            None => None,
        };
        let leases_after_else = self.leases.clone();
        let scalars_after_else = self.scalars.clone();

        self.leases = leases_after_then
            .into_iter()
            .filter(|(k, _)| leases_after_else.contains_key(k))
            .collect();

        let mut joins = Vec::new();
        self.merge_contributions(previous, then_values, &mut joins)?;
        let res = if let (Some(left), Some(right)) = (t_res, e_res) {
            self.join_scalar(left, right, &mut joins)
        } else {
            (PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)
        };
        self.merge_branch_scalars(
            &prev_scalars,
            &scalars_after_then,
            &scalars_after_else,
            &assigned_outer,
            &mut joins,
        );
        self.builder.push_stmt(
            out,
            Statement::If {
                cond,
                then_block: tb,
                else_block: eb,
                joins,
            },
        );
        Ok(res)
    }

    fn lift_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        // 1. `match outcome { Ready(r) => ..., TimedOut(d) => ..., Cancelled(d) => ... }`
        if let ExprKind::Ident(oname) = &scrutinee.kind {
            if let Some(ps) = self.pending_streams.remove(oname) {
                return self.emit_ring_stream(ps, arms, out);
            }
        }
        // 2. `match ticket.await([timeout]) { Ready(r) => ..., TimedOut(d) => ..., Cancelled(d) => ... }`
        if let ExprKind::MethodCall {
            receiver,
            method,
            args,
        } = &scrutinee.kind
        {
            if method == "await" {
                if let ExprKind::Ident(tname) = &receiver.kind {
                    if let Some((lease_in, ring)) = self.leases.remove(tname) {
                        let timeout_cycles = match args.first() {
                            Some(a) => Some(self.lift_expr(a, out)?.0),
                            None => None,
                        };
                        return self.emit_ring_await(ring, lease_in, timeout_cycles, arms, out);
                    }
                }
            }
        }

        // 2b. Static const-enum match resolution (e.g. inside inlined helpers with `const ELEM: Enum`).
        if let ExprKind::Ident(cname) = &scrutinee.kind {
            if let Some(ConstValue::EnumVariant { enum_name, ordinal }) = self.consts.get(cname) {
                if let Some(vname) = self
                    .module_enums
                    .get(enum_name)
                    .and_then(|decl| decl.variants.get(*ordinal as usize).map(|v| &v.name))
                {
                    for arm in arms {
                        let matched = match &arm.pat {
                            Pat::Wildcard(_) | Pat::Ident(_, _) => true,
                            Pat::Variant { path, .. } => {
                                path.last().map(String::as_str) == Some(vname.as_str())
                            }
                            _ => false,
                        };
                        if matched {
                            return self.lift_expr(&arm.body, out);
                        }
                    }
                }
            }
        }

        // 3. General value/enum match: lower ALL arms into a right-nested `Statement::If` chain
        // with real tag dispatch and per-arm pattern bindings (NEVER delete arms 1..N!).
        if arms.is_empty() {
            return Err(LiftError::UnsupportedExpr {
                context: "Match".into(),
                kind: "match with zero arms".into(),
            });
        }
        let input = self.pattern_input(scrutinee, out)?;
        let mut values = self.lower_match_arms(&input, arms, 0, false, out)?;
        let Some(RegionValue::Scalar(expr, dt)) = values.pop() else {
            unreachable!("scalar match has one scalar result");
        };
        Ok((expr, dt))
    }

    fn match_values(
        &mut self,
        expr: &Expr,
        tuple: bool,
        out: &mut ComputationBlock,
    ) -> Result<Vec<RegionValue>, LiftError> {
        if !tuple {
            let (value, dt) = self.lift_expr(expr, out)?;
            return Ok(vec![RegionValue::Scalar(value, dt)]);
        }
        if let ExprKind::Block(block) = &expr.kind {
            for stmt in &block.stmts {
                self.lift_stmt(stmt, out)?;
            }
            if let Some(tail) = &block.tail {
                return self.match_values(tail, true, out);
            }
        }
        self.tuple_value(expr, out)?.ok_or_else(|| LiftError::UnsupportedExpr {
            context: "tuple match arm".into(),
            kind: format!("{:?}", expr.kind),
        })
    }

    fn lower_match_arms(
        &mut self,
        input: &PatternInput,
        arms: &[MatchArm],
        arm_idx: usize,
        tuple: bool,
        out: &mut ComputationBlock,
    ) -> Result<Vec<RegionValue>, LiftError> {
        let arm = arms.get(arm_idx).ok_or_else(|| LiftError::UnsupportedExpr {
            context: "match".into(),
            kind: "match with zero arms".into(),
        })?;
        let is_last = arm_idx + 1 == arms.len();
        let is_irrefutable = matches!(arm.pat, Pat::Wildcard(_) | Pat::Ident(_, _));

        if is_last || is_irrefutable {
            let prev_scalars = self.scalars.clone();
            let mut pat_shadowed = BTreeSet::new();
            insert_pat_names(&arm.pat, &mut pat_shadowed);
            let mut assigned_outer = BTreeSet::new();
            collect_assigned_scalars_in_expr(
                &arm.body,
                &prev_scalars,
                &pat_shadowed,
                &mut assigned_outer,
            );
            self.bind_pattern_in_block(&arm.pat, input.value, input.dtype, out);
            let res = self.match_values(&arm.body, tuple, out)?;
            self.commit_scoped_scalar_updates(prev_scalars, &assigned_outer);
            return Ok(res);
        }

        let cond = build_pattern_cond(&arm.pat, input, &self.consts, self.module_enums)?;
        let then_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);
        let else_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);

        let prev_scalars = self.scalars.clone();
        let leases_before = self.leases.clone();
        let mut assigned_outer = BTreeSet::new();
        {
            let mut pat_shadowed = BTreeSet::new();
            insert_pat_names(&arm.pat, &mut pat_shadowed);
            collect_assigned_scalars_in_expr(
                &arm.body,
                &prev_scalars,
                &pat_shadowed,
                &mut assigned_outer,
            );
            for rest_arm in &arms[arm_idx + 1..] {
                let mut rest_shadowed = BTreeSet::new();
                insert_pat_names(&rest_arm.pat, &mut rest_shadowed);
                collect_assigned_scalars_in_expr(
                    &rest_arm.body,
                    &prev_scalars,
                    &rest_shadowed,
                    &mut assigned_outer,
                );
            }
        }

        let mut tb = self.builder.new_block(then_wd);
        self.bind_pattern_in_block(&arm.pat, input.value, input.dtype, &mut tb);
        let then_values = self.match_values(&arm.body, tuple, &mut tb)?;
        let leases_after_then = self.leases.clone();
        let scalars_after_then = self.scalars.clone();

        self.scalars = prev_scalars.clone();
        self.leases = leases_before;

        let mut eb = self.builder.new_block(else_wd);
        let else_values = self.lower_match_arms(input, arms, arm_idx + 1, tuple, &mut eb)?;
        let leases_after_else = self.leases.clone();
        let scalars_after_else = self.scalars.clone();

        self.leases = leases_after_then
            .into_iter()
            .filter(|(k, _)| leases_after_else.contains_key(k))
            .collect();

        if then_values.len() != else_values.len() {
            return Err(LiftError::UnsupportedExpr {
                context: "tuple match".into(),
                kind: "arms have different arity".into(),
            });
        }
        let mut joins = Vec::with_capacity(then_values.len());
        let mut results = Vec::with_capacity(then_values.len());
        for (then_value, else_value) in then_values.into_iter().zip(else_values) {
            let (RegionValue::Scalar(tv, dt), RegionValue::Scalar(ev, other_dt)) =
                (then_value, else_value)
            else {
                return Err(LiftError::UnsupportedExpr {
                    context: "match".into(),
                    kind: "non-scalar field cannot be joined as a register".into(),
                });
            };
            let (value, dtype) = self.join_scalar((tv, dt), (ev, other_dt), &mut joins);
            results.push(RegionValue::Scalar(value, dtype));
        }
        self.merge_branch_scalars(
            &prev_scalars,
            &scalars_after_then,
            &scalars_after_else,
            &assigned_outer,
            &mut joins,
        );
        self.builder.push_stmt(
            out,
            Statement::If {
                cond,
                then_block: tb,
                else_block: eb,
                joins,
            },
        );
        Ok(results)
    }

    fn bind_pattern_in_block(
        &mut self,
        pat: &Pat,
        scr_val: ValId,
        scr_dt: DType,
        block: &mut ComputationBlock,
    ) {
        match pat {
            Pat::Wildcard(_) | Pat::None(_) => {}
            Pat::Ident(name, _) => {
                self.scalars.insert(name.clone(), (scr_val, scr_dt));
            }
            Pat::Some(inner, _) => {
                let (payload, dt) = self.present_payload(scr_val, scr_dt, block);
                self.bind_pattern_in_block(inner, payload, dt, block);
            }
            Pat::Tuple(ps, _) => {
                for p in ps {
                    self.bind_pattern_in_block(p, scr_val, scr_dt, block);
                }
            }
            Pat::Variant { path, fields, .. } => {
                let vname = path.last().map(String::as_str).unwrap_or("");
                match fields {
                    VariantPatFields::Unit => {}
                    VariantPatFields::Tuple(ps) => {
                        if let Some(base) = index_variant_base(path, self.module_enums) {
                            let decoded = self.emit_let(
                                index_variant_value(base, PureExpr::Val(scr_val), scr_dt),
                                DType::I32,
                                block,
                            );
                            for p in ps {
                                self.bind_pattern_in_block(p, decoded, DType::I32, block);
                            }
                        } else {
                            for p in ps {
                                self.bind_pattern_in_block(p, scr_val, scr_dt, block);
                            }
                        }
                    }
                    VariantPatFields::Struct(named) => {
                        for (fname, sub_pat) in named {
                            let bind_name = match sub_pat {
                                Some(Pat::Ident(n, _)) => n.clone(),
                                _ => fname.clone(),
                            };
                            if vname == "Answered" && fname == "staged" {
                                let shifted = PureExpr::Binary {
                                    op: PureBinaryOp::Shr,
                                    lhs: Box::new(PureExpr::Val(scr_val)),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(PeekStatus::STAGED_SHIFT.into()))),
                                    dtype: DType::U64,
                                };
                                let masked = PureExpr::Binary {
                                    op: PureBinaryOp::BitAnd,
                                    lhs: Box::new(shifted),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(0xFFFF))),
                                    dtype: DType::U64,
                                };
                                let v = self.emit_let(
                                    PureExpr::Cast {
                                        arg: Box::new(masked),
                                        from: DType::U64,
                                        to: DType::U32,
                                    },
                                    DType::U32,
                                    block,
                                );
                                self.scalars.insert(bind_name, (v, DType::U32));
                            } else if vname == "Answered" && fname == "followed" {
                                let shifted = PureExpr::Binary {
                                    op: PureBinaryOp::Shr,
                                    lhs: Box::new(PureExpr::Val(scr_val)),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(PeekStatus::FOLLOWED_SHIFT.into()))),
                                    dtype: DType::U64,
                                };
                                let masked = PureExpr::Binary {
                                    op: PureBinaryOp::BitAnd,
                                    lhs: Box::new(shifted),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1))),
                                    dtype: DType::U64,
                                };
                                let b = PureExpr::Binary {
                                    op: PureBinaryOp::Ne,
                                    lhs: Box::new(masked),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(0))),
                                    dtype: DType::Bool,
                                };
                                let v = self.emit_let(b, DType::Bool, block);
                                self.scalars.insert(bind_name, (v, DType::Bool));
                            } else {
                                self.scalars.insert(bind_name, (scr_val, scr_dt));
                            }
                        }
                    }
                }
            }
        }
    }

    /// A record is the physical origin of a slot. Both signal and peek
    /// select one record in that slot before applying the header stride.
    fn ring_address(
        &mut self,
        ring: RingId,
        args: &[Expr],
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, PureExpr, PureExpr), LiftError> {
        let [slot, lane, epoch, ..] = args else {
            return Err(LiftError::UnsupportedExpr {
                context: "ring address".into(),
                kind: "expected slot, lane and epoch".into(),
            });
        };
        let coord = |(arg, from): (PureExpr, DType)| if from == DType::U32 {
            arg
        } else {
            PureExpr::Cast { arg: Box::new(arg), from, to: DType::U32 }
        };
        let slot = coord(self.lift_expr(slot, out)?);
        let lane = coord(self.lift_expr(lane, out)?);
        let epoch = self.lift_expr(epoch, out)?.0;
        let lanes = super::symbolic::lower(
            &self.ring_lanes[&ring],
            DType::U32,
            &mut super::lift::SymbolicLift {
                builder: self.builder,
                block: out,
                locals: &self.scalars,
            },
        ).map_err(LiftError::UnsupportedNatExpr)?;
        let record = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(slot),
            rhs: Box::new(lanes),
            dtype: DType::U32,
        };
        Ok((record, lane, epoch))
    }

    fn emit_ring_signal(
        &mut self,
        ring: RingId,
        args: &[Expr],
        out: &mut ComputationBlock,
    ) -> Result<LeaseValId, LiftError> {
        let (record, lane, epoch) = self.ring_address(ring, args, out)?;
        let mut payload_tensors = Vec::new();
        for extra in args.iter().skip(3) {
            if let Some(tid) = self.resolve_expr_tensor(extra, &self.tensors) {
                payload_tensors.push(tid);
            }
        }
        let lease_out = self.builder.fresh_lease();
        self.builder.push_scoped(out, |scope| Statement::RingSignal {
            scope,
            ring,
            record,
            lane,
            epoch,
            payload_tensors,
            lease_out,
        });
        Ok(lease_out)
    }

    fn emit_ring_peek(
        &mut self,
        ring: RingId,
        args: &[Expr],
        out: &mut ComputationBlock,
    ) -> Result<ValId, LiftError> {
        let (record, lane, epoch) = self.ring_address(ring, args, out)?;
        let status_out = self.builder.fresh_val();
        self.builder.push_scoped(out, |scope| Statement::RingPeek {
            scope,
            ring,
            record,
            lane,
            epoch,
            status_out,
        });
        Ok(status_out)
    }

    /// Resolve the `(RepresentationId, DType, Vec<SymExpr>)` for a ring payload
    /// bundle field directly from the declared payload struct and its staged
    /// generic arguments on `ring`, returning `Ok(None)` when an optional plane
    /// is statically absent, and failing closed on undeclared structs/fields/types.
    fn resolve_ring_payload_field_spec(
        &self,
        ring: RingId,
        fname: &str,
    ) -> Result<Option<(RepresentationId, DType, Vec<SymExpr>)>, LiftError> {
        let Some((struct_name, type_args)) = self.ring_payload_structs.get(&ring) else {
            return Err(LiftError::UnsupportedExpr {
                context: "ring payload".into(),
                kind: format!("ring {ring:?} has no declared payload struct for field `{fname}`"),
            });
        };
        let Some(sdecl) = self.module_structs.get(struct_name) else {
            return Err(LiftError::UnsupportedExpr {
                context: "ring payload".into(),
                kind: format!("unknown payload struct `{struct_name}` for field `{fname}`"),
            });
        };
        let Some(field) = sdecl.fields.iter().find(|f| f.name == fname) else {
            return Err(LiftError::UnsupportedExpr {
                context: "ring payload".into(),
                kind: format!("payload struct `{struct_name}` has no field `{fname}`"),
            });
        };

        let mut struct_dims: BTreeMap<String, SymExpr> = BTreeMap::new();
        let mut struct_reprs: BTreeMap<String, RepresentationId> = BTreeMap::new();
        let mut hit_wildcard = false;
        for (idx, sp) in sdecl.staged_params.iter().enumerate() {
            let ga = if hit_wildcard {
                None
            } else {
                match type_args.get(idx) {
                    Some(GenericArgAst::Wildcard) => {
                        hit_wildcard = true;
                        None
                    }
                    other => other,
                }
            };
            match sp {
                StagedParamAst::Dim { name, .. } => {
                    let sym = match ga {
                        Some(GenericArgAst::Expr(e)) => Some(self.eval_sym_expr(e)?),
                        Some(GenericArgAst::Type(TypeExpr::Named { name: dn, .. })) => {
                            Some(self.symbolic_name(dn, true)?)
                        }
                        Some(other) => {
                            return Err(LiftError::UnsupportedNatExpr(format!(
                                "invalid dimension argument for `{struct_name}::{name}`: {other:?}"
                            )));
                        }
                        None => self.dims.get(name).cloned(),
                    };
                    if let Some(s) = sym {
                        struct_dims.insert(name.clone(), s);
                    }
                }
                StagedParamAst::Repr { name, .. } => {
                    let repr = match ga {
                        Some(GenericArgAst::Type(ty)) => {
                            Some(self.resolve_type_repr_dtype_in(ty, &self.reprs)?.0)
                        }
                        Some(other) => {
                            return Err(LiftError::UnsupportedExpr {
                                context: "ring payload".into(),
                                kind: format!(
                                    "invalid repr argument for `{struct_name}::{name}`: {other:?}"
                                ),
                            });
                        }
                        None => self.reprs.get(name).copied(),
                    };
                    if let Some(r) = repr {
                        struct_reprs.insert(name.clone(), r);
                    }
                }
                StagedParamAst::Const { .. } => {}
            }
        }

        let field_ty = match &field.ty {
            TypeExpr::Option(inner) if !matches!(inner.as_ref(), TypeExpr::Index { .. }) => {
                if self.optional_ports.get(fname) == Some(&false) {
                    return Ok(None);
                }
                inner.as_ref()
            }
            other => other,
        };

        let (shape, elem) = match field_ty {
            TypeExpr::ViewRef { shape, elem, .. } | TypeExpr::Shaped { shape, elem } => {
                (shape, elem.as_ref())
            }
            other => {
                return Err(LiftError::UnsupportedExpr {
                    context: "ring payload".into(),
                    kind: format!(
                        "payload field `{struct_name}::{fname}` is not a view type: {other:?}"
                    ),
                });
            }
        };

        let mut exts = Vec::with_capacity(shape.len());
        for dim_expr in shape {
            exts.push(self.eval_sym_expr_with_dims(dim_expr, &struct_dims)?);
        }

        match elem {
            TypeExpr::Tuple(elems)
                if !elems.is_empty()
                    && elems.iter().all(|e| {
                        matches!(
                            e,
                            TypeExpr::Index { .. } | TypeExpr::Scalar(DType::I32 | DType::U32)
                        ) || matches!(
                            e,
                            TypeExpr::Option(inner) if matches!(inner.as_ref(), TypeExpr::Index { .. })
                        )
                    }) =>
            {
                exts.push(SymExpr::Const(elems.len() as i64));
                Ok(Some((registry::dense(DType::I32), DType::I32, exts)))
            }
            other_elem => {
                let (rid, dt) = self.resolve_type_repr_dtype_in(other_elem, &struct_reprs)?;
                Ok(Some((rid, dt, exts)))
            }
        }
    }

    fn emit_ring_stream(
        &mut self,
        ps: PendingStream,
        arms: &[MatchArm],
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let item_axis = self.builder.fresh_axis();
        let uses_item_meta = block_calls_method(&ps.item_body, "meta");
        let item_count = if uses_item_meta {
            self.dims
                .get("L")
                .cloned()
                .or_else(|| self.ring_record_counts.get(&ps.ring).cloned())
                .unwrap_or(SymExpr::Const(1))
        } else {
            self.ring_record_counts
                .get(&ps.ring)
                .cloned()
                .unwrap_or(SymExpr::Const(1))
        };

        // Declare ring-scoped `item_views` bound to the real ring payload planes for any
        // `.view().<field>` (and `landing_meta` for `item.meta()`) accessed in `item_body`.
        let mut item_views = Vec::new();
        let prev_tensors = self.tensors.clone();
        let prev_optional_ports = self.optional_ports.clone();
        let mut item_field_names = BTreeSet::new();
        collect_view_projection_fields(&ps.item_body, &mut item_field_names);
        if uses_item_meta && self.dims.contains_key("L") {
            item_field_names.insert("landing_meta".to_owned());
        }
        for fname in item_field_names {
            let Some((repr, dt, exts)) = self.resolve_ring_payload_field_spec(ps.ring, &fname)? else {
                self.optional_ports.insert(fname, false);
                continue;
            };
            let tid = self.builder.add_physical_view_decl(
                repr,
                exts.clone(),
                StorageAccess::DeviceRead,
                TensorRole::Input,
            );
            self.builder.record_ring_payload_plane(ps.ring, fname.clone());
            self.tensor_reprs.insert(tid, repr);
            self.tensor_dtypes.insert(tid, dt);
            self.tensor_extents.insert(tid, exts);
            self.tensors.insert(fname, tid);
            item_views.push(tid);
        }

        let mut item_block = self.builder.new_block(wd);
        let prev_axes = self.axes.clone();
        let prev_lease_views = self.lease_views.clone();
        if let Pat::Ident(iname, _) = &ps.item_pat {
            self.axes.insert(iname.clone(), item_axis);
            self.lease_views.insert(iname.clone(), item_views.clone());
        }
        self.lift_block_into(&ps.item_body, &mut item_block)?;
        self.axes = prev_axes;
        self.lease_views = prev_lease_views;
        self.tensors = prev_tensors;
        self.optional_ports = prev_optional_ports;

        let (ready_arm, timed_out_arm, cancelled_arm, joins, res) =
            self.build_ring_arms(ps.ring, arms)?;

        self.builder.push_scoped(out, |scope| Statement::RingStream {
            domain: wd,
            scope,
            ring: ps.ring,
            lease_in: ps.lease_in,
            item_axis,
            item_count,
            item_views,
            item_body: item_block,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
        });
        Ok(res)
    }

    fn emit_ring_await(
        &mut self,
        ring: RingId,
        lease_in: LeaseValId,
        timeout_cycles: Option<PureExpr>,
        arms: &[MatchArm],
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        let (ready_arm, timed_out_arm, cancelled_arm, joins, res) =
            self.build_ring_arms(ring, arms)?;
        self.builder.push_scoped(out, |scope| Statement::RingAwait {
            scope,
            ring,
            lease_in,
            timeout_cycles,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
        });
        Ok(res)
    }

    #[allow(clippy::type_complexity)]
    fn build_ring_arms(
        &mut self,
        ring: RingId,
        arms: &[MatchArm],
    ) -> Result<
        (
            RingReadyArm,
            RingDrainingArm,
            RingDrainingArm,
            Vec<(RegionParam, RegionValue, RegionValue, RegionValue)>,
            (PureExpr, DType),
        ),
        LiftError,
    > {
        let ready_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, true);
        let to_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, true);
        let cancel_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, true);

        let ready_lease = self.builder.fresh_lease();
        let to_lease = self.builder.fresh_lease();
        let cancel_lease = self.builder.fresh_lease();

        let mut ready_body = self.builder.new_block(ready_wd);
        let mut to_body = self.builder.new_block(to_wd);
        let mut cancel_body = self.builder.new_block(cancel_wd);

        let mut ready_views = Vec::new();
        let mut ready_retired = false;
        let mut to_drained = false;
        let mut cancel_drained = false;

        let mut r_yield: Option<(PureExpr, DType)> = None;
        let mut t_yield: Option<(PureExpr, DType)> = None;
        let mut c_yield: Option<(PureExpr, DType)> = None;

        for arm in arms {
            let (vname, bname) = match &arm.pat {
                Pat::Variant { path, fields, .. } => {
                    let vn = path.last().map(String::as_str).unwrap_or("");
                    let bn = match fields {
                        VariantPatFields::Tuple(ps) => ps.first().and_then(|p| match p {
                            Pat::Ident(n, _) => Some(n.clone()),
                            _ => None,
                        }),
                        _ => None,
                    };
                    (vn, bn)
                }
                _ => ("", None),
            };
            match vname {
                "Ready" => {
                    let prev_leases = self.leases.clone();
                    let prev_lease_views = self.lease_views.clone();
                    let prev_tensors = self.tensors.clone();
                    let prev_optional_ports = self.optional_ports.clone();
                    let mut field_names = BTreeSet::new();
                    collect_view_projection_fields_expr(&arm.body, &mut field_names);
                    for fname in field_names {
                        let Some((repr, dt, exts)) =
                            self.resolve_ring_payload_field_spec(ring, &fname)?
                        else {
                            self.optional_ports.insert(fname, false);
                            continue;
                        };
                        let tid = self.builder.add_physical_view_decl(
                            repr,
                            exts.clone(),
                            StorageAccess::DeviceRead,
                            TensorRole::Input,
                        );
                        self.builder.record_ring_payload_plane(ring, fname.clone());
                        self.tensor_reprs.insert(tid, repr);
                        self.tensor_dtypes.insert(tid, dt);
                        self.tensor_extents.insert(tid, exts);
                        self.tensors.insert(fname, tid);
                        ready_views.push(tid);
                    }
                    if let Some(bn) = &bname {
                        self.leases.insert(bn.clone(), (ready_lease, ring));
                        self.lease_views.insert(bn.clone(), ready_views.clone());
                    }
                    r_yield = Some(self.lift_expr(&arm.body, &mut ready_body)?);
                    ready_retired =
                        bname.as_ref().is_some_and(|bn| !self.leases.contains_key(bn));
                    self.leases = prev_leases;
                    self.lease_views = prev_lease_views;
                    self.tensors = prev_tensors;
                    self.optional_ports = prev_optional_ports;
                }
                "TimedOut" => {
                    let prev_leases = self.leases.clone();
                    if let Some(bn) = &bname {
                        self.leases.insert(bn.clone(), (to_lease, ring));
                    }
                    t_yield = Some(self.lift_expr(&arm.body, &mut to_body)?);
                    to_drained = bname.as_ref().is_some_and(|bn| !self.leases.contains_key(bn));
                    self.leases = prev_leases;
                }
                "Cancelled" => {
                    let prev_leases = self.leases.clone();
                    if let Some(bn) = &bname {
                        self.leases.insert(bn.clone(), (cancel_lease, ring));
                    }
                    c_yield = Some(self.lift_expr(&arm.body, &mut cancel_body)?);
                    cancel_drained =
                        bname.as_ref().is_some_and(|bn| !self.leases.contains_key(bn));
                    self.leases = prev_leases;
                }
                _ => {}
            }
        }

        // Returning a Ready token transfers its ownership to a subsequent
        // invocation. Only that consumer may retire it.
        if !ready_retired && !self.builder.returns_lease(ready_lease) {
            self.builder
                .push_scoped(&mut ready_body, |scope| Statement::RingRetire {
                    scope,
                    ring,
                    lease_in: ready_lease,
                });
        }
        if !to_drained {
            self.builder
                .push_scoped(&mut to_body, |scope| Statement::RingDrain {
                    scope,
                    ring,
                    lease_in: to_lease,
                });
        }
        if !cancel_drained {
            self.builder
                .push_scoped(&mut cancel_body, |scope| Statement::RingDrain {
                    scope,
                    ring,
                    lease_in: cancel_lease,
                });
        }

        let mut joins = Vec::new();
        let res = if let (Some((rv, rdt)), Some((tv, _)), Some((cv, _))) =
            (r_yield, t_yield, c_yield)
        {
            let is_unit_zero = matches!(
                (&rv, &tv, &cv),
                (
                    PureExpr::Const(ReferenceScalar::I32(0)),
                    PureExpr::Const(ReferenceScalar::I32(0)),
                    PureExpr::Const(ReferenceScalar::I32(0)),
                )
            );
            if is_unit_zero {
                (PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)
            } else {
                let join_val = self.builder.fresh_val();
                joins.push((
                    RegionParam::Scalar(join_val, rdt),
                    RegionValue::Scalar(rv, rdt),
                    RegionValue::Scalar(tv, rdt),
                    RegionValue::Scalar(cv, rdt),
                ));
                (PureExpr::Val(join_val), rdt)
            }
        } else {
            (PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)
        };

        Ok((
            RingReadyArm {
                lease_out: ready_lease,
                ready_views,
                body: ready_body,
            },
            RingDrainingArm {
                lease_out: to_lease,
                body: to_body,
            },
            RingDrainingArm {
                lease_out: cancel_lease,
                body: cancel_body,
            },
            joins,
            res,
        ))
    }

    fn lower_loop_axes(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<Vec<IterationDomain>, LiftError> {
        let mut names = Vec::new();
        collect_pat_names(pat, &mut names);
        let ranges: Vec<&Expr> = match &domain.kind {
            ExprKind::Tuple(elems) => elems.iter().collect(),
            _ => vec![domain],
        };
        let mut res = Vec::new();
        if ranges.len() == 1 && names.len() > 1 {
            // Single zipped/enumerated/chained domain bound to a tuple pattern
            // (e.g. `for (row, mixed) in chain(prefix.zip(prefix_out), ...)`).
            let ax = self.builder.fresh_axis();
            // A zip iterates the receiver's range and binds one tensor row
            // per iteration. Only the range enters scalar expression lowering.
            let range = match &ranges[0].kind {
                ExprKind::MethodCall { receiver, method, args } if method == "zip" => {
                    let [tensor] = args.as_slice() else {
                        return Err(LiftError::UnsupportedCall { callee: ".zip()".into() });
                    };
                    let tid = self.tensor_ident(tensor).ok_or_else(|| {
                        LiftError::UnknownTensor("zip requires a tensor".into())
                    })?;
                    self.view_slices.insert(names[1].clone(), ResolvedVecSlice {
                        tid,
                        prefix: vec![PureExpr::Axis(ax)],
                        start_offset: None,
                        extent: self.tensor_extents[&tid].last().cloned().unwrap_or(SymExpr::Const(1)),
                    });
                    receiver.as_ref()
                }
                _ => ranges[0],
            };
            let dom = match &range.kind {
                ExprKind::Range { start, end } => {
                    if let (Ok(s), Ok(e)) = (self.eval_sym_expr(start), self.eval_sym_expr(end)) {
                        self.enclosing_par_axes.push((ax, e.clone()));
                        self.refinements.record_domain(ax, &s, &e);
                        IterationDomain::Range {
                            axis: ax,
                            start: s,
                            end: e,
                            step: SymExpr::Const(1),
                        }
                    } else {
                        let s_e = self.lift_expr(start, out)?.0;
                        let e_e = self.lift_expr(end, out)?.0;
                        self.enclosing_par_axes.push((ax, SymExpr::Const(1)));
                        IterationDomain::RaggedRange {
                            axis: ax,
                            start: s_e,
                            end: e_e,
                        }
                    }
                }
                _ => {
                    // Detect `spans[row, ..].flatten()` or `spans[row, ..].flatten().enumerate()`
                    // -> `IterationDomain::SpanList` so the span load lives inside the loop (never
                    // stranding a `Lane` SSA value across stages) and iterates all `R` spans.
                    let flat_inner = match &range.kind {
                        ExprKind::MethodCall {
                            receiver,
                            method,
                            args,
                        } if method == "enumerate" && args.is_empty() => receiver.as_ref(),
                        _ => range,
                    };
                    if let ExprKind::MethodCall {
                        receiver: flat_recv,
                        method: fm,
                        args: fa,
                    } = &flat_inner.kind
                    {
                        if fm == "flatten" && fa.is_empty() {
                            if let Some(vsl) = self.try_resolve_vec_slice(flat_recv, out)? {
                                self.enclosing_par_axes.push((ax, SymExpr::Const(1)));
                                res.push(IterationDomain::SpanList {
                                    axis: ax,
                                    ranges_tensor: vsl.tid,
                                    outer_indices: vsl.prefix,
                                    span_count: vsl.extent,
                                });
                                self.axes.extend(names.into_iter().map(|name| (name, ax)));
                                return Ok(res);
                            }
                        }
                    }
                    let (end_expr, end_dt) = self.lift_expr(range, out)?;
                    self.enclosing_par_axes.push((ax, SymExpr::Const(1)));
                    if end_dt == DType::U64 {
                        // Packed `Range<M>` (`(end << 32) | start`): unpack `[start, end)`.
                        let [start_u32, end_u32] = range::bounds(end_expr);
                        IterationDomain::RaggedRange {
                            axis: ax,
                            start: start_u32,
                            end: end_u32,
                        }
                    } else {
                        IterationDomain::RaggedRange {
                            axis: ax,
                            start: PureExpr::Const(ReferenceScalar::I32(0)),
                            end: end_expr,
                        }
                    }
                }
            };
            res.push(dom);
            self.axes.extend(names.into_iter().map(|name| (name, ax)));
            return Ok(res);
        }
        let count = names.len().max(ranges.len()).max(1);
        // A pattern enters scope in the loop body, never its own domain.
        let mut bindings = Vec::with_capacity(names.len());
        for i in 0..count {
            let ax = self.builder.fresh_axis();
            if let Some(name) = names.get(i) {
                bindings.push((name.clone(), ax));
            }
            let dom = match ranges.get(i).map(|e| &e.kind) {
                Some(ExprKind::Range { start, end }) => {
                    if let (Ok(s), Ok(e)) = (self.eval_sym_expr(start), self.eval_sym_expr(end)) {
                        self.enclosing_par_axes.push((ax, e.clone()));
                        self.refinements.record_domain(ax, &s, &e);
                        IterationDomain::Range {
                            axis: ax,
                            start: s,
                            end: e,
                            step: SymExpr::Const(1),
                        }
                    } else {
                        let s_e = self.lift_expr(start, out)?.0;
                        let e_e = self.lift_expr(end, out)?.0;
                        self.enclosing_par_axes.push((ax, SymExpr::Const(1)));
                        IterationDomain::RaggedRange {
                            axis: ax,
                            start: s_e,
                            end: e_e,
                        }
                    }
                }
                Some(_) => {
                    let (end_expr, end_dt) = self.lift_expr(ranges[i], out)?;
                    self.enclosing_par_axes.push((ax, SymExpr::Const(1)));
                    if end_dt == DType::U64 {
                        let rv = self.emit_let(end_expr, DType::U64, out);
                        let [start_u32, end_u32] = range::bounds(PureExpr::Val(rv));
                        IterationDomain::RaggedRange {
                            axis: ax,
                            start: start_u32,
                            end: end_u32,
                        }
                    } else {
                        IterationDomain::RaggedRange {
                            axis: ax,
                            start: PureExpr::Const(ReferenceScalar::I32(0)),
                            end: end_expr,
                        }
                    }
                }
                None => {
                    return Err(LiftError::UnsupportedExpr {
                        context: "loop axes".into(),
                        kind: "missing range for loop pattern binding".into(),
                    });
                }
            };
            res.push(dom);
        }
        self.axes.extend(bindings);
        Ok(res)
    }

    fn lower_reduce_domain(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        body_out: &mut ComputationBlock,
        outer_out: &mut ComputationBlock,
    ) -> Result<IterationDomain, LiftError> {
        // Detect `chain(...).enumerate()` -> `IterationDomain::Chained`
        if let ExprKind::MethodCall {
            receiver, method, ..
        } = &domain.kind
        {
            if method == "enumerate" {
                let ord_ax = self.builder.fresh_axis();
                let elem_ax = self.builder.fresh_axis();
                let tag_val = self.builder.fresh_val();
                let mut names = Vec::new();
                collect_pat_names(pat, &mut names);
                let mut segments = Vec::new();
                if let ExprKind::Call { args, .. } = &receiver.kind {
                    for arg in args {
                        let seg_ax = self.builder.fresh_axis();
                        // Pattern 1: `visible[row, ..].flatten()` -> `IterationDomain::SpanList`
                        if let ExprKind::MethodCall {
                            receiver: flat_recv,
                            method: fm,
                            ..
                        } = &arg.kind
                        {
                            if fm == "flatten" {
                                if let Some(vsl) =
                                    self.try_resolve_vec_slice(flat_recv, outer_out)?
                                {
                                    segments.push(IterationDomain::SpanList {
                                        axis: seg_ax,
                                        ranges_tensor: vsl.tid,
                                        outer_indices: vsl.prefix,
                                        span_count: vsl.extent,
                                    });
                                    continue;
                                }
                            }
                        }
                        // Pattern 2: `fresh[row]` (`Range<M>` packed u64) -> `IterationDomain::RaggedRange`
                        if let Ok((range_e, range_dt)) = self.lift_expr(arg, outer_out) {
                            if range_dt == DType::U64 {
                                let rv = self.emit_let(range_e, DType::U64, outer_out);
                                let [start_u32, end_u32] = range::bounds(PureExpr::Val(rv));
                                segments.push(IterationDomain::RaggedRange {
                                    axis: seg_ax,
                                    start: start_u32,
                                    end: end_u32,
                                });
                                continue;
                            }
                        }
                        let seg_end = self.infer_chain_segment_extent(arg)?;
                        segments.push(IterationDomain::Range {
                            axis: seg_ax,
                            start: SymExpr::Const(0),
                            end: seg_end,
                            step: SymExpr::Const(1),
                        });
                    }
                }
                if segments.is_empty() {
                    let seg_ax = self.builder.fresh_axis();
                    segments.push(IterationDomain::Range {
                        axis: seg_ax,
                        start: SymExpr::Const(0),
                        end: self.infer_chain_segment_extent(receiver)?,
                        step: SymExpr::Const(1),
                    });
                }
                if let Some(n0) = names.first() {
                    self.axes.insert(n0.clone(), ord_ax);
                }
                if let Some(n1) = names.get(1) {
                    self.axes.insert(n1.clone(), elem_ax);
                    self.chain_source_tags.insert(n1.clone(), tag_val);
                }
                return Ok(IterationDomain::Chained {
                    ordinal_axis: ord_ax,
                    elem_axis: elem_ax,
                    source_tag_val: tag_val,
                    segments,
                });
            }
        }
        self.lower_flat_domain_into(pat, domain, body_out, outer_out)
    }

    /// Lower a 1D or multi-axis Cartesian tuple domain `(0..A, 0..B, ...)` into a single
    /// 1D `IterationDomain`. For multi-axis tuples (`len > 1`), flattens the product into
    /// `0..(len_0 * len_1 * ...)` and emits `DivRem`/`Let` coordinate unpacking into `body_out`.
    fn lower_flat_domain_into(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        body_out: &mut ComputationBlock,
        outer_out: &mut ComputationBlock,
    ) -> Result<IterationDomain, LiftError> {
        let ranges: Vec<&Expr> = match &domain.kind {
            ExprKind::Tuple(elems) => elems.iter().collect(),
            _ => vec![domain],
        };
        if ranges.len() <= 1 {
            return self
                .lower_loop_axes(pat, domain, outer_out)?
                .into_iter()
                .next()
                .ok_or_else(|| LiftError::UnsupportedExpr {
                    context: "reduce domain".into(),
                    kind: "empty iteration domain".into(),
                });
        }

        let mut names = Vec::new();
        collect_pat_names(pat, &mut names);

        let mut starts = Vec::with_capacity(ranges.len());
        let mut lens = Vec::with_capacity(ranges.len());
        for r in &ranges {
            let (s, e) = match &r.kind {
                ExprKind::Range { start, end } => {
                    (self.eval_sym_expr(start)?, self.eval_sym_expr(end)?)
                }
                other => {
                    return Err(LiftError::UnsupportedExpr {
                        context: "multi-axis domain element".into(),
                        kind: format!("{other:?}"),
                    });
                }
            };
            let len = if s == SymExpr::Const(0) {
                e
            } else {
                SymExpr::Sub(Box::new(e), Box::new(s.clone())).simplify()
            };
            starts.push(s);
            lens.push(len);
        }

        let mut total = lens[0].clone();
        for l in &lens[1..] {
            total = SymExpr::Mul(Box::new(total), Box::new(l.clone())).simplify();
        }

        let flat_ax = self.builder.fresh_axis();
        let mut rem_expr = PureExpr::Axis(flat_ax);
        let mut coords: Vec<ValId> = vec![ValId(0); ranges.len()];

        for i in (1..ranges.len()).rev() {
            let len_p = self.emit_sym_as_pure(&lens[i], body_out)?;
            let rem_v = self.builder.fresh_val();
            self.builder.push_stmt(
                body_out,
                Statement::DivRem {
                    dst: rem_v,
                    is_rem: true,
                    lhs: rem_expr.clone(),
                    rhs: len_p.clone(),
                    dtype: DType::I32,
                },
            );
            let coord_v = if starts[i] == SymExpr::Const(0) {
                rem_v
            } else {
                let s_p = self.emit_sym_as_pure(&starts[i], body_out)?;
                self.emit_let(
                    PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(rem_v)),
                        rhs: Box::new(s_p),
                        dtype: DType::I32,
                    },
                    DType::I32,
                    body_out,
                )
            };
            coords[i] = coord_v;

            let quot_v = self.builder.fresh_val();
            self.builder.push_stmt(
                body_out,
                Statement::DivRem {
                    dst: quot_v,
                    is_rem: false,
                    lhs: rem_expr,
                    rhs: len_p,
                    dtype: DType::I32,
                },
            );
            rem_expr = PureExpr::Val(quot_v);
        }

        coords[0] = if starts[0] == SymExpr::Const(0) {
            self.emit_let(rem_expr, DType::I32, body_out)
        } else {
            let s_p = self.emit_sym_as_pure(&starts[0], body_out)?;
            self.emit_let(
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(rem_expr),
                    rhs: Box::new(s_p),
                    dtype: DType::I32,
                },
                DType::I32,
                body_out,
            )
        };

        for (i, name) in names.iter().enumerate() {
            if let Some(&val_id) = coords.get(i) {
                self.axes.remove(name);
                self.scalars.insert(name.clone(), (val_id, DType::I32));
            }
        }

        Ok(IterationDomain::Range {
            axis: flat_ax,
            start: SymExpr::Const(0),
            end: total,
            step: SymExpr::Const(1),
        })
    }

    fn emit_sym_as_pure(
        &mut self,
        sym: &SymExpr,
        out: &mut ComputationBlock,
    ) -> Result<PureExpr, LiftError> {
        super::symbolic::lower(
            sym,
            DType::I32,
            &mut super::lift::SymbolicLift {
                builder: self.builder,
                block: out,
                locals: &self.scalars,
            },
        )
        .map_err(LiftError::UnsupportedNatExpr)
    }

    fn lower_certified_law(
        &self,
        law: &LawExpr,
        ty: Option<&TypeExpr>,
        body: Option<&Block>,
        yields: &[RegionValue],
    ) -> Result<CertifiedLaw, LiftError> {
        // The accumulator and its result must use the same scalar type. In
        // particular, reducing U32 magnitude bits through F32 rounds away
        // the low bits that select a power-of-two activation scale.
        let scalar_dtype = || match (ty, yields.first()) {
            (Some(TypeExpr::Scalar(dtype)), _) | (_, Some(RegionValue::Scalar(_, dtype))) => {
                Ok(*dtype)
            }
            _ => Err(LiftError::UnsupportedExpr {
                context: "scalar reduction".into(),
                kind: "expected a scalar element or result type".into(),
            }),
        };
        match law {
            LawExpr::Named { name, args, .. } => match name.as_str() {
                "Sum" => Ok(CertifiedLaw::Sum { dtype: scalar_dtype()? }),
                "Prod" => Ok(CertifiedLaw::Prod { dtype: scalar_dtype()? }),
                "Max" => Ok(CertifiedLaw::Max {
                    dtype: scalar_dtype()?,
                    nan: NanPolicy::Propagate,
                }),
                "Min" => Ok(CertifiedLaw::Min {
                    dtype: scalar_dtype()?,
                    nan: NanPolicy::Propagate,
                }),
                "BitAnd" => Ok(CertifiedLaw::BitAnd { dtype: scalar_dtype()? }),
                "BitOr" => Ok(CertifiedLaw::BitOr { dtype: scalar_dtype()? }),
                "Or" => Ok(CertifiedLaw::BitOr { dtype: DType::Bool }),
                "BitXor" => Ok(CertifiedLaw::BitXor { dtype: scalar_dtype()? }),
                "ArgMaxTieLowest" => Ok(CertifiedLaw::ArgMax {
                    val_dtype: DType::F32,
                    idx_dtype: DType::U32,
                    tie: TieBreakLaw::LowestIndex,
                    nan: NanPolicy::Propagate,
                }),
                "ArgMinTieLowest" => Ok(CertifiedLaw::ArgMin {
                    val_dtype: DType::F32,
                    idx_dtype: DType::U32,
                    tie: TieBreakLaw::LowestIndex,
                    nan: NanPolicy::Propagate,
                }),
                "OnlineSoftmax" => {
                    let (pv_tensor, pv_inferred_extents) = body
                        .and_then(|b| self.extract_online_softmax_value_tensor(b))
                        .map(|(tid, exts)| (Some(tid), exts))
                        .unwrap_or((None, Vec::new()));

                    let value_extents = self
                        .extract_shaped_extents_from_type(ty)?
                        .filter(|exts| !exts.is_empty())
                        .unwrap_or(pv_inferred_extents);

                    let head_dim = value_extents
                        .last()
                        .cloned()
                        .unwrap_or(SymExpr::Const(1));

                    let pv_value_map = pv_tensor.map(|vt| PvContractDesc {
                        history_kv: self.history_by_value.get(&vt).copied(),
                        value_tensor: vt,
                        aux_planes: self
                            .tensor_aux_planes
                            .get(&vt)
                            .cloned()
                            .unwrap_or_default(),
                        value_access_map: Vec::new(),
                        head_dim,
                    });
                    Ok(CertifiedLaw::OnlineSoftmaxMerge {
                        pivot_dtype: DType::F32,
                        accum_dtype: DType::F32,
                        homomorphism: SoftmaxHomomorphism::Exp,
                        value_extents,
                        pv_value_map,
                        summary_maps: vec![
                            SoftmaxSummaryKind::MaxScore,
                            SoftmaxSummaryKind::SumExp,
                            SoftmaxSummaryKind::ValidBit,
                        ],
                        sink: None,
                        nan: NanPolicy::Propagate,
                    })
                }
                "TopK" => {
                    let unsupported = |reason: &str| LiftError::UnsupportedExpr {
                        context: "TopK law".into(),
                        kind: reason.into(),
                    };
                    let [width, ties, zero, nan] = args.as_slice() else {
                        return Err(unsupported("expected K, tie order, zero policy and NaN policy"));
                    };
                    let k = match &width.kind {
                        ExprKind::IntLit(v, _) => u32::try_from(*v).ok(),
                        ExprKind::Ident(name) => match self.symbolic_name(name, false) {
                            Ok(SymExpr::Const(v)) => u32::try_from(v).ok(),
                            _ => None,
                        },
                        _ => None,
                    }
                    .filter(|k| *k != 0)
                    .ok_or_else(|| unsupported("K must be a positive compile-time u32"))?;
                    let tie = match &ties.kind {
                        ExprKind::Ident(t) if t == "LowestIndex" => TieBreakLaw::LowestIndex,
                        ExprKind::Ident(t) if t == "HighestIndex" => TieBreakLaw::HighestIndex,
                        _ => return Err(unsupported("unsupported TopK tie order")),
                    };
                    if !matches!(&zero.kind, ExprKind::Ident(s) if s == "CanonicalPosZero")
                        || !matches!(&nan.kind, ExprKind::Ident(s) if s == "ExcludeNaN")
                    {
                        return Err(unsupported("unsupported TopK zero or NaN policy"));
                    }
                    Ok(CertifiedLaw::TopK {
                        k,
                        val_dtype: DType::F32,
                        idx_dtype: DType::U32,
                        tie,
                        nan: NanPolicy::Ignore,
                    })
                }
                other => Err(LiftError::UnsupportedExpr {
                    context: "reduce law".into(),
                    kind: other.to_string(),
                }),
            },
            LawExpr::Product { fields, .. } => {
                let mut components = Vec::with_capacity(fields.len());
                for (index, (_, sub)) in fields.iter().enumerate() {
                    let component_ty = match ty {
                        Some(TypeExpr::Tuple(types)) => types.get(index),
                        _ => None,
                    };
                    let component = yields.get(index).map_or(&[][..], std::slice::from_ref);
                    components.push(self.lower_certified_law(sub, component_ty, None, component)?);
                }
                Ok(CertifiedLaw::ProductMonoid { components })
            }
        }
    }

    // -----------------------------------------------------------------------
    // Typed AST Shape & Operand Extraction Helpers (zero name guessing)
    // -----------------------------------------------------------------------

    fn extract_shaped_extents_from_type(
        &self,
        ty: Option<&TypeExpr>,
    ) -> Result<Option<Vec<SymExpr>>, LiftError> {
        let Some(t) = ty else {
            return Ok(None);
        };
        match t {
            TypeExpr::Shaped { shape, .. } | TypeExpr::ViewRef { shape, .. } => {
                let mut exts = Vec::with_capacity(shape.len());
                for e in shape {
                    exts.push(self.eval_sym_expr(e)?);
                }
                Ok(Some(exts))
            }
            TypeExpr::Tuple(elems) => {
                for el in elems {
                    if let Some(exts) = self.extract_shaped_extents_from_type(Some(el))? {
                        return Ok(Some(exts));
                    }
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn extract_scan_state_extents(
        &self,
        bind_ty: Option<&TypeExpr>,
        init: &Expr,
    ) -> Result<Vec<SymExpr>, LiftError> {
        if let Some(exts) = self.extract_shaped_extents_from_type(bind_ty)? {
            if !exts.is_empty() {
                return Ok(exts);
            }
        }
        match &init.kind {
            ExprKind::Ident(name) => {
                if let Some(&tid) = self.tensors.get(name) {
                    if let Some(exts) = self.tensor_extents.get(&tid) {
                        return Ok(exts.clone());
                    }
                }
            }
            ExprKind::Index { receiver, indices } => {
                if let Some(tname) = root_ident_of(receiver) {
                    if let Some(&tid) = self.tensors.get(&tname) {
                        if let Some(exts) = self.tensor_extents.get(&tid) {
                            let mut sliced = Vec::new();
                            for (i, ia) in indices.iter().enumerate() {
                                match ia {
                                    IndexArg::FullSlice => {
                                        if let Some(e) = exts.get(i) {
                                            sliced.push(e.clone());
                                        }
                                    }
                                    IndexArg::RangeSlice(a, b) => {
                                        let sa = self.eval_sym_expr(a)?;
                                        let sb = self.eval_sym_expr(b)?;
                                        sliced.push(
                                            SymExpr::Sub(Box::new(sb), Box::new(sa)).simplify(),
                                        );
                                    }
                                    IndexArg::Expr(_) => {}
                                }
                            }
                            if !sliced.is_empty() {
                                return Ok(sliced);
                            }
                            return Ok(exts.clone());
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(Vec::new())
    }

    fn infer_chain_segment_extent(&self, expr: &Expr) -> Result<SymExpr, LiftError> {
        match &expr.kind {
            ExprKind::Range { start, end } => {
                let s = self.eval_sym_expr(start)?;
                let e = self.eval_sym_expr(end)?;
                Ok(if s == SymExpr::Const(0) {
                    e
                } else {
                    SymExpr::Sub(Box::new(e), Box::new(s)).simplify()
                })
            }
            ExprKind::MethodCall { receiver, .. } => self.infer_chain_segment_extent(receiver),
            ExprKind::Index { receiver, indices } => {
                if let Some(tname) = root_ident_of(receiver) {
                    if let Some(&tid) = self.tensors.get(&tname) {
                        if let Some(exts) = self.tensor_extents.get(&tid) {
                            for (i, ia) in indices.iter().enumerate() {
                                if matches!(ia, IndexArg::FullSlice) {
                                    if let Some(ext) = exts.get(i) {
                                        return Ok(ext.clone());
                                    }
                                }
                            }
                            if let Some(last) = exts.last() {
                                return Ok(last.clone());
                            }
                        }
                    }
                }
                Ok(SymExpr::Const(1))
            }
            ExprKind::Ident(name) => {
                if let Some(&tid) = self.tensors.get(name) {
                    if let Some(exts) = self.tensor_extents.get(&tid) {
                        if let Some(last) = exts.last() {
                            return Ok(last.clone());
                        }
                    }
                }
                self.symbolic_name(name, true)
            }
            other => Err(LiftError::UnsupportedExpr {
                context: "chain segment extent".into(),
                kind: format!("{other:?}"),
            }),
        }
    }

    fn resolve_expr_tensor(
        &self,
        expr: &Expr,
        views: &BTreeMap<String, TensorId>,
    ) -> Option<TensorId> {
        match &expr.kind {
            ExprKind::Ident(name) => views.get(name).copied(),
            ExprKind::Index { receiver, .. }
            | ExprKind::Field { receiver, .. }
            | ExprKind::MethodCall { receiver, .. } => self.resolve_expr_tensor(receiver, views),
            ExprKind::Unary { expr: inner, .. } => self.resolve_expr_tensor(inner, views),
            ExprKind::Binary { lhs, rhs, .. } => self
                .resolve_expr_tensor(lhs, views)
                .or_else(|| self.resolve_expr_tensor(rhs, views)),
            ExprKind::Call { args, .. } => args
                .iter()
                .find_map(|a| self.resolve_expr_tensor(a, views)),
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            }
            | ExprKind::IfLet {
                then_branch,
                else_branch,
                ..
            } => then_branch
                .tail
                .as_deref()
                .and_then(|t| self.resolve_expr_tensor(t, views))
                .or_else(|| {
                    else_branch
                        .as_deref()
                        .and_then(|e| self.resolve_expr_tensor(e, views))
                }),
            ExprKind::Match { arms, .. } => arms
                .iter()
                .find_map(|a| self.resolve_expr_tensor(&a.body, views)),
            ExprKind::Block(b) => {
                let mut local = views.clone();
                self.collect_block_view_aliases(b, &mut local);
                b.tail
                    .as_deref()
                    .and_then(|t| self.resolve_expr_tensor(t, &local))
            }
            ExprKind::Tuple(elems) => elems
                .iter()
                .find_map(|e| self.resolve_expr_tensor(e, views)),
            _ => None,
        }
    }

    fn collect_block_view_aliases(&self, block: &Block, views: &mut BTreeMap<String, TensorId>) {
        for stmt in &block.stmts {
            if let Stmt::Let { pat, value, .. } = stmt {
                match (pat, &value.kind) {
                    (Pat::Tuple(pats, _), ExprKind::Tuple(elems)) => {
                        for (p, e) in pats.iter().zip(elems.iter()) {
                            if let (Pat::Ident(n, _), Some(tid)) =
                                (p, self.resolve_expr_tensor(e, views))
                            {
                                views.insert(n.clone(), tid);
                            }
                        }
                    }
                    (Pat::Tuple(pats, _), ExprKind::Match { arms, .. }) => {
                        for arm in arms {
                            let mut arm_views = views.clone();
                            let tail_expr = match &arm.body.kind {
                                ExprKind::Block(b) => {
                                    self.collect_block_view_aliases(b, &mut arm_views);
                                    b.tail.as_deref()
                                }
                                _ => Some(&arm.body),
                            };
                            if let Some(Expr {
                                kind: ExprKind::Tuple(elems),
                                ..
                            }) = tail_expr
                            {
                                for (p, e) in pats.iter().zip(elems.iter()) {
                                    if let Pat::Ident(n, _) = p {
                                        if !views.contains_key(n) {
                                            if let Some(tid) =
                                                self.resolve_expr_tensor(e, &arm_views)
                                            {
                                                views.insert(n.clone(), tid);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (Pat::Ident(n, _), _) => {
                        if let Some(tid) = self.resolve_expr_tensor(value, views) {
                            views.insert(n.clone(), tid);
                        }
                    }
                    (Pat::Tuple(pats, _), _) => {
                        if let Some(tid) = self.resolve_expr_tensor(value, views) {
                            for p in pats {
                                if let Pat::Ident(n, _) = p {
                                    views.insert(n.clone(), tid);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn extract_step_call_tensors(
        &self,
        block: &Block,
        views: &BTreeMap<String, TensorId>,
    ) -> Vec<Option<TensorId>> {
        let tail_expr = block.tail.as_deref().or_else(|| {
            block.stmts.last().and_then(|s| match s {
                Stmt::Expr { expr, .. } => Some(expr),
                _ => None,
            })
        });
        if let Some(Expr {
            kind: ExprKind::Call { args, .. },
            ..
        }) = tail_expr
        {
            return args
                .iter()
                .map(|a| self.resolve_expr_tensor(a, views))
                .collect();
        }
        Vec::new()
    }

    fn collect_block_referenced_tensors(
        &self,
        block: &Block,
        views: &BTreeMap<String, TensorId>,
    ) -> Vec<TensorId> {
        let mut out = Vec::new();
        for stmt in &block.stmts {
            let expr_opt = match stmt {
                Stmt::Let { value, .. } => Some(value),
                Stmt::Expr { expr, .. } => Some(expr),
                Stmt::Assign { value, .. } | Stmt::IntoAssign { value, .. } => Some(value),
                _ => None,
            };
            if let Some(e) = expr_opt {
                if let Some(tid) = self.resolve_expr_tensor(e, views) {
                    if !out.contains(&tid) {
                        out.push(tid);
                    }
                }
            }
        }
        if let Some(tail) = &block.tail {
            if let Some(tid) = self.resolve_expr_tensor(tail, views) {
                if !out.contains(&tid) {
                    out.push(tid);
                }
            }
        }
        out
    }

    fn extract_online_softmax_value_tensor(
        &self,
        block: &Block,
    ) -> Option<(TensorId, Vec<SymExpr>)> {
        let mut views = self.tensors.clone();
        self.collect_block_view_aliases(block, &mut views);
        self.find_online_softmax_term_in_block(block, &views)
    }

    fn find_online_softmax_term_in_block(
        &self,
        block: &Block,
        views: &BTreeMap<String, TensorId>,
    ) -> Option<(TensorId, Vec<SymExpr>)> {
        let mut local = views.clone();
        self.collect_block_view_aliases(block, &mut local);
        if let Some(tail) = &block.tail {
            if let Some(found) = self.find_online_softmax_term_in_expr(tail, &local) {
                return Some(found);
            }
        }
        for stmt in &block.stmts {
            if let Stmt::Expr { expr, .. } = stmt {
                if let Some(found) = self.find_online_softmax_term_in_expr(expr, &local) {
                    return Some(found);
                }
            }
        }
        None
    }

    fn find_online_softmax_term_in_expr(
        &self,
        expr: &Expr,
        views: &BTreeMap<String, TensorId>,
    ) -> Option<(TensorId, Vec<SymExpr>)> {
        match &expr.kind {
            ExprKind::Call { callee, args, .. } => {
                if matches!(&callee.kind, ExprKind::Ident(n) if n == "online_softmax_term") {
                    if let Some(v_arg) = args.get(1) {
                        if let Some(tid) = self.resolve_expr_tensor(v_arg, views) {
                            let exts = self
                                .tensor_extents
                                .get(&tid)
                                .and_then(|es| es.last().cloned())
                                .map(|d| vec![d])
                                .unwrap_or_default();
                            return Some((tid, exts));
                        }
                    }
                }
                None
            }
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            }
            | ExprKind::IfLet {
                then_branch,
                else_branch,
                ..
            } => self
                .find_online_softmax_term_in_block(then_branch, views)
                .or_else(|| {
                    else_branch
                        .as_deref()
                        .and_then(|e| self.find_online_softmax_term_in_expr(e, views))
                }),
            ExprKind::Block(b) => self.find_online_softmax_term_in_block(b, views),
            ExprKind::Match { arms, .. } => arms
                .iter()
                .find_map(|a| self.find_online_softmax_term_in_expr(&a.body, views)),
            _ => None,
        }
    }

    fn lower_contract_operand(
        &mut self,
        expr: &Expr,
        exact_floor: bool,
        out: &mut ComputationBlock,
    ) -> Result<ContractOperand, LiftError> {
        if let ExprKind::Call { callee, args, .. } = &expr.kind {
            let fname = match &callee.kind {
                ExprKind::Ident(n) => n.as_str(),
                ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
                _ => "",
            };
            if matches!(
                fname,
                "progressive_coarse_weight"
                    | "progressive_mid_weight"
                    | "progressive_exact_weight"
            ) {
                let mut plane_tids = Vec::new();
                let mut scalar_args = Vec::new();
                for a in args {
                    if let Some(name) = root_ident_of(a) {
                        if let Some(&t) = self.tensors.get(&name) {
                            plane_tids.push(t);
                            continue;
                        }
                    }
                    scalar_args.push(a);
                }
                if let Some(&primary_tid) = plane_tids.first() {
                    let use_repr = self
                        .tensor_reprs
                        .get(&primary_tid)
                        .copied()
                        .unwrap_or_else(|| registry::dense(DType::F32));
                    let expected_rank = self
                        .tensor_extents
                        .get(&primary_tid)
                        .map(|e| e.len())
                        .unwrap_or(scalar_args.len());
                    let mut access_map = Vec::with_capacity(expected_rank);
                    for a in scalar_args.iter().take(expected_rank) {
                        access_map.push(self.lift_expr(a, out)?.0);
                    }
                    while access_map.len() < expected_rank {
                        access_map.push(PureExpr::Const(ReferenceScalar::U32(0)));
                    }
                    return Ok(ContractOperand {
                        tensor: primary_tid,
                        access_map,
                        use_repr,
                        input_transform: None,
                        exact_floor,
                        aux_planes: plane_tids[1..].to_vec(),
                    });
                }
            }
        }
        let ExprKind::Index { receiver, indices } = &expr.kind else {
            return Err(LiftError::UnsupportedExpr {
                context: "contract operand".into(),
                kind: format!("{:?}", expr.kind),
            });
        };
        let tname = root_ident_of(receiver).ok_or_else(|| {
            LiftError::UnknownTensor("contract operand receiver is not a tensor".into())
        })?;
        let (tid, mut access_map, mut start_offset) =
            if let Some(slice) = self.view_slices.get(&tname).cloned() {
                (slice.tid, slice.prefix, slice.start_offset)
            } else if let Some(&tid) = self.tensors.get(&tname) {
                (tid, Vec::with_capacity(indices.len()), None)
            } else if self.scalars.contains_key(&tname) {
                // Local vector value (e.g. `k_vec` from `match src`) contracted over 1D axis:
                // allocate a local scratch view so the contraction operand has a valid `TensorId`.
                let tid = self.builder.add_physical_view_decl(
                    registry::dense(DType::F32),
                    vec![SymExpr::Const(1)],
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Scratch,
                );
                self.tensor_reprs.insert(tid, registry::dense(DType::F32));
                self.tensor_dtypes.insert(tid, DType::F32);
                self.tensor_extents.insert(tid, vec![SymExpr::Const(1)]);
                self.tensors.insert(tname.clone(), tid);
                (tid, Vec::with_capacity(indices.len()), None)
            } else {
                return Err(LiftError::UnknownTensor(tname));
            };
        let use_repr = self
            .tensor_reprs
            .get(&tid)
            .copied()
            .unwrap_or_else(|| registry::dense(DType::F32));
        for ia in indices {
            match ia {
                IndexArg::Expr(e) => {
                    let idx_e = self.lift_expr(e, out)?.0;
                    access_map.push(offset_index(start_offset.take(), idx_e));
                }
                IndexArg::FullSlice | IndexArg::RangeSlice(_, _) => {
                    return Err(LiftError::InvalidSlice {
                        reason: format!("slice index not valid in contract operand `{tname}`"),
                    });
                }
            }
        }
        let aux_planes = self
            .tensor_aux_planes
            .get(&tid)
            .cloned()
            .unwrap_or_default();
        Ok(ContractOperand {
            tensor: tid,
            access_map,
            use_repr,
            input_transform: None,
            exact_floor,
            aux_planes,
        })
    }

    fn eval_sym_expr(&self, expr: &Expr) -> Result<SymExpr, LiftError> {
        self.symbolic_expr(expr, true)
    }

    fn symbolic_extent(n: u64) -> Result<SymExpr, LiftError> {
        i64::try_from(n).map(SymExpr::Const).map_err(|_| {
            LiftError::UnsupportedNatExpr(format!("symbolic extent exceeds i64: {n}"))
        })
    }

    fn symbolic_name(&self, name: &str, allow_runtime: bool) -> Result<SymExpr, LiftError> {
        // Match ordinary identifier resolution. A runtime value that
        // shadows a staged dimension must not inherit the old shape.
        if let Some(&ax) = self.axes.get(name) {
            return if allow_runtime { Ok(SymExpr::Axis(ax)) }
                else { Err(LiftError::UnboundIdent(name.to_owned())) };
        }
        if let Some(&(val, _)) = self.scalars.get(name) {
            if let Some(sym) = self.symbolic_locals.get(&val) {
                return Ok(sym.clone());
            }
            if allow_runtime || self.dims.get(name) == Some(&SymExpr::Param(val)) {
                return Ok(SymExpr::Param(val));
            }
            return Err(LiftError::UnboundIdent(name.to_owned()));
        }
        if let Some(se) = self.dims.get(name) {
            return Ok(se.clone());
        }
        if let Some(cval) = self.consts.get(name) {
            return match cval {
                ConstValue::U32(v) => Ok(SymExpr::Const(i64::from(*v))),
                ConstValue::I32(v) => Ok(SymExpr::Const(i64::from(*v))),
                ConstValue::U64(v) => Self::symbolic_extent(*v),
                other => Err(LiftError::UnsupportedNatExpr(format!(
                    "non-integer const `{name}`: {other:?}"
                ))),
            };
        }
        Err(LiftError::UnboundIdent(name.to_owned()))
    }

    fn symbolic_expr(&self, expr: &Expr, allow_runtime: bool) -> Result<SymExpr, LiftError> {
        match &expr.kind {
            ExprKind::IntLit(v, _) => Self::symbolic_extent(*v),
            ExprKind::Ident(name) => self.symbolic_name(name, allow_runtime),
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.symbolic_expr(lhs, allow_runtime)?;
                let r = self.symbolic_expr(rhs, allow_runtime)?;
                match op {
                    BinaryOp::Add => Ok(SymExpr::Add(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Sub => Ok(SymExpr::Sub(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Mul => Ok(SymExpr::Mul(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Div => Ok(SymExpr::FloorDiv(Box::new(l), Box::new(r)).simplify()),
                    other => Err(LiftError::UnsupportedNatExpr(format!(
                        "binary op in sym expr: {other:?}"
                    ))),
                }
            }
            other => Err(LiftError::UnsupportedNatExpr(format!("{other:?}"))),
        }
    }

    fn eval_sym_expr_with_dims(
        &self,
        expr: &Expr,
        dims: &BTreeMap<String, SymExpr>,
    ) -> Result<SymExpr, LiftError> {
        match &expr.kind {
            ExprKind::IntLit(v, _) => Self::symbolic_extent(*v),
            ExprKind::Ident(name) => {
                if let Some(se) = dims.get(name) {
                    return Ok(se.clone());
                }
                if let Some(cval) = self.consts.get(name) {
                    return match cval {
                        ConstValue::U32(v) => Ok(SymExpr::Const(i64::from(*v))),
                        ConstValue::I32(v) => Ok(SymExpr::Const(i64::from(*v))),
                        ConstValue::U64(v) => Self::symbolic_extent(*v),
                        other => Err(LiftError::UnsupportedNatExpr(format!(
                            "non-integer const `{name}`: {other:?}"
                        ))),
                    };
                }
                Err(LiftError::UnboundIdent(name.to_owned()))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_sym_expr_with_dims(lhs, dims)?;
                let r = self.eval_sym_expr_with_dims(rhs, dims)?;
                match op {
                    BinaryOp::Add => Ok(SymExpr::Add(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Sub => Ok(SymExpr::Sub(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Mul => Ok(SymExpr::Mul(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Div => Ok(SymExpr::FloorDiv(Box::new(l), Box::new(r)).simplify()),
                    other => Err(LiftError::UnsupportedNatExpr(format!(
                        "binary op in sym expr: {other:?}"
                    ))),
                }
            }
            other => Err(LiftError::UnsupportedNatExpr(format!("{other:?}"))),
        }
    }

    fn resolve_type_repr_dtype(&self, ty: &TypeExpr) -> Result<(RepresentationId, DType), LiftError> {
        self.resolve_type_repr_dtype_in(ty, &self.reprs)
    }

    fn resolve_type_repr_dtype_in(
        &self,
        ty: &TypeExpr,
        repr_scope: &BTreeMap<String, RepresentationId>,
    ) -> Result<(RepresentationId, DType), LiftError> {
        match ty {
            TypeExpr::Scalar(dt) => Ok((registry::dense(*dt), *dt)),
            TypeExpr::Index { .. } => Ok((registry::dense(DType::U32), DType::U32)),
            TypeExpr::Range { .. } => Ok((registry::dense(DType::U64), DType::U64)),
            TypeExpr::Option(inner) if matches!(inner.as_ref(), TypeExpr::Index { .. }) => {
                Ok((registry::dense(DType::I32), DType::I32))
            }
            TypeExpr::PackedElem(pe) => {
                let repr = registry::representation(pe.name()).ok_or_else(|| {
                    LiftError::UnsupportedExpr {
                        context: "element type".into(),
                        kind: format!("unknown packed representation `{}`", pe.name()),
                    }
                })?;
                Ok((repr, registry::representation_info(repr).decoded))
            }
            TypeExpr::Named { name, .. } => {
                if let Some(&repr) = repr_scope.get(name) {
                    return Ok((repr, registry::representation_info(repr).decoded));
                }
                if let Some(repr) = registry::representation(name) {
                    return Ok((repr, registry::representation_info(repr).decoded));
                }
                if let Some(edecl) = self.module_enums.get(name) {
                    let dt = if edecl.has_payload() {
                        DType::I32
                    } else {
                        DType::U32
                    };
                    return Ok((registry::dense(dt), dt));
                }
                Err(LiftError::UnsupportedExpr {
                    context: "element type".into(),
                    kind: format!("unknown named element type `{name}`"),
                })
            }
            other => Err(LiftError::UnsupportedExpr {
                context: "element type".into(),
                kind: format!("unsupported element TypeExpr `{other:?}`"),
            }),
        }
    }

    fn eval_static_bool(&self, expr: &PureExpr) -> Option<bool> {
        match expr {
            PureExpr::Const(ReferenceScalar::Bool(b)) => Some(*b),
            PureExpr::Val(v) => self.const_bools.get(v).copied(),
            // Staged integer queries such as operands(weight) must discard
            // the untaken branch before allocating any of its scratch.
            PureExpr::Binary {
                op: op @ (PureBinaryOp::Eq | PureBinaryOp::Ne),
                lhs,
                rhs,
                ..
            } => match (lhs.as_ref(), rhs.as_ref()) {
                (PureExpr::Const(ReferenceScalar::I32(a)), PureExpr::Const(ReferenceScalar::I32(b))) => {
                    Some((a == b) == matches!(op, PureBinaryOp::Eq))
                }
                _ => None,
            },
            PureExpr::Unary {
                op: LangUnaryOp::Not,
                arg,
                ..
            } => self.eval_static_bool(arg).map(|b| !b),
            PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs,
                rhs,
                ..
            } => match (self.eval_static_bool(lhs), self.eval_static_bool(rhs)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            PureExpr::Binary {
                op: PureBinaryOp::LogicalOr,
                lhs,
                rhs,
                ..
            } => match (self.eval_static_bool(lhs), self.eval_static_bool(rhs)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    fn emit_let(&mut self, expr: PureExpr, dtype: DType, out: &mut ComputationBlock) -> ValId {
        let dst = self.builder.fresh_val();
        if dtype == DType::Bool {
            if let Some(b) = self.eval_static_bool(&expr) {
                self.const_bools.insert(dst, b);
            }
        }
        if let PureExpr::Val(src) = &expr {
            if let Some(fact) = self.refinements.scalars.get(src).cloned() {
                self.refinements.scalars.insert(dst, fact);
            }
        }
        self.refinements.record_let(dst, dtype, &expr);
        self.builder
            .push_stmt(out, Statement::Let { dst, dtype, expr });
        dst
    }

    fn bind_pat_scalar(&mut self, pat: &Pat, val: ValId, dtype: DType) {
        match pat {
            Pat::Ident(name, _) => {
                self.scalars.insert(name.clone(), (val, dtype));
            }
            Pat::Some(inner, _) => self.bind_pat_scalar(inner, val, dtype),
            Pat::Tuple(ps, _) => {
                for p in ps {
                    self.bind_pat_scalar(p, val, dtype);
                }
            }
            _ => {}
        }
    }

    fn find_into_target_tensor(&self, block: &Block) -> Option<TensorId> {
        for s in &block.stmts {
            match s {
                Stmt::IntoAssign { target, .. } => {
                    if let Some(name) = root_ident_of(target) {
                        if let Some(&tid) = self.tensors.get(&name) {
                            return Some(tid);
                        }
                    }
                }
                Stmt::Expr { expr, .. } => {
                    if let Some(tid) = self.find_into_target_in_expr(expr) {
                        return Some(tid);
                    }
                }
                _ => {}
            }
        }
        if let Some(tail) = &block.tail {
            if let Some(tid) = self.find_into_target_in_expr(tail) {
                return Some(tid);
            }
        }
        None
    }

    fn find_into_target_in_expr(&self, expr: &Expr) -> Option<TensorId> {
        match &expr.kind {
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            }
            | ExprKind::IfLet {
                then_branch,
                else_branch,
                ..
            } => self
                .find_into_target_tensor(then_branch)
                .or_else(|| else_branch.as_ref().and_then(|e| self.find_into_target_in_expr(e))),
            ExprKind::Block(b) | ExprKind::ParFor { body: b, .. } => {
                self.find_into_target_tensor(b)
            }
            ExprKind::Match { arms, .. } => arms
                .iter()
                .find_map(|a| self.find_into_target_in_expr(&a.body)),
            _ => None,
        }
    }

    fn take_contribution(&mut self) -> Option<Vec<(PureExpr, DType)>> {
        self.active_scatter.as_mut()?.captured.take()
    }

    // Lift both arms in their own blocks. Only the chosen arm may evaluate
    // loads, arithmetic or checks. Join its optional scatter contribution
    // into the parent scope, including the active flag for nested conditions.
    fn merge_contributions(
        &mut self,
        previous: Option<Vec<(PureExpr, DType)>>,
        then_values: Option<Vec<(PureExpr, DType)>>,
        joins: &mut Vec<(RegionParam, RegionValue, RegionValue)>,
    ) -> Result<(), LiftError> {
        let Some(scatter) = self.active_scatter.as_mut() else { return Ok(()) };
        let absent = |layout: &[(PureExpr, DType)]| {
            layout.iter().map(|&(_, dt)| {
                (PureExpr::Const(ReferenceScalar::from_bits(dt, 0)), dt)
            }).collect::<Vec<_>>()
        };
        let (left, right) = match (then_values, scatter.captured.take()) {
            (None, None) => {
                scatter.captured = previous;
                return Ok(());
            }
            (Some(left), Some(right)) => (left, right),
            (None, Some(right)) => (absent(&right), right),
            (Some(left), None) => {
                let right = absent(&left);
                (left, right)
            }
        };
        if previous.is_some() {
            return Err(multiple_contributions());
        }
        assert_eq!(left.len(), right.len(), "inconsistent scatter rank");
        let values = left.into_iter().zip(right)
            .map(|(l, r)| self.join_scalar(l, r, joins)).collect();
        self.active_scatter.as_mut().unwrap().captured = Some(values);
        Ok(())
    }

    // A branch merge is a transport, not an implicit truncation. In
    // particular a wide else arm must reach a subsequent refinement intact.
    fn join_scalar(
        &mut self,
        (left, a): (PureExpr, DType),
        (right, b): (PureExpr, DType),
        joins: &mut Vec<(RegionParam, RegionValue, RegionValue)>,
    ) -> (PureExpr, DType) {
        let dt = if a.is_int() && b == DType::U64 { b } else { a };
        let id = self.builder.fresh_val();
        if matches!((a, b), (DType::I32 | DType::U32, DType::I32 | DType::U32)) {
            if let Some(fact) = self.refinements.joined_word(&left, &right) {
                self.refinements.scalars.insert(id, fact);
            }
        }
        joins.push((
            RegionParam::Scalar(id, dt),
            RegionValue::Scalar(cast_pure_if_needed(left, a, dt), dt),
            RegionValue::Scalar(cast_pure_if_needed(right, b, dt), dt),
        ));
        (PureExpr::Val(id), dt)
    }

    /// Merge outer mutable scalars modified in either arm of an `If` / `IfLet` / `Match`
    /// into `joins`, restoring `self.scalars` to `scalars_before` with every modified outer
    /// scalar rebound to its fresh joined SSA `ValId`.
    fn merge_branch_scalars(
        &mut self,
        scalars_before: &BTreeMap<String, (ValId, DType)>,
        scalars_after_then: &BTreeMap<String, (ValId, DType)>,
        scalars_after_else: &BTreeMap<String, (ValId, DType)>,
        assigned_outer: &BTreeSet<String>,
        joins: &mut Vec<(RegionParam, RegionValue, RegionValue)>,
    ) {
        self.scalars = scalars_before.clone();
        for name in assigned_outer {
            let Some(&(v_before, dt_before)) = scalars_before.get(name) else {
                continue;
            };
            let (v_then, dt_then) = scalars_after_then
                .get(name)
                .copied()
                .unwrap_or((v_before, dt_before));
            let (v_else, dt_else) = scalars_after_else
                .get(name)
                .copied()
                .unwrap_or((v_before, dt_before));
            if v_then == v_before && v_else == v_before {
                continue;
            }
            let join_val = self.builder.fresh_val();
            if let Some(fact) = self.refinements.scalars.get(&v_before).cloned() {
                self.refinements.scalars.insert(join_val, fact);
            }
            let then_expr = cast_pure_if_needed(PureExpr::Val(v_then), dt_then, dt_before);
            let else_expr = cast_pure_if_needed(PureExpr::Val(v_else), dt_else, dt_before);
            joins.push((
                RegionParam::Scalar(join_val, dt_before),
                RegionValue::Scalar(then_expr, dt_before),
                RegionValue::Scalar(else_expr, dt_before),
            ));
            self.scalars.insert(name.clone(), (join_val, dt_before));
            self.option_presence.remove(name);
        }
    }

    /// Restore lexical scope after lifting a statically-taken single branch while preserving
    /// any reassignments to outer mutable scalars listed in `assigned_outer`.
    fn commit_scoped_scalar_updates(
        &mut self,
        scalars_before: BTreeMap<String, (ValId, DType)>,
        assigned_outer: &BTreeSet<String>,
    ) {
        let scalars_after = std::mem::replace(&mut self.scalars, scalars_before);
        for name in assigned_outer {
            if let Some(&(v_after, dt_after)) = scalars_after.get(name) {
                if let Some(&(v_before, dt_before)) = self.scalars.get(name) {
                    if v_after != v_before {
                        self.scalars.insert(
                            name.clone(),
                            (v_after, if dt_after == dt_before { dt_before } else { dt_after }),
                        );
                        self.option_presence.remove(name);
                    }
                }
            }
        }
    }

    /// Lower a sequential `for` loop that reassigns one or more outer mutable scalars
    /// (`assigned_outer`) into structured `Statement::While` loop(s) with explicit SSA `carries`,
    /// updating `self.scalars` with the post-loop final carry `ValId`s.
    fn lift_carried_seq_for_domain(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        enumerate_local: Option<&str>,
        body: &Block,
        assigned_outer: &BTreeSet<String>,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let prev_axes = self.axes.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let prev_views = self.view_slices.clone();
        let prev_pool = self.rank1_scan_pool.take();
        let prev_ssm_pool = self.diagonal_ssm_scan_pool.take();

        let iter_axes = self.lower_loop_axes(pat, domain, out)?;
        let mut pat_names = Vec::new();
        collect_pat_names(pat, &mut pat_names);

        // Restore `axes` and `enclosing_par_axes` before entering the `While` nest so the
        // induction variable(s) are bound as carried scalar `ValId`s, not unbound `AxisId`s.
        let all_counted = !iter_axes.is_empty()
            && iter_axes.iter().all(|ax| {
                matches!(
                    ax,
                    IterationDomain::Range { .. } | IterationDomain::RaggedRange { .. }
                )
            });

        if all_counted {
            self.axes = prev_axes.clone();
            self.enclosing_par_axes = prev_par.clone();
            let res = self.lift_carried_while_nest(
                &iter_axes,
                &pat_names,
                enumerate_local,
                body,
                assigned_outer,
                out,
            );
            self.axes = prev_axes;
            self.enclosing_par_axes = prev_par;
            self.view_slices = prev_views;
            self.rank1_scan_pool = prev_pool;
            self.diagonal_ssm_scan_pool = prev_ssm_pool;
            return res;
        }

        // Non-counted domain fallback (e.g. `SpanList` / `Chained`): keep `SeqFor` scope clean.
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::SequentialCarry, true);
        let prev_scalars = self.scalars.clone();
        let mut child = self.builder.new_block(wd);
        self.lift_block_into(body, &mut child)?;
        self.axes = prev_axes;
        self.enclosing_par_axes = prev_par;
        self.view_slices = prev_views;
        self.rank1_scan_pool = prev_pool;
        self.diagonal_ssm_scan_pool = prev_ssm_pool;
        self.scalars = prev_scalars;
        self.builder.push_stmt(
            out,
            Statement::SeqFor {
                domain: wd,
                axes: iter_axes,
                body: child,
            },
        );
        Ok(())
    }

    fn lift_carried_while_nest(
        &mut self,
        axes: &[IterationDomain],
        pat_names: &[String],
        enumerate_local: Option<&str>,
        body: &Block,
        assigned_outer: &BTreeSet<String>,
        out: &mut ComputationBlock,
    ) -> Result<(), LiftError> {
        let Some((first, rest)) = axes.split_first() else {
            self.lift_block_into(body, out)?;
            return Ok(());
        };
        let (init_expr, end_expr, step_expr, idx_dt) = match first {
            IterationDomain::Range {
                start, end, step, ..
            } => (
                self.emit_sym_as_pure(start, out)?,
                self.emit_sym_as_pure(end, out)?,
                self.emit_sym_as_pure(step, out)?,
                DType::I32,
            ),
            IterationDomain::RaggedRange { start, end, .. } => {
                let dt = if pure_expr_is_u32(start) || pure_expr_is_u32(end) {
                    DType::U32
                } else {
                    DType::I32
                };
                let one = if dt == DType::U32 {
                    PureExpr::Const(ReferenceScalar::U32(1))
                } else {
                    PureExpr::Const(ReferenceScalar::I32(1))
                };
                (start.clone(), end.clone(), one, dt)
            }
            _ => unreachable!("lift_carried_while_nest only called for Range/RaggedRange"),
        };

        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let idx_vid = self.builder.fresh_val();

        // Allocate fresh carry SSA `ValId`s for every outer mutable scalar reassigned in `body`.
        let mut carries_meta: Vec<(String, ValId, DType, PureExpr)> = Vec::new();
        for name in assigned_outer {
            if let Some(&(init_vid, dt)) = self.scalars.get(name) {
                let carry_vid = self.builder.fresh_val();
                if let Some(fact) = self.refinements.scalars.get(&init_vid).cloned() {
                    self.refinements.scalars.insert(carry_vid, fact);
                }
                carries_meta.push((name.clone(), carry_vid, dt, PureExpr::Val(init_vid)));
            }
        }

        let scalars_before = self.scalars.clone();
        let axes_before = self.axes.clone();
        let option_presence_before = self.option_presence.clone();

        if let Some(var_name) = pat_names.first() {
            self.axes.remove(var_name);
            self.scalars.insert(var_name.clone(), (idx_vid, idx_dt));
        }
        for (name, carry_vid, dt, _) in &carries_meta {
            self.scalars.insert(name.clone(), (*carry_vid, *dt));
            self.option_presence.remove(name);
        }

        let cond_block = self.builder.new_block(wd);
        let cond = PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Val(idx_vid)),
            rhs: Box::new(end_expr),
            dtype: DType::Bool,
        };

        let mut loop_body = self.builder.new_block(wd);
        if rest.is_empty() {
            if let Some(local_name) = enumerate_local {
                let local_v = self.emit_let(
                    PureExpr::Binary {
                        op: PureBinaryOp::Sub,
                        lhs: Box::new(PureExpr::Val(idx_vid)),
                        rhs: Box::new(init_expr.clone()),
                        dtype: idx_dt,
                    },
                    idx_dt,
                    &mut loop_body,
                );
                self.scalars.insert(local_name.to_string(), (local_v, idx_dt));
            }
            self.lift_block_into(body, &mut loop_body)?;
        } else {
            let next_pat_names = if pat_names.len() > 1 {
                &pat_names[1..]
            } else {
                &[]
            };
            self.lift_carried_while_nest(
                rest,
                next_pat_names,
                enumerate_local,
                body,
                assigned_outer,
                &mut loop_body,
            )?;
        }

        let next_idx = self.emit_let(
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(idx_vid)),
                rhs: Box::new(step_expr),
                dtype: idx_dt,
            },
            idx_dt,
            &mut loop_body,
        );

        let mut carries = Vec::with_capacity(1 + carries_meta.len());
        carries.push((idx_vid, idx_dt, init_expr, PureExpr::Val(next_idx)));
        for (name, carry_vid, dt, init_e) in &carries_meta {
            let (after_vid, after_dt) = self.scalars.get(name).copied().unwrap_or((*carry_vid, *dt));
            let next_expr = cast_pure_if_needed(PureExpr::Val(after_vid), after_dt, *dt);
            carries.push((*carry_vid, *dt, init_e.clone(), next_expr));
        }

        self.builder.push_stmt(
            out,
            Statement::While {
                domain: wd,
                cond_block,
                cond,
                carries,
                body: loop_body,
            },
        );

        self.axes = axes_before;
        self.scalars = scalars_before;
        self.option_presence = option_presence_before;
        for (name, carry_vid, dt, _) in carries_meta {
            self.scalars.insert(name.clone(), (carry_vid, dt));
            self.option_presence.remove(&name);
        }
        Ok(())
    }
}

fn option_word_sentinel(dt: DType) -> Result<ReferenceScalar, LiftError> {
    match dt {
        DType::I32 | DType::U32 | DType::U64 => {
            Ok(crate::compute::interp::absent_index_sentinel(dt))
        }
        _ => Err(LiftError::UnsupportedExpr {
            context: "scalar option without a presence tag".into(),
            kind: format!("{dt:?} has no reserved absence value"),
        }),
    }
}

fn some_payload(expr: &Expr) -> Option<&Expr> {
    let ExprKind::Call { callee, args, .. } = &expr.kind else { return None };
    match (&callee.kind, args.as_slice()) {
        (ExprKind::Ident(tag), [payload]) if tag == "Some" => Some(payload),
        _ => None,
    }
}

/// Keep the presence tag with its payload through if-let and every match arm.
/// Only word-encoded optional indices use their payload as the tag.
struct PatternInput {
    value: ValId,
    dtype: DType,
    presence: Option<PureExpr>,
}

impl PatternInput {
    fn test(&self, some: bool) -> Result<PureExpr, LiftError> {
        if let Some(presence) = &self.presence {
            return Ok(if some {
                presence.clone()
            } else {
                PureExpr::Unary {
                    op: LangUnaryOp::Not, arg: Box::new(presence.clone()), dtype: DType::Bool,
                }
            });
        }
        let op = if some { PureBinaryOp::Ne } else { PureBinaryOp::Eq };
        Ok(refinement::predicate(op, PureExpr::Val(self.value),
            PureExpr::Const(option_word_sentinel(self.dtype)?)))
    }
}

fn resolve_enum_variant_tag(
    segments: &[String],
    module_enums: &BTreeMap<String, EnumDecl>,
) -> Option<u32> {
    let [enum_name, variant_name] = segments else { return None };
    if enum_name == "Option" && variant_name == "None" {
        return Some(u32::MAX);
    }
    if enum_name == "PeekStatus" {
        return match variant_name.as_str() {
            "Pending" => Some(PeekStatus::PENDING as u32),
            "Answered" => Some(PeekStatus::ANSWERED as u32),
            "Failed" => Some(PeekStatus::FAILED as u32),
            _ => None,
        };
    }
    if enum_name == "Chain" {
        return match variant_name.as_str() {
            "Left" => Some(0),
            "Right" => Some(1),
            _ => None,
        };
    }
    let decl = module_enums.get(enum_name)?;
    let index = decl.variants.iter().position(|v| &v.name == variant_name)?;
    decl.unit_code(index)
}

/// With at most two index payloads, the first occupies nonnegative
/// codes and the second counts down immediately below the unit variants.
/// The checker discharges the corresponding index bounds on input.
fn index_variant_base(path: &[String], enums: &BTreeMap<String, EnumDecl>) -> Option<i32> {
    let [name, variant] = path else { return None };
    let decl = enums.get(name)?;
    let mut payloads = decl.variants.iter().filter(|v| matches!(&v.payload, Some(TypeExpr::Index { .. })));
    if &payloads.next()?.name == variant {
        return Some(0);
    }
    if &payloads.next()?.name == variant && payloads.next().is_none() {
        let units = decl.variants.iter().filter(|v| v.payload.is_none()).count();
        return Some(-1 - i32::try_from(units).expect("unit variant count fits i32"));
    }
    None
}

fn index_variant_value(base: i32, value: PureExpr, dt: DType) -> PureExpr {
    let index = cast_pure_if_needed(value, dt, DType::I32);
    if base == 0 { index } else {
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::I32(base))),
            rhs: Box::new(index),
            dtype: DType::I32,
        }
    }
}

fn build_pattern_cond(
    pat: &Pat,
    input: &PatternInput,
    consts: &BTreeMap<String, ConstValue>,
    module_enums: &BTreeMap<String, EnumDecl>,
) -> Result<PureExpr, LiftError> {
    let scr = PureExpr::Val(input.value);
    let scr_dt = input.dtype;
    Ok(match pat {
        Pat::Wildcard(_) | Pat::Ident(_, _) => PureExpr::Const(ReferenceScalar::Bool(true)),
        Pat::Some(_, _) => input.test(true)?,
        Pat::None(_) => input.test(false)?,
        Pat::Tuple(ps, _) => {
            if let Some(first) = ps.first() {
                build_pattern_cond(first, input, consts, module_enums)?
            } else {
                PureExpr::Const(ReferenceScalar::Bool(true))
            }
        }
        Pat::Variant { path, .. } => {
            let vname = path.last().map(String::as_str).unwrap_or("");
            let ename = if path.len() >= 2 {
                path[path.len() - 2].as_str()
            } else {
                ""
            };
            // `PeekStatus` packs its 2-bit tag into the low bits of a `u64` status word.
            if matches!(
                (ename, vname),
                ("" | "PeekStatus", "Pending" | "Answered" | "Failed")
            ) {
                let tag = match vname {
                    "Pending" => PeekStatus::PENDING,
                    "Answered" => PeekStatus::ANSWERED,
                    "Failed" => PeekStatus::FAILED,
                    _ => unreachable!(),
                };
                let masked = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(scr),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(PeekStatus::TAG_MASK))),
                    dtype: DType::U64,
                };
                return Ok(PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(masked),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(tag))),
                    dtype: DType::Bool,
                });
            }
            if let Some(code) = resolve_enum_variant_tag(path, module_enums) {
                let tag = match scr_dt {
                    DType::I32 => ReferenceScalar::I32(code as i32),
                    DType::U64 => ReferenceScalar::U64(u64::from(code)),
                    _ => ReferenceScalar::U32(code),
                };
                return Ok(PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(scr),
                    rhs: Box::new(PureExpr::Const(tag)),
                    dtype: DType::Bool,
                });
            }
            if let Some(base) = index_variant_base(path, module_enums) {
                return Ok(PureExpr::Binary {
                    op: if base == 0 { PureBinaryOp::Ge } else { PureBinaryOp::Le },
                    lhs: Box::new(cast_pure_if_needed(scr, scr_dt, DType::I32)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(base))),
                    dtype: DType::Bool,
                });
            }
            match (ename, vname) {
                ("" | "Option", "Some") => input.test(true)?,
                ("" | "Option", "None") => input.test(false)?,
                _ => {
                    let full = path.join("::");
                    if let Some(ConstValue::EnumVariant { ordinal, .. }) = consts.get(&full) {
                        let tag_scalar = match scr_dt {
                            DType::I32 => ReferenceScalar::I32(*ordinal as i32),
                            DType::U64 => ReferenceScalar::U64(u64::from(*ordinal)),
                            _ => ReferenceScalar::U32(*ordinal),
                        };
                        PureExpr::Binary {
                            op: PureBinaryOp::Eq,
                            lhs: Box::new(scr),
                            rhs: Box::new(PureExpr::Const(tag_scalar)),
                            dtype: DType::Bool,
                        }
                    } else {
                        return Err(LiftError::UnsupportedExpr {
                            context: "match pattern".into(),
                            kind: format!("unresolved enum variant `{full}`"),
                        });
                    }
                }
            }
        }
    })
}

fn conjoin_guards(guards: &[PureExpr]) -> PureExpr {
    let mut iter = guards.iter().cloned();
    let Some(mut acc) = iter.next() else {
        return PureExpr::Const(ReferenceScalar::Bool(true));
    };
    for g in iter {
        acc = PureExpr::Binary {
            op: PureBinaryOp::LogicalAnd,
            lhs: Box::new(acc),
            rhs: Box::new(g),
            dtype: DType::Bool,
        };
    }
    acc
}

fn stmt_uses_prunable_rng(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let { value, .. } => expr_uses_prunable_rng(value),
        Stmt::Expr { expr, .. } => expr_uses_prunable_rng(expr),
        _ => false,
    }
}

fn expr_uses_prunable_rng(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Call { callee, args, .. } => {
            if let ExprKind::Ident(n) = &callee.kind {
                if matches!(n.as_str(), "gumbel" | "gumbel_candidate" | "exact_candidate" | "philox") {
                    return true;
                }
            }
            args.iter().any(expr_uses_prunable_rng)
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_uses_prunable_rng(cond)
                || block_uses_prunable_rng(then_branch)
                || else_branch.as_deref().is_some_and(expr_uses_prunable_rng)
        }
        ExprKind::IfLet {
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            expr_uses_prunable_rng(scrutinee)
                || block_uses_prunable_rng(then_branch)
                || else_branch.as_deref().is_some_and(expr_uses_prunable_rng)
        }
        ExprKind::Block(b) => block_uses_prunable_rng(b),
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_uses_prunable_rng(lhs) || expr_uses_prunable_rng(rhs)
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::Field { receiver: inner, .. } => expr_uses_prunable_rng(inner),
        ExprKind::Tuple(es) => es.iter().any(expr_uses_prunable_rng),
        ExprKind::Match { scrutinee, arms } => {
            expr_uses_prunable_rng(scrutinee)
                || arms.iter().any(|a| expr_uses_prunable_rng(&a.body))
        }
        _ => false,
    }
}

fn block_uses_prunable_rng(block: &Block) -> bool {
    block.stmts.iter().any(stmt_uses_prunable_rng)
        || block.tail.as_deref().is_some_and(expr_uses_prunable_rng)
}

fn block_calls_method(block: &Block, target: &str) -> bool {
    for stmt in &block.stmts {
        let hit = match stmt {
            Stmt::Let { value, .. } => expr_calls_method(value, target),
            Stmt::Assign { target: lhs, value, .. }
            | Stmt::IntoAssign { target: lhs, value, .. } => {
                expr_calls_method(lhs, target) || expr_calls_method(value, target)
            }
            Stmt::Expr { expr, .. } => expr_calls_method(expr, target),
            Stmt::ParFor { body, .. }
            | Stmt::SeqFor { body, .. }
            | Stmt::ReduceByIndex { body, .. } => block_calls_method(body, target),
            Stmt::Return { value: Some(v), .. } => expr_calls_method(v, target),
            _ => false,
        };
        if hit {
            return true;
        }
    }
    block
        .tail
        .as_ref()
        .is_some_and(|t| expr_calls_method(t, target))
}

fn expr_calls_method(expr: &Expr, target: &str) -> bool {
    match &expr.kind {
        ExprKind::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            method == target
                || expr_calls_method(receiver, target)
                || args.iter().any(|a| expr_calls_method(a, target))
        }
        ExprKind::Field { receiver, .. } => expr_calls_method(receiver, target),
        ExprKind::Index { receiver, indices } => {
            expr_calls_method(receiver, target)
                || indices.iter().any(|ia| match ia {
                    IndexArg::Expr(e) => expr_calls_method(e, target),
                    IndexArg::RangeSlice(a, b) => {
                        expr_calls_method(a, target) || expr_calls_method(b, target)
                    }
                    IndexArg::FullSlice => false,
                })
        }
        ExprKind::Call { callee, args, .. } => {
            expr_calls_method(callee, target)
                || args.iter().any(|a| expr_calls_method(a, target))
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_calls_method(lhs, target) || expr_calls_method(rhs, target)
        }
        ExprKind::Unary { expr: inner, .. } => expr_calls_method(inner, target),
        ExprKind::Tuple(es) => es.iter().any(|e| expr_calls_method(e, target)),
        ExprKind::Block(b) => block_calls_method(b, target),
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_calls_method(cond, target)
                || block_calls_method(then_branch, target)
                || else_branch
                    .as_ref()
                    .is_some_and(|eb| expr_calls_method(eb, target))
        }
        ExprKind::IfLet {
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            expr_calls_method(scrutinee, target)
                || block_calls_method(then_branch, target)
                || else_branch
                    .as_ref()
                    .is_some_and(|eb| expr_calls_method(eb, target))
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_calls_method(scrutinee, target)
                || arms.iter().any(|a| expr_calls_method(&a.body, target))
        }
        ExprKind::ParFor { body, .. } => {
            block_calls_method(body, target)
        }
        _ => false,
    }
}

fn collect_view_projection_fields(block: &Block, out: &mut BTreeSet<String>) {
    for stmt in &block.stmts {
        match stmt {
            Stmt::Let { value, .. } => collect_view_projection_fields_expr(value, out),
            Stmt::Assign { target, value, .. } | Stmt::IntoAssign { target, value, .. } => {
                collect_view_projection_fields_expr(target, out);
                collect_view_projection_fields_expr(value, out);
            }
            Stmt::Expr { expr, .. } => collect_view_projection_fields_expr(expr, out),
            Stmt::ParFor { body, .. }
            | Stmt::SeqFor { body, .. }
            | Stmt::ReduceByIndex { body, .. } => collect_view_projection_fields(body, out),
            Stmt::Return { value: Some(v), .. } => collect_view_projection_fields_expr(v, out),
            _ => {}
        }
    }
    if let Some(tail) = &block.tail {
        collect_view_projection_fields_expr(tail, out);
    }
}

fn collect_view_projection_fields_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Field { receiver, field } => {
            if matches!(
                &receiver.kind,
                ExprKind::MethodCall { method, .. } if method == "view"
            ) {
                out.insert(field.clone());
            } else {
                collect_view_projection_fields_expr(receiver, out);
            }
        }
        ExprKind::Index { receiver, indices } => {
            collect_view_projection_fields_expr(receiver, out);
            for ia in indices {
                match ia {
                    IndexArg::Expr(e) => collect_view_projection_fields_expr(e, out),
                    IndexArg::RangeSlice(a, b) => {
                        collect_view_projection_fields_expr(a, out);
                        collect_view_projection_fields_expr(b, out);
                    }
                    IndexArg::FullSlice => {}
                }
            }
        }
        ExprKind::Unary { expr: inner, .. } => collect_view_projection_fields_expr(inner, out),
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_view_projection_fields_expr(lhs, out);
            collect_view_projection_fields_expr(rhs, out);
        }
        ExprKind::Call { callee, args, .. } => {
            collect_view_projection_fields_expr(callee, out);
            for a in args {
                collect_view_projection_fields_expr(a, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_view_projection_fields_expr(receiver, out);
            for a in args {
                collect_view_projection_fields_expr(a, out);
            }
        }
        ExprKind::Block(b) => collect_view_projection_fields(b, out),
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_view_projection_fields_expr(cond, out);
            collect_view_projection_fields(then_branch, out);
            if let Some(eb) = else_branch {
                collect_view_projection_fields_expr(eb, out);
            }
        }
        ExprKind::IfLet {
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            collect_view_projection_fields_expr(scrutinee, out);
            collect_view_projection_fields(then_branch, out);
            if let Some(eb) = else_branch {
                collect_view_projection_fields_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_view_projection_fields_expr(scrutinee, out);
            for a in arms {
                collect_view_projection_fields_expr(&a.body, out);
            }
        }
        ExprKind::ParFor { body, .. }
        | ExprKind::StreamFor { body, .. }
        | ExprKind::Reduce { body, .. }
        | ExprKind::Scan { body, .. } => collect_view_projection_fields(body, out),
        ExprKind::Contract { lhs, rhs, .. } => {
            collect_view_projection_fields_expr(lhs, out);
            collect_view_projection_fields_expr(rhs, out);
        }
        ExprKind::Tuple(es) => {
            for e in es {
                collect_view_projection_fields_expr(e, out);
            }
        }
        _ => {}
    }
}

fn view_field_of(expr: &Expr) -> Option<String> {
    if let ExprKind::Field { receiver, field } = &expr.kind {
        if matches!(&receiver.kind, ExprKind::MethodCall { method, .. } if method == "view") {
            return Some(field.clone());
        }
    }
    None
}

fn root_ident_of(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { receiver, field } => {
            if matches!(
                &receiver.kind,
                ExprKind::MethodCall { method, .. } if method == "view"
            ) {
                Some(field.clone())
            } else {
                root_ident_of(receiver)
            }
        }
        ExprKind::MethodCall { receiver, method, .. } if method == "unwrap" => {
            root_ident_of(receiver)
        }
        ExprKind::Index { receiver, .. } => root_ident_of(receiver),
        ExprKind::Unary { expr: inner, .. } => root_ident_of(inner),
        _ => None,
    }
}

fn collect_pat_names(pat: &Pat, out: &mut Vec<String>) {
    match pat {
        Pat::Ident(s, _) => out.push(s.clone()),
        Pat::Tuple(ps, _) => {
            for p in ps {
                collect_pat_names(p, out);
            }
        }
        Pat::Some(inner, _) => collect_pat_names(inner, out),
        _ => {}
    }
}

fn is_view_type_expr(ty: &TypeExpr) -> bool {
    match ty {
        TypeExpr::ViewRef { .. } | TypeExpr::Shaped { .. } => true,
        TypeExpr::Option(inner) => is_view_type_expr(inner),
        _ => false,
    }
}

fn infer_dims_from_view_type(
    ty: &TypeExpr,
    extents: &[SymExpr],
    dims: &mut BTreeMap<String, SymExpr>,
) {
    match ty {
        TypeExpr::ViewRef { shape, .. } | TypeExpr::Shaped { shape, .. } => {
            for (expr, ext) in shape.iter().zip(extents.iter()) {
                if let ExprKind::Ident(dim_name) = &expr.kind {
                    dims.entry(dim_name.clone()).or_insert_with(|| ext.clone());
                }
            }
        }
        TypeExpr::Option(inner) => infer_dims_from_view_type(inner, extents, dims),
        _ => {}
    }
}

fn decode_recipe_code_bounds(repr: RepresentationId) -> Option<(i32, i32)> {
    let recipe = registry::decode_recipe(repr, DType::F32)?;
    let lo = match recipe.component(registry::QuantizedComponent::CodeMin)? {
        registry::DecodeComponent::Constant(ReferenceScalar::I32(v)) => v,
        _ => return None,
    };
    let hi = match recipe.component(registry::QuantizedComponent::CodeMax)? {
        registry::DecodeComponent::Constant(ReferenceScalar::I32(v)) => v,
        _ => return None,
    };
    Some((lo, hi))
}

fn code_bounds_for_packet(packet: &registry::PackedPacketLayout) -> Option<(i32, i32)> {
    let code_plane = packet.planes.first()?;
    match &code_plane.encoding {
        registry::PlaneEncoding::Packed {
            bits,
            interpretation,
        } => {
            let codes = interpretation.codes(*bits);
            Some((*codes.first()?, *codes.last()?))
        }
        registry::PlaneEncoding::Grid(grid) => {
            let codes = grid.codes();
            Some((*codes.first()?, *codes.last()?))
        }
        registry::PlaneEncoding::FloatCode { format } => {
            if let Some((codebook, _exp)) = format.codebook() {
                let mut lo = i32::MAX;
                let mut hi = i32::MIN;
                for &v in codebook.values {
                    lo = lo.min(i32::from(v));
                    hi = hi.max(i32::from(v));
                }
                if lo <= hi {
                    return Some((lo, hi));
                }
            }
            let bits = format.bits();
            let signed = matches!(
                format.fields(),
                registry::FloatCodeFields::Minifloat(mf) if mf.signed
            );
            if signed {
                let half = 1i32 << bits.saturating_sub(1);
                Some((-half, half - 1))
            } else {
                Some((0, (1i32 << bits) - 1))
            }
        }
        registry::PlaneEncoding::SignedLocal {
            scale_bits,
            interpretation,
        } => {
            let codes = interpretation.codes(*scale_bits);
            let max_abs = codes.iter().map(|c| c.abs()).max()?;
            Some((-max_abs, max_abs))
        }
        registry::PlaneEncoding::Dense(dt) => Some(match dt {
            DType::U32 | DType::U64 => (0, 255),
            _ => (-128, 127),
        }),
    }
}

fn code_bounds_for_repr(repr: RepresentationId) -> (i32, i32) {
    let info = registry::representation_info(repr);
    match &info.kind {
        RepresentationKind::Dense(dt) => match dt {
            DType::U32 | DType::U64 => (0, 255),
            _ => (-128, 127),
        },
        RepresentationKind::Packed(packet) => decode_recipe_code_bounds(repr)
            .or_else(|| code_bounds_for_packet(packet))
            .unwrap_or((-128, 127)),
        RepresentationKind::PackedRows(rows) => decode_recipe_code_bounds(repr)
            .or_else(|| code_bounds_for_packet(&rows.packet))
            .unwrap_or((-128, 127)),
        RepresentationKind::External(_) => {
            if let Some(dst) = registry::representations()
                .iter()
                .find(|dst| registry::representation_conversion(repr, dst.id).is_some())
            {
                if let Some(bounds) = decode_recipe_code_bounds(dst.id) {
                    return bounds;
                }
                let packet = match &dst.kind {
                    RepresentationKind::Packed(p) => Some(p),
                    RepresentationKind::PackedRows(r) => Some(&r.packet),
                    _ => None,
                };
                if let Some(bounds) = packet.and_then(code_bounds_for_packet) {
                    return bounds;
                }
            }
            (-128, 127)
        }
    }
}

/// Returns `true` when `expr` unconditionally calls `.unwrap()` on an optional
/// port that is statically known to be absent (`optional_ports[name] == false`).
fn expr_unwraps_absent_optional_port(
    expr: &Expr,
    optional_ports: &BTreeMap<String, bool>,
) -> bool {
    fn walk_stmt(stmt: &Stmt, optional_ports: &BTreeMap<String, bool>) -> bool {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Expr { expr: value, .. } => {
                expr_unwraps_absent_optional_port(value, optional_ports)
            }
            Stmt::Assign { target, value, .. } => {
                expr_unwraps_absent_optional_port(target, optional_ports)
                    || expr_unwraps_absent_optional_port(value, optional_ports)
            }
            _ => false,
        }
    }
    match &expr.kind {
        ExprKind::MethodCall {
            receiver,
            method,
            args,
        } => {
            if method == "unwrap" && args.is_empty() {
                if let ExprKind::Ident(name) = &receiver.kind {
                    if optional_ports.get(name) == Some(&false) {
                        return true;
                    }
                }
            }
            expr_unwraps_absent_optional_port(receiver, optional_ports)
                || args
                    .iter()
                    .any(|a| expr_unwraps_absent_optional_port(a, optional_ports))
        }
        ExprKind::Block(b) => {
            b.stmts.iter().any(|s| walk_stmt(s, optional_ports))
                || b.tail
                    .as_deref()
                    .is_some_and(|t| expr_unwraps_absent_optional_port(t, optional_ports))
        }
        ExprKind::Call { callee, args, .. } => {
            expr_unwraps_absent_optional_port(callee, optional_ports)
                || args
                    .iter()
                    .any(|a| expr_unwraps_absent_optional_port(a, optional_ports))
        }
        ExprKind::Index { receiver, indices } => {
            expr_unwraps_absent_optional_port(receiver, optional_ports)
                || indices.iter().any(|idx| match idx {
                    IndexArg::Expr(e) => expr_unwraps_absent_optional_port(e, optional_ports),
                    _ => false,
                })
        }
        ExprKind::Tuple(elems) => elems
            .iter()
            .any(|e| expr_unwraps_absent_optional_port(e, optional_ports)),
        ExprKind::Unary { expr: inner, .. } => {
            expr_unwraps_absent_optional_port(inner, optional_ports)
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_unwraps_absent_optional_port(lhs, optional_ports)
                || expr_unwraps_absent_optional_port(rhs, optional_ports)
        }
        _ => false,
    }
}

fn cast_pure_if_needed(expr: PureExpr, from: DType, to: DType) -> PureExpr {
    if from == to {
        expr
    } else {
        PureExpr::Cast {
            arg: Box::new(expr),
            from,
            to,
        }
    }
}

fn pure_expr_is_u32(expr: &PureExpr) -> bool {
    match expr {
        PureExpr::Const(ReferenceScalar::U32(_)) => true,
        PureExpr::Cast { to: DType::U32, .. } => true,
        PureExpr::Binary {
            dtype: DType::U32, ..
        }
        | PureExpr::Unary {
            dtype: DType::U32, ..
        }
        | PureExpr::Select {
            dtype: DType::U32, ..
        } => true,
        _ => false,
    }
}

fn insert_pat_names(pat: &Pat, out: &mut BTreeSet<String>) {
    match pat {
        Pat::Ident(s, _) => {
            out.insert(s.clone());
        }
        Pat::Tuple(ps, _) => {
            for p in ps {
                insert_pat_names(p, out);
            }
        }
        Pat::Some(inner, _) => insert_pat_names(inner, out),
        Pat::Variant { fields, .. } => match fields {
            VariantPatFields::Unit => {}
            VariantPatFields::Tuple(ps) => {
                for p in ps {
                    insert_pat_names(p, out);
                }
            }
            VariantPatFields::Struct(named) => {
                for (fname, sub_pat) in named {
                    if let Some(sp) = sub_pat {
                        insert_pat_names(sp, out);
                    } else {
                        out.insert(fname.clone());
                    }
                }
            }
        },
        Pat::Wildcard(_) | Pat::None(_) => {}
    }
}

fn collect_assigned_scalars_in_block(
    block: &Block,
    outer: &BTreeMap<String, (ValId, DType)>,
    shadowed: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let mut local_shadowed = shadowed.clone();
    for stmt in &block.stmts {
        collect_assigned_scalars_in_stmt(stmt, outer, &mut local_shadowed, out);
    }
    if let Some(tail) = &block.tail {
        collect_assigned_scalars_in_expr(tail, outer, &local_shadowed, out);
    }
}

fn collect_assigned_scalars_in_stmt(
    stmt: &Stmt,
    outer: &BTreeMap<String, (ValId, DType)>,
    shadowed: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match stmt {
        Stmt::Let { pat, value, .. } => {
            collect_assigned_scalars_in_expr(value, outer, shadowed, out);
            insert_pat_names(pat, shadowed);
        }
        Stmt::Assign { target, value, .. } | Stmt::IntoAssign { target, value, .. } => {
            collect_assigned_scalars_in_expr(value, outer, shadowed, out);
            if let ExprKind::Ident(name) = &target.kind {
                if !shadowed.contains(name) && outer.contains_key(name) {
                    out.insert(name.clone());
                }
            } else {
                collect_assigned_scalars_in_expr(target, outer, shadowed, out);
            }
        }
        Stmt::SeqFor {
            pat, domain, body, ..
        }
        | Stmt::ParFor {
            pat, domain, body, ..
        }
        | Stmt::ReduceByIndex {
            pat, domain, body, ..
        } => {
            collect_assigned_scalars_in_expr(domain, outer, shadowed, out);
            let mut inner_shadowed = shadowed.clone();
            insert_pat_names(pat, &mut inner_shadowed);
            collect_assigned_scalars_in_block(body, outer, &inner_shadowed, out);
        }
        Stmt::Return { value, .. } => {
            if let Some(v) = value {
                collect_assigned_scalars_in_expr(v, outer, shadowed, out);
            }
        }
        Stmt::Expr { expr, .. } => {
            collect_assigned_scalars_in_expr(expr, outer, shadowed, out);
        }
        _ => {}
    }
}

fn collect_assigned_scalars_in_expr(
    expr: &Expr,
    outer: &BTreeMap<String, (ValId, DType)>,
    shadowed: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Block(b) => {
            collect_assigned_scalars_in_block(b, outer, shadowed, out);
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_assigned_scalars_in_expr(cond, outer, shadowed, out);
            collect_assigned_scalars_in_block(then_branch, outer, shadowed, out);
            if let Some(eb) = else_branch {
                collect_assigned_scalars_in_expr(eb, outer, shadowed, out);
            }
        }
        ExprKind::IfLet {
            pat,
            scrutinee,
            then_branch,
            else_branch,
        } => {
            collect_assigned_scalars_in_expr(scrutinee, outer, shadowed, out);
            let mut inner_shadowed = shadowed.clone();
            insert_pat_names(pat, &mut inner_shadowed);
            collect_assigned_scalars_in_block(then_branch, outer, &inner_shadowed, out);
            if let Some(eb) = else_branch {
                collect_assigned_scalars_in_expr(eb, outer, shadowed, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_assigned_scalars_in_expr(scrutinee, outer, shadowed, out);
            for arm in arms {
                let mut inner_shadowed = shadowed.clone();
                insert_pat_names(&arm.pat, &mut inner_shadowed);
                collect_assigned_scalars_in_expr(&arm.body, outer, &inner_shadowed, out);
            }
        }
        ExprKind::Unary { expr: inner, .. } => {
            collect_assigned_scalars_in_expr(inner, outer, shadowed, out);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_assigned_scalars_in_expr(lhs, outer, shadowed, out);
            collect_assigned_scalars_in_expr(rhs, outer, shadowed, out);
        }
        ExprKind::Call { callee, args, .. } => {
            collect_assigned_scalars_in_expr(callee, outer, shadowed, out);
            for a in args {
                collect_assigned_scalars_in_expr(a, outer, shadowed, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_assigned_scalars_in_expr(receiver, outer, shadowed, out);
            for a in args {
                collect_assigned_scalars_in_expr(a, outer, shadowed, out);
            }
        }
        ExprKind::Index { receiver, indices } => {
            collect_assigned_scalars_in_expr(receiver, outer, shadowed, out);
            for idx in indices {
                match idx {
                    IndexArg::Expr(e) => collect_assigned_scalars_in_expr(e, outer, shadowed, out),
                    IndexArg::RangeSlice(a, b) => {
                        collect_assigned_scalars_in_expr(a, outer, shadowed, out);
                        collect_assigned_scalars_in_expr(b, outer, shadowed, out);
                    }
                    IndexArg::FullSlice => {}
                }
            }
        }
        ExprKind::Field { receiver, .. } => {
            collect_assigned_scalars_in_expr(receiver, outer, shadowed, out);
        }
        ExprKind::Tuple(elems) => {
            for e in elems {
                collect_assigned_scalars_in_expr(e, outer, shadowed, out);
            }
        }
        ExprKind::Range { start, end } => {
            collect_assigned_scalars_in_expr(start, outer, shadowed, out);
            collect_assigned_scalars_in_expr(end, outer, shadowed, out);
        }
        ExprKind::ParFor {
            pat, domain, body, ..
        }
        | ExprKind::Reduce {
            pat, domain, body, ..
        } => {
            collect_assigned_scalars_in_expr(domain, outer, shadowed, out);
            let mut inner_shadowed = shadowed.clone();
            insert_pat_names(pat, &mut inner_shadowed);
            collect_assigned_scalars_in_block(body, outer, &inner_shadowed, out);
        }
        ExprKind::Scan {
            pat, domain, body, ..
        } => {
            collect_assigned_scalars_in_expr(domain, outer, shadowed, out);
            let mut inner_shadowed = shadowed.clone();
            insert_pat_names(pat, &mut inner_shadowed);
            collect_assigned_scalars_in_block(body, outer, &inner_shadowed, out);
        }
        ExprKind::StreamFor {
            pat, domain, body, ..
        } => {
            collect_assigned_scalars_in_expr(domain, outer, shadowed, out);
            let mut inner_shadowed = shadowed.clone();
            insert_pat_names(pat, &mut inner_shadowed);
            collect_assigned_scalars_in_block(body, outer, &inner_shadowed, out);
        }
        _ => {}
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DirectEpilogueVal {
    Raw,
    CastTo(DType),
    RoundTo { repr: RepresentationId, dtype: DType },
}

fn resolve_direct_epilogue_val(
    expr: &PureExpr,
    accum_dtype: DType,
    aliases: &BTreeMap<ValId, DirectEpilogueVal>,
) -> Option<DirectEpilogueVal> {
    match expr {
        PureExpr::Val(v) => aliases.get(v).copied(),
        PureExpr::Cast { arg, from, to } if *from == accum_dtype => {
            if let PureExpr::Val(v) = arg.as_ref() {
                if aliases.get(v) == Some(&DirectEpilogueVal::Raw) {
                    return if *to == accum_dtype {
                        Some(DirectEpilogueVal::Raw)
                    } else {
                        Some(DirectEpilogueVal::CastTo(*to))
                    };
                }
            }
            None
        }
        PureExpr::RoundTo { arg, repr, dtype } => {
            if let PureExpr::Val(v) = arg.as_ref() {
                if aliases.get(v) == Some(&DirectEpilogueVal::Raw) {
                    return Some(DirectEpilogueVal::RoundTo {
                        repr: *repr,
                        dtype: *dtype,
                    });
                }
            }
            None
        }
        _ => None,
    }
}

fn tensor_may_alias_storage(
    tid: TensorId,
    target_tid: TensorId,
    target_storage: StorageId,
    builder: &ComputationBuilder,
) -> bool {
    if tid == target_tid {
        return true;
    }
    match builder.physical_view(tid) {
        Some(view) => view.storage == target_storage,
        // Fail closed when a tensor lacks a known physical `StorageId`.
        None => true,
    }
}

fn stmt_may_access_storage(
    stmt: &Statement,
    target_tid: TensorId,
    target_storage: StorageId,
    builder: &ComputationBuilder,
) -> bool {
    match stmt {
        Statement::Let { .. } | Statement::DivRem { .. } => false,
        Statement::Load { tensor, .. } | Statement::Store { tensor, .. } => {
            tensor_may_alias_storage(*tensor, target_tid, target_storage, builder)
        }
        Statement::Contract(spec) => {
            tensor_may_alias_storage(spec.lhs.tensor, target_tid, target_storage, builder)
                || tensor_may_alias_storage(spec.rhs.tensor, target_tid, target_storage, builder)
                || spec
                    .lhs
                    .aux_planes
                    .iter()
                    .any(|&t| tensor_may_alias_storage(t, target_tid, target_storage, builder))
                || spec
                    .rhs
                    .aux_planes
                    .iter()
                    .any(|&t| tensor_may_alias_storage(t, target_tid, target_storage, builder))
                || spec.lhs.input_transform.is_some_and(|x| {
                    tensor_may_alias_storage(x.source_view, target_tid, target_storage, builder)
                })
                || spec.rhs.input_transform.is_some_and(|x| {
                    tensor_may_alias_storage(x.source_view, target_tid, target_storage, builder)
                })
                || spec.epilogue.as_ref().is_some_and(|ep| {
                    ep.output_tensor.is_some_and(|t| {
                        tensor_may_alias_storage(t, target_tid, target_storage, builder)
                    }) || ep
                        .body
                        .stmts
                        .iter()
                        .any(|(_, s)| stmt_may_access_storage(s, target_tid, target_storage, builder))
                })
        }
        Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => body
            .stmts
            .iter()
            .any(|(_, s)| stmt_may_access_storage(s, target_tid, target_storage, builder)),
        Statement::ReduceByIndex { dst, body, .. } => {
            tensor_may_alias_storage(*dst, target_tid, target_storage, builder)
                || body
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_may_access_storage(s, target_tid, target_storage, builder))
        }
        Statement::While {
            cond_block, body, ..
        } => {
            cond_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_may_access_storage(s, target_tid, target_storage, builder))
                || body
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_may_access_storage(s, target_tid, target_storage, builder))
        }
        Statement::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_may_access_storage(s, target_tid, target_storage, builder))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_may_access_storage(s, target_tid, target_storage, builder))
        }
        // Fail closed on any opaque, side-effectful, or structured memory/synchronization stmt.
        Statement::Reduce { .. }
        | Statement::Scan { .. }
        | Statement::Repack { .. }
        | Statement::Publish { .. }
        | Statement::Check { .. }
        | Statement::Return { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingStream { .. }
        | Statement::RingAwait { .. }
        | Statement::RingPeek { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => true,
    }
}

/// Absorb trailing direct store epilogues (`out[m, n] = raw | Cast(raw)` and batched rank-3
/// `out[m, g, n]` / `out[g, m, n] = raw | Cast(raw)`) directly into `ContractSpec.epilogue`
/// so downstream partitioning (`collect_fissionable_contract_par_fors`), lowering (`to_loop_ir`),
/// and codegen emit a single contraction launch writing directly to `out` with zero scratch
/// materialization and zero fissioned epilogue launch.
fn absorb_direct_contract_epilogues(block: &mut ComputationBlock, builder: &mut ComputationBuilder) {
    for (_, stmt) in &mut block.stmts {
        match stmt {
            Statement::ParFor { axes, body, .. } => {
                absorb_direct_contract_epilogues(body, builder);
                try_absorb_direct_contract_epilogue_in_par_for(axes, body, builder);
            }
            Statement::SeqFor { body, .. } | Statement::ReduceByIndex { body, .. } => {
                absorb_direct_contract_epilogues(body, builder);
            }
            Statement::While {
                cond_block, body, ..
            } => {
                absorb_direct_contract_epilogues(cond_block, builder);
                absorb_direct_contract_epilogues(body, builder);
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                absorb_direct_contract_epilogues(then_block, builder);
                absorb_direct_contract_epilogues(else_block, builder);
            }
            Statement::Reduce {
                pre_prune_body,
                element_body,
                ..
            } => {
                if let Some(pre) = pre_prune_body {
                    absorb_direct_contract_epilogues(pre, builder);
                }
                absorb_direct_contract_epilogues(element_body, builder);
            }
            Statement::Contract(spec) => {
                if let Some(ep) = &mut spec.epilogue {
                    absorb_direct_contract_epilogues(&mut ep.body, builder);
                }
            }
            _ => {}
        }
    }
}

/// An ordered output body must compute the same element on every path.
/// Restrict it to scalar dataflow, total branches and nonempty counted
/// loops. Checks, potentially faulting operations, extra writes and reads
/// through aliases remain in the original enclosing block.
fn ordered_contract_destination(
    stmts: &[(crate::StmtId, Statement)],
    inputs: &BTreeSet<ValId>,
) -> Option<(TensorId, Vec<PureExpr>)> {
    let ((_, last), prefix) = stmts.split_last()?;
    let mut dependent = inputs.clone();
    let uses_acc = |expr: &PureExpr, values: &BTreeSet<ValId>| {
        let mut refs = Vec::new();
        super::to_loop_ir::collect_pure_vals(expr, &mut refs);
        refs.iter().any(|id| values.contains(id))
    };
    for (_, stmt) in prefix {
        let Statement::Let { dst, expr, .. } = stmt else { return None };
        if uses_acc(expr, &dependent) {
            dependent.insert(*dst);
        }
    }
    let nested = |block: &ComputationBlock| {
        if !block.yields.is_empty() || !block.params.is_empty() || !block.local_scratches.is_empty() {
            return None;
        }
        ordered_contract_destination(&block.stmts, &dependent)
    };
    match last {
        Statement::Store { tensor, indices, value, .. } if uses_acc(value, &dependent) => {
            Some((*tensor, indices.clone()))
        }
        Statement::If { then_block, else_block, joins, .. } if joins.is_empty() => {
            let dest = nested(then_block)?;
            (nested(else_block)? == dest).then_some(dest)
        }
        Statement::SeqFor { axes, body, .. } if axes.iter().all(|axis| matches!(
            axis, IterationDomain::Range {
                start: SymExpr::Const(start), end: SymExpr::Const(end), step: SymExpr::Const(1), ..
            } if start < end
        )) => nested(body),
        _ => None,
    }
}

fn try_absorb_direct_contract_epilogue_in_par_for(
    axes: &[IterationDomain],
    body: &mut ComputationBlock,
    builder: &mut ComputationBuilder,
) {
    if !body.yields.is_empty() || !body.local_scratches.is_empty() || body.stmts.len() < 2 {
        return;
    }
    let all_canonical = !axes.is_empty()
        && axes.iter().all(|ax| {
            matches!(
                ax,
                IterationDomain::Range {
                    start: SymExpr::Const(0),
                    step: SymExpr::Const(1),
                    ..
                }
            )
        });
    if !all_canonical {
        return;
    }

    // Require exactly one `Statement::Contract` in `body.stmts`.
    let mut contract_idx: Option<usize> = None;
    for (idx, (_, stmt)) in body.stmts.iter().enumerate() {
        if matches!(stmt, Statement::Contract(_)) {
            if contract_idx.is_some() {
                return;
            }
            contract_idx = Some(idx);
        }
    }
    let Some(c_idx) = contract_idx else {
        return;
    };
    let st_idx = body.stmts.len() - 1;
    if c_idx >= st_idx {
        return;
    }

    // Extract contract metadata and validate structural preconditions.
    let (accum_val, accum_dtype, m_ax, n_ax, b_ax, lhs_tid, rhs_tid, contract_domain) = {
        let Statement::Contract(spec) = &body.stmts[c_idx].1 else {
            return;
        };
        if spec.epilogue.is_some()
            || spec.outputs.len() != 1
            || spec.m_axes.len() != 1
            || spec.n_axes.len() != 1
            || spec.batch_axes.len() > 1
        {
            return;
        }
        let (av, adt) = spec.outputs[0];
        (
            av,
            adt,
            spec.m_axes[0].clone(),
            spec.n_axes[0].clone(),
            spec.batch_axes.first().cloned(),
            spec.lhs.tensor,
            spec.rhs.tensor,
            spec.domain,
        )
    };

    let suffix = &body.stmts[c_idx + 1..];
    let direct = (|| {
        let ((_, Statement::Store { tensor, indices, value, .. }), prefix) = suffix.split_last()?
            else { return None };
        let mut aliases = BTreeMap::from([(accum_val, DirectEpilogueVal::Raw)]);
        for (_, stmt) in prefix {
            let Statement::Let { dst, expr, .. } = stmt else { return None };
            let resolved = resolve_direct_epilogue_val(expr, accum_dtype, &aliases)?;
            aliases.insert(*dst, resolved);
        }
        let value = resolve_direct_epilogue_val(value, accum_dtype, &aliases)?;
        Some((*tensor, indices.clone(), value))
    })();
    let (out_tid, indices, resolved_val) = if let Some((tid, ix, val)) = direct {
        (tid, ix, Some(val))
    } else {
        if c_idx != 0 || b_ax.is_some() || accum_dtype != DType::F32 {
            return;
        }
        // A failed direct conversion proof must not become a direct
        // store later by peeling several precision-changing wrappers.
        if matches!(suffix, [(_, Statement::Store {
            value: PureExpr::Cast { .. } | PureExpr::RoundTo { .. }, ..
        })]) {
            return;
        }
        let Some((tid, ix)) = ordered_contract_destination(suffix, &BTreeSet::from([accum_val]))
            else { return };
        if ix != [PureExpr::Axis(m_ax.axis), PureExpr::Axis(n_ax.axis)] {
            return;
        }
        (tid, ix, None)
    };

    // Validate `out_tid`'s physical view (dense f32/f16/bf16, non-slab, known `StorageId`).
    let Some(out_view) = builder.physical_view(out_tid) else {
        return;
    };
    let out_storage = out_view.storage;
    if out_view.slab.is_some() {
        return;
    }

    // Fail closed if `out_tid`'s `StorageId` aliases any contraction operand (LHS, RHS, aux planes,
    // input transforms) or any prologue statement (reads, writes, or opaque/effectful ops).
    if tensor_may_alias_storage(lhs_tid, out_tid, out_storage, builder)
        || tensor_may_alias_storage(rhs_tid, out_tid, out_storage, builder)
    {
        return;
    }
    if let Statement::Contract(spec) = &body.stmts[c_idx].1 {
        if spec
            .lhs
            .aux_planes
            .iter()
            .chain(spec.rhs.aux_planes.iter())
            .any(|&t| tensor_may_alias_storage(t, out_tid, out_storage, builder))
            || spec.lhs.input_transform.is_some_and(|x| {
                tensor_may_alias_storage(x.source_view, out_tid, out_storage, builder)
            })
            || spec.rhs.input_transform.is_some_and(|x| {
                tensor_may_alias_storage(x.source_view, out_tid, out_storage, builder)
            })
        {
            return;
        }
    }
    if body.stmts[..c_idx]
        .iter()
        .any(|(_, s)| stmt_may_access_storage(s, out_tid, out_storage, builder))
    {
        return;
    }
    let RepresentationKind::Dense(storage_dtype) = registry::representation_info(out_view.repr).kind
    else {
        return;
    };
    if !matches!(storage_dtype, DType::F32 | DType::F16 | DType::BF16) {
        return;
    }
    let dtype_matches = match resolved_val.as_ref() {
        None => storage_dtype == DType::F32,
        Some(DirectEpilogueVal::Raw) => accum_dtype == storage_dtype,
        Some(DirectEpilogueVal::CastTo(to)) => *to == storage_dtype && accum_dtype == DType::F32,
        Some(DirectEpilogueVal::RoundTo { repr, dtype }) => {
            *repr == out_view.repr && *dtype == storage_dtype && accum_dtype == DType::F32
        }
    };
    if !dtype_matches {
        return;
    }

    // Rows and batch axes must agree exactly. A rank-two output may
    // contain a statically bounded interval of the physical columns.
    let indices_and_extents_match = match &b_ax {
        None => {
            indices.len() == 2
                && out_view.extents.len() == 2
                && indices[0] == PureExpr::Axis(m_ax.axis)
                && out_view.extents[0].simplify() == m_ax.extent.simplify()
                && super::ContractColumn::parse(&indices[1])
                    .and_then(|column| column.base_in(&n_ax, out_view))
                    .is_some()
        }
        Some(batch) => {
            indices.len() == 3
                && out_view.extents.len() == 3
                && ((indices[0] == PureExpr::Axis(m_ax.axis)
                    && indices[1] == PureExpr::Axis(batch.axis)
                    && indices[2] == PureExpr::Axis(n_ax.axis)
                    && out_view.extents[0].simplify() == m_ax.extent.simplify()
                    && out_view.extents[1].simplify() == batch.extent.simplify()
                    && out_view.extents[2].simplify() == n_ax.extent.simplify())
                    || (indices[0] == PureExpr::Axis(batch.axis)
                        && indices[1] == PureExpr::Axis(m_ax.axis)
                        && indices[2] == PureExpr::Axis(n_ax.axis)
                        && out_view.extents[0].simplify() == batch.extent.simplify()
                        && out_view.extents[1].simplify() == m_ax.extent.simplify()
                        && out_view.extents[2].simplify() == n_ax.extent.simplify()))
        }
    };
    if !indices_and_extents_match {
        return;
    }

    // Absorb the trailing direct store into `ContractSpec.epilogue`.
    let st_sid = body.stmts[st_idx].0;
    let ep_domain = builder.add_work_domain(WorkDomainKind::StraightLine, true);
    let ep_scope = builder.fresh_scope();
    builder.set_work_domain_observable(contract_domain, true);
    let Some(resolved_val) = resolved_val else {
        // Preserve statement identity, lexical floors, and nested scopes.
        let mut stmts = body.stmts.split_off(c_idx + 1);
        if let Some((_, Statement::Store { scope, .. })) = stmts.last_mut() {
            *scope = ep_scope;
        }
        let Statement::Contract(spec) = &mut body.stmts[c_idx].1 else { unreachable!() };
        spec.epilogue = Some(ContractEpilogue {
            accum_val,
            body: ComputationBlock {
                scope: ep_scope,
                domain: ep_domain,
                params: vec![],
                stmts,
                yields: vec![],
                local_scratches: vec![],
            },
            output_tensor: Some(out_tid),
        });
        return;
    };
    let simplified_val = match resolved_val {
        DirectEpilogueVal::Raw => PureExpr::Val(accum_val),
        DirectEpilogueVal::CastTo(to) => PureExpr::Cast {
            arg: Box::new(PureExpr::Val(accum_val)),
            from: accum_dtype,
            to,
        },
        DirectEpilogueVal::RoundTo { repr, dtype } => PureExpr::RoundTo {
            arg: Box::new(PureExpr::Val(accum_val)),
            repr,
            dtype,
        },
    };
    // Every eliminated alias or cast was proved above to depend solely on
    // this accumulator. Keep its lexical floor on that producer before
    // resolving observable demands. The store retains its own identity.
    let producer = body.stmts[c_idx].0;
    for (id, _) in &body.stmts[c_idx + 1..st_idx] {
        builder.fold_lexical_floor(*id, producer);
    }
    body.stmts.truncate(c_idx + 1);
    if let Statement::Contract(spec) = &mut body.stmts[c_idx].1 {
        spec.epilogue = Some(ContractEpilogue {
            accum_val,
            body: ComputationBlock {
                scope: ep_scope,
                domain: ep_domain,
                params: vec![],
                stmts: vec![(
                    st_sid,
                    Statement::Store {
                        scope: ep_scope,
                        tensor: out_tid,
                        indices,
                        value: simplified_val,
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            output_tensor: Some(out_tid),
        });
    }
}

#[cfg(test)]
mod code_bounds_tests {
    use super::*;

    #[test]
    fn ordered_pick_preserves_input_payloads() {
        use crate::compute::interp::eval_computation;
        use crate::interp::{InterpArg, InterpTensor};
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
        let source = r#"
            exact fn choose(x: f32, limit: f32, out: &mut [3] f32) {
                out[0] = if x > limit { limit } else { x };
                out[1] = if x < limit { limit } else { x };
                if x > limit { out[2] = x; }
            }
        "#;
        let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
        let mono = monomorphize_entry(&checked, "choose", StagedBindings::default(), PrecisionContract::Exact).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let output = lifted.param_tensors[&mono.entry.schema.parameters[2].id];
        let stmts = &lifted.program.body.stmts;
        assert_eq!(stmts.iter().filter(|(_, s)| matches!(s,
            Statement::Let { expr: PureExpr::Select { .. }, .. })).count(), 2);
        assert_eq!(stmts.iter().filter(|(_, s)| matches!(s, Statement::If { .. })).count(), 1);
        let lowered = crate::compute::to_loop_ir::lower_computation_to_loop_ir(&lifted.program).unwrap();
        let nan = f32::from_bits(0x7fc1_2345);
        for (x, limit) in [(nan, 1.), (1., nan), (-0., 0.), (0., -0.), (2., 1.), (-2., -1.)] {
            let word = |v: f32| ReferenceScalar::F32(v.to_bits());
            let args = [
                InterpArg::Scalar(word(x)), InterpArg::Scalar(word(limit)),
                InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[0.; 3])),
            ];
            let expected = [
                word(if x > limit { limit } else { x }),
                word(if x < limit { limit } else { x }),
                word(if x > limit { x } else { 0. }),
            ];
            assert_eq!(eval_computation(&lifted.program, &args).tensors[&output].data, expected);
            assert_eq!(crate::interp::eval_program(&lowered, &args).tensors[output.0 as usize].data, expected);
        }
    }

    #[test]
    fn symbolic_ranges_follow_shadowing_assignments_joins_and_loop_carries() {
        use crate::compute::interp::eval_computation;
        use crate::interp::{InterpArg, InterpTensor};
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
        let source = r#"
            fn visit(flag: u32, out: &mut [5] u32) {
                let bound = 1;
                bound = 2;
                for i in 0..bound { out[0] = out[0] + 1u32; }
                if flag != 0u32 {
                    bound = 3;
                    let bound = 7;
                    for j in 0..bound { out[1] = out[1] + 1u32; }
                }
                for j in 0..bound { out[2] = out[2] + 1u32; }
                for bit in 0..4 { bound = bound + 1; }
                for bound in 0..bound { out[3] = out[3] + 1u32; }
                let bound = bound + 1;
                for j in 0..bound { out[4] = out[4] + 1u32; }
            }
        "#;
        let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
        let mono = monomorphize_entry(&checked, "visit", StagedBindings::default(), PrecisionContract::Exact).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let output = lifted.param_tensors[&mono.entry.schema.parameters[1].id];
        let lowered = crate::compute::to_loop_ir::lower_computation_to_loop_ir(&lifted.program).unwrap();
        for (flag, expected) in [(0, [2, 0, 2, 6, 7]), (1, [2, 7, 3, 7, 8])] {
            let args = [
                InterpArg::Scalar(ReferenceScalar::U32(flag)),
                InterpArg::Tensor(InterpTensor::from_u32(vec![5], &[0; 5])),
            ];
            let result = eval_computation(&lifted.program, &args);
            assert_eq!(result.tensors[&output].data, expected.map(ReferenceScalar::U32));
            let result = crate::interp::eval_program(&lowered, &args);
            assert_eq!(result.tensors[output.0 as usize].data, expected.map(ReferenceScalar::U32));
        }
    }

    #[test]
    fn topk_required_index_needs_full_non_nan_domain() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings};
        for (bound, score, extent, full) in [
            ("K <= N", "rank(scores[i])", None, true),
            ("K <= N", "rank(scores[i])", Some(256), true),
            ("K <= N", "scores[i]", None, false),
            ("K <= N || N == 0", "rank(scores[i])", None, false),
            ("K <= N || N == 1", "rank(scores[i])", Some(1), false),
        ] {
            let source = format!("
                fn rank(x: f32) -> f32 {{ if x == x {{ x }} else {{ -inf }} }}
                fn choose<dim N, const K: u32>(scores: &[N] f32, ids: &mut [K] Index<N>)
                where {bound} {{
                    let top = reduce(TopK<K, HighestIndex, CanonicalPosZero, ExcludeNaN>)
                        for i in 0..N {{ ({score}, i) }};
                    for r in 0..K {{ ids[r] = top[r].index; }}
                }}
            ");
            let checked = check_module(&source, &parse_module(&source).unwrap()).unwrap();
            let mut bindings = StagedBindings::default();
            bindings.consts.insert("K".into(), ConstValue::U32(2));
            if let Some(n) = extent {
                bindings.known_dims.insert("N".into(), n);
            }
            let mono = monomorphize_entry(&checked, "choose", bindings, PrecisionContract::Exact).unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            assert_eq!(lifted.check_sites.is_empty(), full, "{source}: {:?}", lifted.program.body);
        }
    }

    #[test]
    fn topk_requires_a_staged_width_and_preserves_index_order() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
        };
        let source = r#"
            fn choose<dim N, const K: u32>(scores: &[N] f32, values: &mut [K] f32) {
                let top = reduce(TopK<K, HighestIndex, CanonicalPosZero, ExcludeNaN>)
                    for i in 0..N { (scores[i], i) };
                for r in 0..K { values[r] = top[r].value; }
            }
        "#;
        let compile = |src: &str, bindings: StagedBindings| {
            let checked = check_module(src, &parse_module(src).unwrap()).unwrap();
            let mono = monomorphize_entry(
                &checked,
                "choose",
                bindings,
                PrecisionContract::Exact,
            )
            .unwrap();
            lift_monomorphized_entry(&mono)
        };
        let dynamic = source.replace("const K: u32", "dim K");
        assert!(matches!(
            compile(&dynamic, StagedBindings::default()),
            Err(LiftError::UnsupportedExpr { context, .. }) if context == "TopK law"
        ));
        for k in [1, 3, 10, 128] {
            let mut bindings = StagedBindings::default();
            bindings.consts.insert("K".into(), ConstValue::U32(k));
            let lifted = compile(source, bindings).unwrap();
            assert!(lifted.program.body.stmts.iter().any(|(_, stmt)| matches!(
                stmt,
                Statement::Reduce {
                    law: CertifiedLaw::TopK { k: width, tie: TieBreakLaw::HighestIndex, .. },
                    ..
                } if *width == k
            )));
        }
    }

    #[test]
    fn direct_contract_epilogue_absorbed_for_project_rows_and_attention_project() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
        };

        // 1. project_rows (weight_scale=None, Y=bf16) -> epilogue absorbed!
        let dense_src = include_str!("../../../../../engine/kernels/computations/dense.seismic");
        let parsed = parse_module(dense_src).expect("parse dense.seismic");
        let checked = check_module(dense_src, &parsed).expect("check dense.seismic");
        let mut pr_bindings = StagedBindings::default();
        pr_bindings
            .reprs
            .insert("A".to_owned(), registry::representation("bf16").unwrap());
        pr_bindings
            .reprs
            .insert("W".to_owned(), registry::representation("q8g32s").unwrap());
        pr_bindings
            .reprs
            .insert("Y".to_owned(), registry::representation("bf16").unwrap());
        pr_bindings
            .optional_ports
            .insert("weight_scale".to_owned(), false);
        pr_bindings
            .optional_ports
            .insert("weight_bound".to_owned(), false);
        let mono = monomorphize_entry(
            &checked,
            "project_rows",
            pr_bindings.clone(),
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("mono");
        let lifted = lift_monomorphized_entry(&mono).expect("lift project_rows");
        let mut found_contract = false;
        for (_, stmt) in &lifted.program.body.stmts {
            if let Statement::ParFor { body, .. } = stmt {
                assert_eq!(
                    body.stmts.len(),
                    1,
                    "project_rows ParFor must have 1 stmt (absorbed epilogue), got: {:#?}",
                    body.stmts
                );
                if let Statement::Contract(spec) = &body.stmts[0].1 {
                    found_contract = true;
                    assert!(
                        spec.epilogue.is_some(),
                        "project_rows Contract must have absorbed epilogue"
                    );
                    assert!(
                        spec.epilogue.as_ref().unwrap().output_tensor.is_some(),
                        "project_rows epilogue must set output_tensor"
                    );
                }
            }
        }
        assert!(found_contract, "must find Contract in project_rows");

        // 2. project_rows with weight_scale=Some -> must NOT absorb (preserves raw * s[0])!
        let mut pr_scaled_bindings = pr_bindings.clone();
        pr_scaled_bindings
            .optional_ports
            .insert("weight_scale".to_owned(), true);
        let mono_s = monomorphize_entry(
            &checked,
            "project_rows",
            pr_scaled_bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("mono scaled");
        let lifted_s = lift_monomorphized_entry(&mono_s).expect("lift project_rows scaled");
        for (_, stmt) in &lifted_s.program.body.stmts {
            if let Statement::ParFor { body, .. } = stmt {
                for (_, s) in &body.stmts {
                    if let Statement::Contract(spec) = s {
                        assert!(
                            spec.epilogue.is_none(),
                            "project_rows with weight_scale must NOT absorb non-trivial multiply"
                        );
                    }
                }
            }
        }

        // 3. attention_project (MODE=Full, scales=None) -> all Q/K/V contracts absorb epilogue!
        let attn_src = include_str!("../../../../../engine/kernels/computations/attention.seismic");
        let parsed_a = parse_module(attn_src).expect("parse attention.seismic");
        let checked_a = check_module(attn_src, &parsed_a).expect("check attention.seismic");
        let mut ap_bindings = StagedBindings::default();
        ap_bindings.consts.insert(
            "MODE".to_owned(),
            ConstValue::EnumVariant {
                enum_name: "ProjectMode".to_owned(),
                ordinal: 0,
            },
        );
        for r in ["A", "NW", "Y", "IY", "QW", "GW", "KW", "VW", "IQW", "IKW"] {
            ap_bindings
                .reprs
                .insert(r.to_owned(), registry::representation("bf16").unwrap());
        }
        for p in [
            "input_norm",
            "query_weight",
            "key_weight",
            "value_weight",
            "query_out",
            "key_out",
            "value_out",
        ] {
            ap_bindings.optional_ports.insert(p.to_owned(), true);
        }
        for p in [
            "gate_weight",
            "gate_out",
            "indexer_query_weight",
            "indexer_query_out",
            "indexer_key_weight",
            "indexer_key_out",
            "query_scale",
            "gate_scale",
            "key_scale",
            "value_scale",
            "query_bound",
            "gate_bound",
            "key_bound",
            "value_bound",
        ] {
            ap_bindings.optional_ports.insert(p.to_owned(), false);
        }
        let mono_a = monomorphize_entry(
            &checked_a,
            "attention_project",
            ap_bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("mono attn");
        let lifted_a = lift_monomorphized_entry(&mono_a).expect("lift attention_project");
        let mut absorbed_count = 0usize;
        for (_, stmt) in &lifted_a.program.body.stmts {
            if let Statement::ParFor { body, .. } = stmt {
                for (_, s) in &body.stmts {
                    if let Statement::Contract(spec) = s {
                        assert!(
                            spec.epilogue.is_some(),
                            "attention_project Q/K/V Contract must have absorbed epilogue, body: {:#?}",
                            body.stmts
                        );
                        assert_eq!(body.stmts.len(), 1);
                        absorbed_count += 1;
                    }
                }
            }
        }
        assert_eq!(
            absorbed_count, 3,
            "attention_project (Q, K, V) must absorb all 3 projection epilogues"
        );
    }

    #[test]
    fn direct_contract_epilogue_preserves_exact_aliases_and_casts() {
        use crate::compute::interp::eval_computation;
        use crate::interp::{InterpArg, InterpTensor};
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{StagedBindings, check_module, monomorphize_entry, parse_module};

        let source = r#"
            exact fn keep(value: f32) -> f32 { value }
            fn projections<Y: Float>(
                x: &[1, 128] f32, w: &[1, 128] f32,
                y: &mut [1, 1] f32, rounded: &mut [1, 1] Y,
                nested: &mut [1, 1] f32, free: &mut [1, 1] f32,
            ) {
                par for (m, n) in (0..1, 0..1) {
                    let sum: f32 = contract for k in 0..128 { (x[m,k], w[n,k]) };
                    exact let held = sum;
                    y[m,n] = held;
                }
                par for (m, n) in (0..1, 0..1) {
                    let sum: f32 = contract for k in 0..128 { (x[m,k], w[n,k]) };
                    let copy = sum;
                    exact let held = Y(copy);
                    let published = held;
                    rounded[m,n] = published;
                }
                par for (m, n) in (0..1, 0..1) {
                    let sum: f32 = contract for k in 0..128 { (x[m,k], w[n,k]) };
                    nested[m,n] = keep(sum);
                }
                par for (m, n) in (0..1, 0..1) {
                    let sum: f32 = contract for k in 0..128 { (x[m,k], w[n,k]) };
                    let held = sum;
                    free[m,n] = held;
                }
            }
        "#;
        let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("Y".into(), registry::dense(DType::BF16));
        let mono = monomorphize_entry(
            &checked, "projections", bindings, PrecisionContract::default_fidelity_margin(),
        ).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let program = &lifted.program;
        let mut exact = Vec::new();
        for (_, stmt) in &program.body.stmts {
            let Statement::ParFor { body, .. } = stmt else { continue };
            let [(id, Statement::Contract(spec))] = body.stmts.as_slice() else {
                panic!("expected an absorbed contraction, got {:?}", body.stmts);
            };
            assert!(spec.epilogue.as_ref().unwrap().is_direct_terminal_store());
            assert_eq!(spec.exact_floor, program.requires_exact_arithmetic(*id));
            exact.push(spec.exact_floor);
        }
        assert_eq!(exact, [true, true, true, false]);

        // In source order the two large terms cancel before adding 1.
        // A two-way split instead loses the 1 in its second partial.
        let mut x = [0.0_f32; 128];
        x[0] = 2.0_f32.powi(27);
        x[64] = -x[0];
        x[65] = 1.0;
        let output = |dt| InterpArg::Tensor(InterpTensor::zeros(registry::dense(dt), vec![1, 1]));
        let result = eval_computation(program, &[
            InterpArg::Tensor(InterpTensor::from_f32(vec![1, 128], &x)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![1, 128], &[1.0; 128])),
            output(DType::F32), output(DType::BF16), output(DType::F32), output(DType::F32),
        ]);
        let y = lifted.param_tensors[&mono.entry.schema.parameters[2].id];
        assert_eq!(result.tensors[&y].data, [ReferenceScalar::F32(1.0_f32.to_bits())]);
    }

    #[test]
    fn selected_contraction_rejects_checked_output_suffix() {
        let mut builder = ComputationBuilder::new();
        let domain = builder.add_work_domain(WorkDomainKind::StraightLine, true);
        let mut block = builder.new_block(domain);
        let acc = builder.fresh_val();
        let tensor = builder.add_physical_param(
            registry::dense(DType::F32), vec![SymExpr::Const(1); 2],
            StorageAccess::DeviceReadWrite, TensorRole::Output,
        );
        builder.push_stmt(&mut block, Statement::Check {
            cond: PureExpr::Const(ReferenceScalar::Bool(false)),
            code: crate::CheckReason::MissingValue,
        });
        let axes = [builder.fresh_axis(), builder.fresh_axis()];
        builder.push_scoped(&mut block, |scope| Statement::Store {
            scope, tensor,
            indices: axes.map(PureExpr::Axis).to_vec(),
            value: PureExpr::Val(acc),
        });
        let inputs = BTreeSet::from([acc]);
        assert!(ordered_contract_destination(&block.stmts[1..], &inputs).is_some());
        assert!(ordered_contract_destination(&block.stmts, &inputs).is_none());
    }

    #[test]
    fn direct_contract_epilogue_rejects_shared_storage_id_alias() {
        let f32_repr = registry::representation("f32").unwrap();
        let extents = vec![SymExpr::Const(16), SymExpr::Const(16)];

        let run_case = |share_storage_with_lhs: bool| -> (usize, bool) {
            let mut builder = ComputationBuilder::new();
            let lhs_tid = builder.add_physical_param(
                f32_repr,
                extents.clone(),
                StorageAccess::DeviceRead,
                TensorRole::Input,
            );
            let rhs_tid = builder.add_physical_param(
                f32_repr,
                extents.clone(),
                StorageAccess::DeviceRead,
                TensorRole::Input,
            );
            let lhs_storage = builder.physical_view(lhs_tid).unwrap().storage;
            let out_tid = if share_storage_with_lhs {
                // Distinct TensorId backed by the SAME StorageId as `lhs_tid`!
                builder.add_physical_view_with_storage(
                    lhs_storage,
                    f32_repr,
                    extents.clone(),
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Output,
                )
            } else {
                builder.add_physical_param(
                    f32_repr,
                    extents.clone(),
                    StorageAccess::DeviceReadWrite,
                    TensorRole::Output,
                )
            };
            assert_ne!(lhs_tid, out_tid);

            let root_dom = builder.add_work_domain(WorkDomainKind::StraightLine, true);
            let mut root = builder.new_block(root_dom);
            let par_dom = builder.add_work_domain(WorkDomainKind::Parallel, true);
            let mut par_body = builder.new_block(par_dom);
            let m_ax = builder.fresh_axis();
            let n_ax = builder.fresh_axis();
            let k_ax = builder.fresh_axis();
            let acc_val = builder.fresh_val();
            let c_dom = builder.add_work_domain(WorkDomainKind::Contraction, false);

            let spec = ContractSpec {
                domain: c_dom,
                batch_axes: vec![],
                m_axes: vec![ContractAxis {
                    axis: m_ax,
                    extent: SymExpr::Const(16),
                }],
                n_axes: vec![ContractAxis {
                    axis: n_ax,
                    extent: SymExpr::Const(16),
                }],
                k_axes: vec![ContractAxis {
                    axis: k_ax,
                    extent: SymExpr::Const(16),
                }],
                lhs: ContractOperand {
                    tensor: lhs_tid,
                    access_map: vec![PureExpr::Axis(m_ax), PureExpr::Axis(k_ax)],
                    use_repr: f32_repr,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                rhs: ContractOperand {
                    tensor: rhs_tid,
                    access_map: vec![PureExpr::Axis(n_ax), PureExpr::Axis(k_ax)],
                    use_repr: f32_repr,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                accum_dtype: DType::F32,
                outputs: vec![(acc_val, DType::F32)],
                epilogue: None,
                exact_floor: false,
                precision_target: None,
            };
            builder.push_stmt(&mut par_body, Statement::Contract(spec));
            builder.push_scoped(&mut par_body, |scope| Statement::Store {
                scope,
                tensor: out_tid,
                indices: vec![PureExpr::Axis(m_ax), PureExpr::Axis(n_ax)],
                value: PureExpr::Val(acc_val),
            });
            builder.push_stmt(
                &mut root,
                Statement::ParFor {
                    domain: par_dom,
                    axes: vec![
                        IterationDomain::Range {
                            axis: m_ax,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(16),
                            step: SymExpr::Const(1),
                        },
                        IterationDomain::Range {
                            axis: n_ax,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(16),
                            step: SymExpr::Const(1),
                        },
                    ],
                    body: par_body,
                },
            );

            absorb_direct_contract_epilogues(&mut root, &mut builder);
            let Statement::ParFor { body, .. } = &root.stmts[0].1 else {
                panic!("expected ParFor");
            };
            let Statement::Contract(spec) = &body.stmts[0].1 else {
                panic!("expected Contract");
            };
            (body.stmts.len(), spec.epilogue.is_some())
        };

        assert_eq!(
            run_case(true),
            (2, false),
            "distinct TensorIds sharing a StorageId MUST NOT be absorbed"
        );
        assert_eq!(
            run_case(false),
            (1, true),
            "disjoint StorageIds MUST be absorbed"
        );
    }

    #[test]
    fn code_bounds_for_repr_derives_from_typed_representation_metadata() {
        let bounds = |name: &str| {
            let repr = registry::representation(name)
                .unwrap_or_else(|| panic!("expected registered repr `{name}`"));
            code_bounds_for_repr(repr)
        };

        assert_eq!(bounds("q4k"), (0, 15));
        assert_eq!(bounds("gguf_q4_k"), (0, 15));
        assert_eq!(bounds("q4g32s"), (-8, 7));
        assert_eq!(bounds("q8g32s"), (-128, 127));
        assert_eq!(bounds("gguf_q8_0"), (-128, 127));
        assert_eq!(bounds("AffineK8"), (0, 255));
        assert_eq!(bounds("AffineV4"), (0, 15));
        assert_eq!(bounds("q2k"), (0, 3));
        assert_eq!(bounds("q3k"), (-4, 3));
        assert_eq!(bounds("q5k"), (0, 31));
        assert_eq!(bounds("q6k"), (-32, 31));
        assert_eq!(code_bounds_for_repr(registry::dense(DType::U32)), (0, 255));
        assert_eq!(code_bounds_for_repr(registry::dense(DType::I32)), (-128, 127));
    }

    #[test]
    fn diagonal_ssm_preserves_authored_expressions_against_mutations() {
        use crate::compute::to_loop_ir::lower_computation_to_loop_ir;
        use crate::compute::verify::verify_computation;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

        let base_src = include_str!("../../../../../engine/kernels/computations/state_space.seismic");

        let compile_debug = |src: &str, label: &str| -> (String, String) {
            let ast = parse_module(src).unwrap_or_else(|e| panic!("{label}: parse failed: {e:?}"));
            let checked =
                check_module(src, &ast).unwrap_or_else(|e| panic!("{label}: check failed: {e:?}"));
            let mut bindings = StagedBindings::default();
            bindings
                .reprs
                .insert("A".to_string(), registry::dense(DType::F16));
            let mono = monomorphize_entry(
                &checked,
                "state_space",
                bindings,
                PrecisionContract::default(),
            )
            .unwrap_or_else(|e| panic!("{label}: monomorphize failed: {e:?}"));
            let lifted = lift_monomorphized_entry(&mono)
                .unwrap_or_else(|e| panic!("{label}: lift failed: {e:?}"));
            verify_computation(&lifted.program)
                .unwrap_or_else(|e| panic!("{label}: verify failed: {e:?}"));
            let lowered = lower_computation_to_loop_ir(&lifted.program)
                .unwrap_or_else(|e| panic!("{label}: lower_computation_to_loop_ir failed: {e:?}"));
            (format!("{:?}", lifted.program), format!("{lowered:?}"))
        };

        let (base, base_ir) = compile_debug(base_src, "baseline");

        let mut_rate_src = base_src.replace("rate[head] * dt", "rate[head] + dt");
        assert_ne!(mut_rate_src, base_src, "rate mutation must match source");
        let (mut_rate, mut_rate_ir) = compile_debug(&mut_rate_src, "rate_mul_to_add");
        assert_ne!(
            mut_rate, base,
            "mutating `rate[head] * dt` -> `rate[head] + dt` must change lifted Program"
        );
        assert_ne!(
            mut_rate_ir, base_ir,
            "mutating `rate[head] * dt` -> `rate[head] + dt` must change lowered LoopIR"
        );

        let mut_bias_src = base_src.replace("+ time_bias[head]", "- time_bias[head]");
        assert_ne!(mut_bias_src, base_src, "time_bias mutation must match source");
        let (mut_bias, mut_bias_ir) = compile_debug(&mut_bias_src, "time_bias_add_to_sub");
        assert_ne!(
            mut_bias, base,
            "mutating `+ time_bias[head]` -> `- time_bias[head]` must change lifted Program"
        );
        assert_ne!(
            mut_bias_ir, base_ir,
            "mutating `+ time_bias[head]` -> `- time_bias[head]` must change lowered LoopIR"
        );

        let mut_skip_src = base_src.replace("skip[head]", "-skip[head]");
        assert_ne!(mut_skip_src, base_src, "skip mutation must match source");
        let (mut_skip, mut_skip_ir) = compile_debug(&mut_skip_src, "skip_negate");
        assert_ne!(
            mut_skip, base,
            "mutating `skip[head]` -> `-skip[head]` must change lifted Program"
        );
        assert_ne!(
            mut_skip_ir, base_ir,
            "mutating `skip[head]` -> `-skip[head]` must change lowered LoopIR"
        );
    }
}
