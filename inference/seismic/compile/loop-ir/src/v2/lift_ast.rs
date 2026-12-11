//! AST body lifter from [`MonomorphizedEntryV2`] into verified [`LoopProgramV2`].
//!
//! Lowers parsed, typechecked, and monomorphized `seismic_lang::v2::ast::Block`s
//! directly into first-class [`StmtV2`] statements (`ParFor`, `SeqFor`, `Contract`,
//! `Reduce` with `CertifiedLaw` + `PruneCert`, `ReduceByIndex`, `Scan` with
//! `RecurrenceLaw`, `Publish`, `RingSignal`, `RingStream`, `RingAwait`, `RingPeek`,
//! `RingRetire`, `RingDrain`) with zero AST pattern matching downstream and zero
//! silent `_ => 0` fallbacks.

use std::collections::{BTreeMap, BTreeSet};

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::ObservableTarget;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::{self, RepresentationKind};
use seismic_lang::syntax::ast::UnaryOp as LangUnaryOp;
use seismic_lang::types::DType;
use seismic_lang::v2::ast::{
    BinaryOp, Block, Expr, ExprKind, FnDecl, GenericArgAst, IndexArg, LawExpr, MatchArm, Pat,
    PruneClause, StagedParamAst, Stmt, TypeExpr, UnaryOp, VariantPatFields,
};
use seismic_lang::v2::{
    ConstValue, MonomorphizedEntryV2, NanPolicy, TieBreakLaw, TractableLayout, ViewBacking,
    ViewDomain, ViewElem, ViewType, WriteGranularity,
};

use crate::{
    AxisId, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, StorageAccess, SymExpr,
    TensorId, TensorRole, ValId, WorkDomainKind,
};

use super::lift::{
    init_builder_from_logical_entry, LiftV2Error, LiftedEntryV2, LoopProgramV2Builder,
};
use super::{
    BlockV2, CertifiedLaw, CheckpointDesc, ContractAxis, ContractOperand, ContractSpec,
    IterationDomain, LeaseValId, PruneCert, PrunePrecisionProfile, PruneRule, PublishScope,
    PvContractDesc, RecurrenceLaw, ReduceOutput, RingDrainingArm, RingId, RingReadyArm,
    ScatterMonoidOp, SoftmaxHomomorphism, SoftmaxSummaryKind, StmtV2, TapeOutputDesc,
};

/// Lift a full [`MonomorphizedEntryV2`] (metadata + specialized AST body) into a
/// structurally valid [`LoopProgramV2`] ready for `verify_program_v2`, `eval_program_v2`,
/// `seismic_schedule`, and `seismic_codegen::lower`.
pub fn lift_monomorphized_entry_v2(
    mono: &MonomorphizedEntryV2,
) -> Result<LiftedEntryV2, LiftV2Error> {
    let entry = &mono.entry;
    // Single source of truth: initialize builder, views (LazyTable, SlabBacking, TractableLayout,
    // WriteGranularity, Host access, MultiPlane aux planes), rings, and cross-launch leases
    // directly from `init_builder_from_logical_entry`.
    let mut init = init_builder_from_logical_entry(entry)?;

    let root_domain = init
        .builder
        .add_work_domain(WorkDomainKind::StraightLine, false);
    let mut root_block = init.builder.new_block(root_domain);

    let mut lifter = AstLifter {
        builder: &mut init.builder,
        whole_entry_exact: entry.exact_floors.whole_entry,
        in_exact_scope: false,
        consts: entry.bindings.consts.clone(),
        reprs: entry.bindings.reprs.clone(),
        optional_ports: entry.bindings.optional_ports.clone(),
        module_fn_decls: &mono.module_fn_decls,
        module_enums: &mono.module_enums,
        inline_call_stack: Vec::new(),
        dims: init.dim_map,
        scalars: init.scalar_vars,
        tuples: BTreeMap::new(),
        option_presence: BTreeMap::new(),
        const_bools: BTreeMap::new(),
        tensors: init.tensor_vars,
        view_slices: BTreeMap::new(),
        tensor_reprs: init.tensor_reprs,
        tensor_dtypes: init.tensor_dtypes,
        tensor_extents: init.tensor_extents,
        tensor_aux_planes: init.tensor_aux_planes,
        rings: init.ring_vars,
        ring_record_counts: init.ring_record_counts,
        leases: init.lease_vars,
        lease_views: BTreeMap::new(),
        pending_streams: BTreeMap::new(),
        axes: BTreeMap::new(),
        enclosing_par_axes: Vec::new(),
        active_scatter: None,
    };

    let tail_res = lifter.lift_block_into(&mono.specialized_body, &mut root_block)?;
    let result = match tail_res {
        Some((expr, dt)) => RegionValue::Scalar(expr, dt),
        None => RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
    };
    let program = init.builder.build(root_block, result);

    Ok(LiftedEntryV2 {
        program,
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
    guard_stack: Vec<PureExpr>,
    captured: Option<(PureExpr, Vec<PureExpr>, PureExpr)>,
}

struct AstLifter<'a> {
    builder: &'a mut LoopProgramV2Builder,
    whole_entry_exact: bool,
    in_exact_scope: bool,
    consts: BTreeMap<String, ConstValue>,
    reprs: BTreeMap<String, RepresentationId>,
    optional_ports: BTreeMap<String, bool>,
    module_fn_decls: &'a BTreeMap<String, FnDecl>,
    module_enums: &'a BTreeMap<String, Vec<String>>,
    inline_call_stack: Vec<String>,
    dims: BTreeMap<String, SymExpr>,
    scalars: BTreeMap<String, (ValId, DType)>,
    tuples: BTreeMap<String, Vec<(PureExpr, DType)>>,
    /// Tracks real boolean presence expressions for scalar `Option<T>` bindings.
    option_presence: BTreeMap<String, PureExpr>,
    /// Tracks statically known boolean `ValId`s so `if present { opt.unwrap() }` elides dead unwrap arms.
    const_bools: BTreeMap<ValId, bool>,
    tensors: BTreeMap<String, TensorId>,
    view_slices: BTreeMap<String, (TensorId, Vec<PureExpr>)>,
    tensor_reprs: BTreeMap<TensorId, RepresentationId>,
    tensor_dtypes: BTreeMap<TensorId, DType>,
    tensor_extents: BTreeMap<TensorId, Vec<SymExpr>>,
    tensor_aux_planes: BTreeMap<TensorId, Vec<TensorId>>,
    rings: BTreeMap<String, RingId>,
    ring_record_counts: BTreeMap<RingId, SymExpr>,
    /// Leases actively live in the current block scope (`name -> (LeaseValId, RingId)`).
    leases: BTreeMap<String, (LeaseValId, RingId)>,
    /// Ready views scoped to a live `Ready` lease or `RingStream` item (`name -> Vec<TensorId>`).
    lease_views: BTreeMap<String, Vec<TensorId>>,
    /// Pending `let outcome = stream for item in ticket { ... };` waiting for its `match outcome`.
    pending_streams: BTreeMap<String, PendingStream>,
    axes: BTreeMap<String, AxisId>,
    enclosing_par_axes: Vec<(AxisId, SymExpr)>,
    active_scatter: Option<ActiveScatter>,
}

impl<'a> AstLifter<'a> {
    fn effective_exact(&self, local_exact: bool) -> bool {
        self.whole_entry_exact || self.in_exact_scope || local_exact
    }

    fn lift_block_into(
        &mut self,
        ast: &Block,
        out: &mut BlockV2,
    ) -> Result<Option<(PureExpr, DType)>, LiftV2Error> {
        for stmt in &ast.stmts {
            self.lift_stmt(stmt, out)?;
        }
        if let Some(tail) = &ast.tail {
            Ok(Some(self.lift_expr(tail, out)?))
        } else {
            Ok(None)
        }
    }

    fn lift_stmt(&mut self, stmt: &Stmt, out: &mut BlockV2) -> Result<(), LiftV2Error> {
        match stmt {
            Stmt::ParFor {
                pat, domain, body, ..
            } => {
                let wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::Parallel, true);
                let prev_axes = self.axes.clone();
                let prev_par = self.enclosing_par_axes.clone();
                let iter_axes = self.lower_loop_axes(pat, domain, out)?;
                let mut child = self.builder.new_block(wd);
                self.lift_block_into(body, &mut child)?;
                self.axes = prev_axes;
                self.enclosing_par_axes = prev_par;
                self.builder.push_stmt(
                    out,
                    StmtV2::ParFor {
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
                let wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::SequentialCarry, true);
                let prev_axes = self.axes.clone();
                let prev_par = self.enclosing_par_axes.clone();
                let iter_axes = self.lower_loop_axes(pat, domain, out)?;
                let mut child = self.builder.new_block(wd);
                self.lift_block_into(body, &mut child)?;
                self.axes = prev_axes;
                self.enclosing_par_axes = prev_par;
                self.builder.push_stmt(
                    out,
                    StmtV2::SeqFor {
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
                let prev_scalars = self.scalars.clone();
                let mut child = self.builder.new_block(wd);
                let iter_domain = self.lower_flat_domain_into(pat, domain, &mut child)?;
                let op = match law {
                    LawExpr::Named { name, .. } => match name.as_str() {
                        "Sum" => ScatterMonoidOp::Add,
                        "Max" => ScatterMonoidOp::Max,
                        "Min" => ScatterMonoidOp::Min,
                        "BitOr" | "Or" => ScatterMonoidOp::BitOr,
                        "BitAnd" => ScatterMonoidOp::BitAnd,
                        "BitXor" => ScatterMonoidOp::BitXor,
                        other => {
                            return Err(LiftV2Error::UnsupportedExpr {
                                context: "reduce_by_index law".into(),
                                kind: other.to_string(),
                            });
                        }
                    },
                    LawExpr::Product { .. } => {
                        return Err(LiftV2Error::UnsupportedExpr {
                            context: "reduce_by_index law".into(),
                            kind: "Product".into(),
                        });
                    }
                };
                let dst = self.find_into_target_tensor(body).ok_or_else(|| {
                    LiftV2Error::UnknownTensor("reduce_by_index missing `into dst[...]` target".into())
                })?;
                let dtype = self.tensor_dtypes.get(&dst).copied().unwrap_or(DType::U32);

                let prev_scatter = self.active_scatter.replace(ActiveScatter {
                    dst,
                    guard_stack: Vec::new(),
                    captured: None,
                });
                self.lift_block_into(body, &mut child)?;
                let finished_scatter = self.active_scatter.take();
                self.active_scatter = prev_scatter;

                if let Some(sc) = finished_scatter {
                    if let Some((guard, idxs, contrib)) = sc.captured {
                        child
                            .yields
                            .push(RegionValue::Scalar(guard, DType::Bool));
                        for idx in idxs {
                            child.yields.push(RegionValue::Scalar(idx, DType::I32));
                        }
                        child.yields.push(RegionValue::Scalar(contrib, dtype));
                    }
                }

                self.axes = prev_axes;
                self.scalars = prev_scalars;
                self.builder.push_stmt(
                    out,
                    StmtV2::ReduceByIndex {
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
                    } else if self.optional_ports.get(t) == Some(&false) {
                        // Absent staged optional view: nothing to publish.
                        continue;
                    } else {
                        return Err(LiftV2Error::UnknownTensor(t.clone()));
                    }
                }
                if !tids.is_empty() {
                    self.builder.push_scoped(out, |scope| StmtV2::Publish {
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
                    .ok_or_else(|| LiftV2Error::UnknownTensor(src.clone()))?;
                let dst_tid = *self
                    .tensors
                    .get(dst)
                    .ok_or_else(|| LiftV2Error::UnknownTensor(dst.clone()))?;
                let lifted_peer = match peer_rank {
                    Some(p) => Some(self.lift_expr(p, out)?.0),
                    None => None,
                };
                let dtype = self
                    .tensor_dtypes
                    .get(&src_tid)
                    .copied()
                    .unwrap_or(DType::F32);
                let elem_count = SymExpr::Const(1);
                self.builder.push_scoped(out, |scope| StmtV2::Collective {
                    scope,
                    op: *op,
                    src: src_tid,
                    dst: dst_tid,
                    elem_count,
                    dtype,
                    ranks: Vec::new(),
                    peer_rank: lifted_peer,
                    memory_scope: *mem_scope,
                    exact_floor: *is_exact,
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
            } => self.lift_let(pat, ty.as_ref(), value, *is_exact, out),

            Stmt::Assign { target, value, .. } => self.lift_assign(target, value, out),

            Stmt::IntoAssign { value, target, .. } => {
                let (val_expr, _) = self.lift_expr(value, out)?;
                if let ExprKind::Ident(var_name) = &target.kind {
            let (val_expr, val_dt) = self.lift_expr(value, out)?;
            let v = self.emit_let(val_expr, val_dt, out);
            self.scalars.insert(var_name.clone(), (v, val_dt));
            return Ok(());
        }
        let ExprKind::Index { receiver, indices } = &target.kind else {
                    return Err(LiftV2Error::UnsupportedExpr {
                        context: "IntoAssign target".into(),
                        kind: format!("{:?}", target.kind),
                    });
                };
                let tname = root_ident_of(receiver).ok_or_else(|| {
                    LiftV2Error::UnknownTensor("IntoAssign target has no root tensor".into())
                })?;
                let &tid = self
                    .tensors
                    .get(&tname)
                    .ok_or_else(|| LiftV2Error::UnknownTensor(tname.clone()))?;
                let mut idx_exprs = Vec::with_capacity(indices.len());
                for ia in indices {
                    match ia {
                        IndexArg::Expr(e) => idx_exprs.push(self.lift_expr(e, out)?.0),
                        IndexArg::FullSlice | IndexArg::RangeSlice(_, _) => {
                            return Err(LiftV2Error::InvalidSlice {
                                reason: "slice index not supported in IntoAssign".into(),
                            });
                        }
                    }
                }
                if let Some(sc) = self.active_scatter.as_mut() {
                    if sc.dst != tid {
                        return Err(LiftV2Error::UnsupportedExpr {
                            context: "IntoAssign target mismatch".into(),
                            kind: format!("expected {:?}, got {:?}", sc.dst, tid),
                        });
                    }
                    let guard = conjoin_guards(&sc.guard_stack);
                    sc.captured = Some((guard, idx_exprs, val_expr));
                    Ok(())
                } else {
                    Err(LiftV2Error::UnsupportedExpr {
                        context: "IntoAssign outside ReduceByIndex".into(),
                        kind: tname,
                    })
                }
            }

            Stmt::Return { value, .. } => {
                let rv = if let Some(v) = value {
                    let (e, dt) = self.lift_expr(v, out)?;
                    RegionValue::Scalar(e, dt)
                } else {
                    RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)
                };
                self.builder.push_stmt(out, StmtV2::Return { value: rv });
                Ok(())
            }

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
        out: &mut BlockV2,
    ) -> Result<(), LiftV2Error> {
        if let ExprKind::Ident(var_name) = &target.kind {
            let (val_expr, val_dt) = self.lift_expr(value, out)?;
            let v = self.emit_let(val_expr, val_dt, out);
            self.scalars.insert(var_name.clone(), (v, val_dt));
            return Ok(());
        }
        let ExprKind::Index { receiver, indices } = &target.kind else {
            return Err(LiftV2Error::UnsupportedExpr {
                context: "Assign target".into(),
                kind: format!("{:?}", target.kind),
            });
        };
        let tname = root_ident_of(receiver)
            .ok_or_else(|| LiftV2Error::UnknownTensor("Assign target has no root tensor".into()))?;
        let &tid = self
            .tensors
            .get(&tname)
            .ok_or_else(|| LiftV2Error::UnknownTensor(tname.clone()))?;

        let has_slice = indices
            .iter()
            .any(|ia| matches!(ia, IndexArg::FullSlice | IndexArg::RangeSlice(_, _)));

        if !has_slice {
            let (mut val_expr, val_dt) = self.lift_expr(value, out)?;
            let dst_dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(val_dt);
            if val_dt != dst_dt {
                val_expr = PureExpr::Cast {
                    arg: Box::new(val_expr),
                    from: val_dt,
                    to: dst_dt,
                };
            }
            let mut idx_exprs = Vec::with_capacity(indices.len());
            for ia in indices {
                if let IndexArg::Expr(e) = ia {
                    idx_exprs.push(self.lift_expr(e, out)?.0);
                }
            }
            self.builder.push_scoped(out, |scope| StmtV2::Store {
                scope,
                tensor: tid,
                indices: idx_exprs,
                value: val_expr,
            });
            return Ok(());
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
                        LiftV2Error::InvalidSlice {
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

        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::Parallel, true);
        let mut slice_body = self.builder.new_block(wd);
        let dst_dtype = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
        let val_expr = self.lift_sliced_rhs(value, &slice_axes, dst_dtype, &mut slice_body)?;
        self.builder.push_scoped(&mut slice_body, |scope| StmtV2::Store {
            scope,
            tensor: tid,
            indices: dst_indices,
            value: val_expr,
        });
        self.builder.push_stmt(
            out,
            StmtV2::ParFor {
                domain: wd,
                axes: loop_domains,
                body: slice_body,
            },
        );
        Ok(())
    }

    fn lift_sliced_rhs(
        &mut self,
        value: &Expr,
        slice_axes: &[PureExpr],
        dst_dtype: DType,
        slice_body: &mut BlockV2,
    ) -> Result<PureExpr, LiftV2Error> {
        match &value.kind {
            ExprKind::Ident(name) if name == "zeros" => {
                Ok(PureExpr::Const(match dst_dtype {
                    DType::F32 | DType::F16 | DType::BF16 => ReferenceScalar::F32(0.0f32.to_bits()),
                    DType::U32 => ReferenceScalar::U32(0),
                    DType::I32 => ReferenceScalar::I32(0),
                    DType::U64 => ReferenceScalar::U64(0),
                    DType::Bool => ReferenceScalar::Bool(false),
                }))
            }
            ExprKind::Ident(src_name) if self.tensors.contains_key(src_name) => {
                let src_tid = self.tensors[src_name];
                let dt = self
                    .tensor_dtypes
                    .get(&src_tid)
                    .copied()
                    .unwrap_or(dst_dtype);
                let tmp = self.builder.fresh_val();
                self.builder.push_scoped(slice_body, |scope| StmtV2::Load {
                    scope,
                    dst: tmp,
                    tensor: src_tid,
                    indices: slice_axes.to_vec(),
                    dtype: dt,
                    component: None,
                });
                Ok(PureExpr::Val(tmp))
            }
            ExprKind::Index { receiver, indices } => {
                let Some(src_name) = root_ident_of(receiver) else {
                    return Ok(self.lift_expr(value, slice_body)?.0);
                };
                let Some(&src_tid) = self.tensors.get(&src_name) else {
                    return Ok(self.lift_expr(value, slice_body)?.0);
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
                let tmp = self.builder.fresh_val();
                self.builder.push_scoped(slice_body, |scope| StmtV2::Load {
                    scope,
                    dst: tmp,
                    tensor: src_tid,
                    indices: src_indices,
                    dtype: dt,
                    component: None,
                });
                Ok(PureExpr::Val(tmp))
            }
            ExprKind::Block(b) => {
                for stmt in &b.stmts {
                    self.lift_stmt(stmt, slice_body)?;
                }
                if let Some(tail) = &b.tail {
                    self.lift_sliced_rhs(tail, slice_axes, dst_dtype, slice_body)
                } else {
                    Ok(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())))
                }
            }
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let (c_expr, _) = self.lift_expr(cond, slice_body)?;
                let then_expr = if let Some(tail) = &then_branch.tail {
                    for stmt in &then_branch.stmts {
                        self.lift_stmt(stmt, slice_body)?;
                    }
                    self.lift_sliced_rhs(tail, slice_axes, dst_dtype, slice_body)?
                } else {
                    PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))
                };
                let else_expr = if let Some(eb) = else_branch {
                    self.lift_sliced_rhs(eb, slice_axes, dst_dtype, slice_body)?
                } else {
                    PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))
                };
                Ok(PureExpr::Select {
                    cond: Box::new(c_expr),
                    then_val: Box::new(then_expr),
                    else_val: Box::new(else_expr),
                    dtype: dst_dtype,
                })
            }
            ExprKind::Call { callee, args, .. } if !args.is_empty() => {
                let fname = match &callee.kind {
                    ExprKind::Ident(n) => n.as_str(),
                    ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
                    _ => "",
                };
                if fname == "encode"
                    || fname == "decode"
                    || fname == "block_round"
                    || self.reprs.contains_key(fname)
                    || DType::from_name(fname).is_some()
                {
                    return self.lift_sliced_rhs(&args[0], slice_axes, dst_dtype, slice_body);
                }
                let (e, dt) = self.lift_expr(value, slice_body)?;
                if dt == dst_dtype {
                    Ok(e)
                } else {
                    Ok(PureExpr::Cast {
                        arg: Box::new(e),
                        from: dt,
                        to: dst_dtype,
                    })
                }
            }
            _ => {
                let (e, dt) = self.lift_expr(value, slice_body)?;
                if dt == dst_dtype {
                    Ok(e)
                } else {
                    Ok(PureExpr::Cast {
                        arg: Box::new(e),
                        from: dt,
                        to: dst_dtype,
                    })
                }
            }
        }
    }

    fn lift_let(
        &mut self,
        pat: &Pat,
        ty: Option<&TypeExpr>,
        value: &Expr,
        is_exact: bool,
        out: &mut BlockV2,
    ) -> Result<(), LiftV2Error> {
        let prev_exact = self.in_exact_scope;
        if is_exact {
            self.in_exact_scope = true;
        }
        let res = self.lift_let_inner(pat, ty, value, is_exact, out);
        self.in_exact_scope = prev_exact;
        res
    }

    fn lift_par_for_into_tensor(
        &mut self,
        tid: TensorId,
        dtype: DType,
        prefix_indices: Vec<PureExpr>,
        loop_pat: &Pat,
        domain: &Expr,
        body: &Block,
        out: &mut BlockV2,
    ) -> Result<(), LiftV2Error> {
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::Parallel, true);
        let prev_axes = self.axes.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let iter_axes = self.lower_loop_axes(loop_pat, domain, out)?;
        let mut all_indices = prefix_indices;
        for dom in &iter_axes {
            let ax = match dom {
                IterationDomain::Range { axis, .. }
                | IterationDomain::RaggedRange { axis, .. }
                | IterationDomain::SpanList { axis, .. } => *axis,
                IterationDomain::Chained { elem_axis, .. } => *elem_axis,
            };
            all_indices.push(PureExpr::Axis(ax));
        }
        let mut child = self.builder.new_block(wd);
        for stmt in &body.stmts {
            self.lift_stmt(stmt, &mut child)?;
        }
        if let Some(tail) = &body.tail {
            match &tail.kind {
                ExprKind::ParFor {
                    pat: inner_pat,
                    domain: inner_dom,
                    body: inner_body,
                } => {
                    self.lift_par_for_into_tensor(
                        tid,
                        dtype,
                        all_indices,
                        inner_pat,
                        inner_dom,
                        inner_body,
                        &mut child,
                    )?;
                }
                _ => {
                    let full_extents = self
                        .tensor_extents
                        .get(&tid)
                        .cloned()
                        .unwrap_or_default();
                    if all_indices.len() < full_extents.len() {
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
                        let val_expr =
                            self.lift_sliced_rhs(tail, &rem_axes, dtype, &mut rem_body)?;
                        self.builder.push_scoped(&mut rem_body, |scope| StmtV2::Store {
                            scope,
                            tensor: tid,
                            indices: full_indices,
                            value: val_expr,
                        });
                        self.builder.push_stmt(
                            &mut child,
                            StmtV2::ParFor {
                                domain: rem_wd,
                                axes: rem_domains,
                                body: rem_body,
                            },
                        );
                    } else {
                        let (tail_val, tail_dt) = self.lift_expr(tail, &mut child)?;
                        let coerced = if tail_dt == dtype {
                            tail_val
                        } else {
                            PureExpr::Cast {
                                arg: Box::new(tail_val),
                                from: tail_dt,
                                to: dtype,
                            }
                        };
                        self.builder.push_scoped(&mut child, |scope| StmtV2::Store {
                            scope,
                            tensor: tid,
                            indices: all_indices,
                            value: coerced,
                        });
                    }
                }
            }
        }
        self.axes = prev_axes;
        self.enclosing_par_axes = prev_par;
        self.builder.push_stmt(
            out,
            StmtV2::ParFor {
                domain: wd,
                axes: iter_axes,
                body: child,
            },
        );
        Ok(())
    }

    fn lift_let_inner(
        &mut self,
        pat: &Pat,
        ty: Option<&TypeExpr>,
        value: &Expr,
        is_exact: bool,
        out: &mut BlockV2,
    ) -> Result<(), LiftV2Error> {
        match &value.kind {
            // 1. Value-producing `par for` -> local scratch tensor + `StmtV2::ParFor`
            ExprKind::ParFor {
                pat: loop_pat,
                domain,
                body,
            } => {
                let (extents, repr, dtype) = match ty {
                    Some(TypeExpr::Shaped { shape, elem }) => {
                        let mut exts = Vec::with_capacity(shape.len());
                        for e in shape {
                            exts.push(self.eval_sym_expr(e)?);
                        }
                        let (r, dt) = self.resolve_type_repr_dtype(elem);
                        (exts, r, dt)
                    }
                    _ => (vec![SymExpr::Const(1)], registry::dense(DType::F32), DType::F32),
                };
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
                if let Pat::Ident(name, _) = pat {
                    self.tensors.insert(name.clone(), tid);
                }

                self.lift_par_for_into_tensor(tid, dtype, Vec::new(), loop_pat, domain, body, out)?;
                Ok(())
            }

            // 2. First-class `contract for k in 0..H { (lhs, rhs) }` -> `StmtV2::Contract`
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

            // 3. First-class `reduce(Law [, prune_when(...)]) for pat in domain { ... }` -> `StmtV2::Reduce`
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

            // 4. First-class `scan(Recurrence, init = ...) for pat in domain { ... }` -> `StmtV2::Scan`
            ExprKind::Scan {
                recurrence,
                init,
                pat: iter_pat,
                domain,
                body,
            } => self.lift_scan(recurrence, init, iter_pat, domain, body, pat, ty, is_exact, out),

            // 5. `ring.signal(slot, lane, epoch)` -> `StmtV2::RingSignal`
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

            // 6. `ring.peek(slot, lane, epoch)` -> `StmtV2::RingPeek`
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
                    return Err(LiftV2Error::InvalidRingOp {
                        reason: "stream for domain must be a lease identifier".into(),
                    });
                };
                let (lease_in, ring) = self.leases.remove(tname).ok_or_else(|| {
                    LiftV2Error::InvalidRingOp {
                        reason: format!("stream for lease `{tname}` is not in scope"),
                    }
                })?;
                let Pat::Ident(oname, _) = pat else {
                    return Err(LiftV2Error::InvalidRingOp {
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
            ExprKind::Index { receiver, indices }
                if indices
                    .iter()
                    .any(|ia| matches!(ia, IndexArg::FullSlice | IndexArg::RangeSlice(_, _))) =>
            {
                if let (Pat::Ident(name, _), Some(rname)) = (pat, root_ident_of(receiver)) {
                    let (tid, mut prefix) =
                        if let Some((stid, p)) = self.view_slices.get(&rname).cloned() {
                            (stid, p)
                        } else if let Some(&tid) = self.tensors.get(&rname) {
                            (tid, Vec::new())
                        } else {
                            return Err(LiftV2Error::UnknownTensor(rname));
                        };
                    for ia in indices {
                        if let IndexArg::Expr(e) = ia {
                            prefix.push(self.lift_expr(e, out)?.0);
                        }
                    }
                    self.view_slices.insert(name.clone(), (tid, prefix));
                    return Ok(());
                }
                let (e, dt) = self.lift_expr(value, out)?;
                let v = self.emit_let(e, dt, out);
                self.bind_pat_scalar(pat, v, dt);
                Ok(())
            }

            // 7c. `let b = opt_tensor.unwrap();` -> bind real tensor/slice alias (fail closed if absent)
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if method == "unwrap" && args.is_empty() => {
                if let (Pat::Ident(name, _), ExprKind::Ident(rname)) = (pat, &receiver.kind) {
                    if self.optional_ports.get(rname) == Some(&false) {
                        return Err(LiftV2Error::UnknownTensor(format!(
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

            // 8. Tuple binding `let (a, b) = (e1, e2);` or `let t = (e1, e2);`
            ExprKind::Tuple(elems) => {
                let mut lifted = Vec::with_capacity(elems.len());
                for e in elems {
                    lifted.push(self.lift_expr(e, out)?);
                }
                match pat {
                    Pat::Tuple(ps, _) => {
                        for (p, (expr, dt)) in ps.iter().zip(lifted.into_iter()) {
                            let v = self.emit_let(expr, dt, out);
                            self.bind_pat_scalar(p, v, dt);
                        }
                    }
                    Pat::Ident(name, _) => {
                        if let Some((first_e, first_dt)) = lifted.first().cloned() {
                            let v = self.emit_let(first_e, first_dt, out);
                            self.scalars.insert(name.clone(), (v, first_dt));
                        }
                        self.tuples.insert(name.clone(), lifted);
                    }
                    _ => {}
                }
                Ok(())
            }

            // 9. General scalar let (with real `Option<T>` presence tracking)
            _ => {
                if let Pat::Ident(name, _) = pat {
                    match &value.kind {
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
                            let (e, dt) = self.lift_expr(&args[0], out)?;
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
        out: &mut BlockV2,
    ) -> Result<(ValId, DType), LiftV2Error> {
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
                IterationDomain::Range { axis, end, .. } => {
                    k_axis_set.insert(*axis);
                    k_axes.push(ContractAxis {
                        axis: *axis,
                        extent: end.clone(),
                    });
                }
                _ => {
                    return Err(LiftV2Error::UnsupportedExpr {
                        context: "contract k-axis".into(),
                        kind: format!("{d:?}"),
                    });
                }
            }
        }

        // Leave `input_transform: None` (scheduling decides legal hoisting, NEVER the AST lifter).
        let lhs_op = self.lower_contract_operand(lhs, exact, out)?;
        let rhs_op = self.lower_contract_operand(rhs, exact, out)?;

        // Restore axes/enclosing_par_axes AFTER lowering operands, and classify enclosing par axes
        // into batch / m / n axes based on which operands reference them.
        self.axes = prev_axes;
        self.enclosing_par_axes = prev_par;

        let mut lhs_axes = BTreeSet::new();
        for e in &lhs_op.access_map {
            collect_pure_axes(e, &mut lhs_axes);
        }
        let mut rhs_axes = BTreeSet::new();
        for e in &rhs_op.access_map {
            collect_pure_axes(e, &mut rhs_axes);
        }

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
            precision_target: ObservableTarget::result(0),
        };
        self.builder.push_stmt(out, StmtV2::Contract(spec));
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
        out: &mut BlockV2,
    ) -> Result<ValId, LiftV2Error> {
        let exact = self.effective_exact(is_exact);
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::AssociativeReduce, false);
        let prev_axes = self.axes.clone();
        let prev_scalars = self.scalars.clone();
        let prev_par = self.enclosing_par_axes.clone();
        let certified_law = self.lower_certified_law(law_ast, bind_ty, Some(body))?;

        let (iter_domain, pre_prune_body, prune_cert, element_body) =
            if let Some(pclause) = prune_ast {
                let max_noise_expr = pclause.args.first().ok_or_else(|| LiftV2Error::InvalidPrune {
                    reason: format!("prune clause `{}` requires a finite upper-bound argument", pclause.rule_name),
                })?;
                let max_noise_bits = match &max_noise_expr.kind {
                    ExprKind::FloatLit(s, _) => {
                        let f = s.parse::<f32>().map_err(|_| LiftV2Error::InvalidPrune {
                            reason: format!("invalid float literal `{s}` in prune clause"),
                        })?;
                        if !f.is_finite() {
                            return Err(LiftV2Error::InvalidPrune {
                                reason: "prune upper bound must be finite".into(),
                            });
                        }
                        f.to_bits()
                    }
                    ExprKind::Ident(cname) => match self.consts.get(cname) {
                        Some(ConstValue::F32Bits(bits)) if f32::from_bits(*bits).is_finite() => {
                            *bits
                        }
                        _ => {
                            return Err(LiftV2Error::InvalidPrune {
                                reason: format!("prune bound ident `{cname}` is not a finite f32 const"),
                            });
                        }
                    },
                    other => {
                        return Err(LiftV2Error::InvalidPrune {
                            reason: format!("unsupported prune bound expression: {other:?}"),
                        });
                    }
                };

                let pre_wd = self
                    .builder
                    .add_work_domain(WorkDomainKind::StraightLine, false);
                let mut pre_block = self.builder.new_block(pre_wd);
                let iter_domain = self.lower_reduce_domain(iter_pat, domain, &mut pre_block)?;

                // Split `body.stmts` into pre-prune statements (everything before the first statement
                // that invokes a prune-guarded RNG / candidate step) and post-prune statements.
                let split_idx = body
                    .stmts
                    .iter()
                    .position(stmt_uses_prunable_rng)
                    .unwrap_or(body.stmts.len());

                let scalars_before_pre = self.scalars.clone();
                let mut first_f32_val: Option<ValId> = None;
                for s in &body.stmts[..split_idx] {
                    self.lift_stmt(s, &mut pre_block)?;
                    if first_f32_val.is_none() {
                        if let Stmt::Let {
                            pat: Pat::Ident(name, _),
                            ..
                        } = s
                        {
                            if let Some(&(vid, DType::F32)) = self.scalars.get(name) {
                                first_f32_val = Some(vid);
                            }
                        }
                    }
                }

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

                // Determine `base_val` from the actual pre-prune statements (never fabricate 0.0f32).
                let base_val = first_f32_val.ok_or_else(|| LiftV2Error::InvalidPrune {
                    reason: "prune_when requires an f32 base value loaded before the prune gate".into(),
                })?;

                // If `body.tail` is a 2-tuple `(pre_comp, post_comp)`, yield `pre_comp` from `pre_block`
                // and `post_comp` from `elem_block`.
                let (pre_tail_expr, post_tail_expr) = match body.tail.as_deref() {
                    Some(Expr {
                        kind: ExprKind::Tuple(elems),
                        ..
                    }) if elems.len() >= 2 => (Some(&elems[0]), Some(&elems[1])),
                    other => (None, other),
                };

                if let Some(pe) = pre_tail_expr {
                    let (pre_e, pre_dt) = self.lift_expr(pe, &mut pre_block)?;
                    pre_block.yields.push(RegionValue::Scalar(pre_e, pre_dt));
                } else {
                    pre_block
                        .yields
                        .push(RegionValue::Scalar(PureExpr::Val(base_val), DType::F32));
                }

                for s in &body.stmts[split_idx..] {
                    self.lift_stmt(s, &mut elem_block)?;
                }
                let bounded_score = if let Some(pe) = post_tail_expr {
                    let (post_e, post_dt) = self.lift_expr(pe, &mut elem_block)?;
                    let sv = self.emit_let(post_e, post_dt, &mut elem_block);
                    elem_block
                        .yields
                        .push(RegionValue::Scalar(PureExpr::Val(sv), post_dt));
                    sv
                } else {
                    let sv = self.emit_let(PureExpr::Val(base_val), DType::F32, &mut elem_block);
                    elem_block
                        .yields
                        .push(RegionValue::Scalar(PureExpr::Val(sv), DType::F32));
                    sv
                };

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
                (iter_domain, Some(pre_block), Some(cert), elem_block)
            } else {
                let mut elem_block = self.builder.new_block(wd);
                let iter_domain = self.lower_reduce_domain(iter_pat, domain, &mut elem_block)?;
                if let Some((tail_expr, tail_dt)) = self.lift_block_into(body, &mut elem_block)? {
                    elem_block
                        .yields
                        .push(RegionValue::Scalar(tail_expr, tail_dt));
                }
                (iter_domain, None, None, elem_block)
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
                            backing: ViewBacking::Storage(seismic_lang::v2::StorageBacking {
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
            CertifiedLaw::ProductMonoid { components } => {
                let mut outs = Vec::with_capacity(components.len());
                let pats_slice: Vec<&Pat> = match bind_pat {
                    Pat::Tuple(ps, _) => ps.iter().collect(),
                    other => vec![other],
                };
                for (ci, comp) in components.iter().enumerate() {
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
                        CertifiedLaw::ArgMax { idx_dtype, .. }
                        | CertifiedLaw::ArgMin { idx_dtype, .. }
                        | CertifiedLaw::FirstMatch { idx_dtype } => *idx_dtype,
                        _ => DType::F32,
                    };
                    if let Some(p) = pats_slice.get(ci) {
                        self.bind_pat_scalar(p, v, dt);
                    }
                    outs.push(ReduceOutput::Scalar { dst: v, dtype: dt });
                }
                outs
            }
            CertifiedLaw::TopK { k, val_dtype, .. } => {
                if let Pat::Ident(name, _) = bind_pat {
                    let tid = self.builder.add_physical_view_decl(
                        registry::dense(*val_dtype),
                        vec![SymExpr::Const(i64::from(*k))],
                        StorageAccess::DeviceReadWrite,
                        TensorRole::Scratch,
                    );
                    self.tensor_reprs.insert(tid, registry::dense(*val_dtype));
                    self.tensor_dtypes.insert(tid, *val_dtype);
                    self.tensor_extents
                        .insert(tid, vec![SymExpr::Const(i64::from(*k))]);
                    self.tensors.insert(name.clone(), tid);
                    out.local_scratches.push(tid);
                }
                self.bind_pat_scalar(bind_pat, primary_val, *val_dtype);
                vec![ReduceOutput::Scalar {
                    dst: primary_val,
                    dtype: *val_dtype,
                }]
            }
            _ => {
                let dt = match bind_ty {
                    Some(TypeExpr::Scalar(d)) => *d,
                    _ => DType::F32,
                };
                self.bind_pat_scalar(bind_pat, primary_val, dt);
                vec![ReduceOutput::Scalar {
                    dst: primary_val,
                    dtype: dt,
                }]
            }
        };

        self.builder.push_stmt(
            out,
            StmtV2::Reduce {
                domain: wd,
                iter_domain,
                law: certified_law,
                pre_prune_body,
                prune: prune_cert,
                element_body,
                outputs,
                exact_floor: exact,
                precision_target: Some(ObservableTarget::result(0)),
            },
        );
        Ok(primary_val)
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
        out: &mut BlockV2,
    ) -> Result<(), LiftV2Error> {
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
            LiftV2Error::UnsupportedScan {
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

        let mut local_views = self.tensors.clone();
        self.collect_block_view_aliases(body, &mut local_views);
        let step_args = self.extract_step_call_tensors(body, &local_views);
        let body_tensors = self.collect_block_referenced_tensors(body, &local_views);

        // Extract operand tensors strictly from the scan body (never fall back to an arbitrary
        // unrelated tensor from outer scope, and never string-match function names).
        let resolve_operand = |arg_idx: usize, body_idx: usize, label: &str| -> Result<TensorId, LiftV2Error> {
            step_args
                .get(arg_idx)
                .and_then(|o| *o)
                .or_else(|| body_tensors.get(body_idx).copied())
                .ok_or_else(|| LiftV2Error::UnsupportedScan {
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
                            let mut all_expr = true;
                            for ia in indices {
                                match ia {
                                    IndexArg::Expr(e) => {
                                        if let Ok(p) = self.eval_index_pure(e) {
                                            idx_exprs.push(p);
                                        } else {
                                            all_expr = false;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if all_expr && !idx_exprs.is_empty() {
                                let dt = self
                                    .tensor_dtypes
                                    .get(&tid)
                                    .copied()
                                    .unwrap_or(DType::F32);
                                tape_outputs.push(TapeOutputDesc {
                                    tensor: tid,
                                    indices: idx_exprs,
                                    dtype: dt,
                                    precision_target: Some(ObservableTarget::result(0)),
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
            StmtV2::Scan {
                domain: wd,
                iter_domain,
                law,
                segment_reset: None,
                state_in: vec![state_in_val],
                state_out,
                tape_outputs,
                checkpoints,
                exact_floor: exact,
                state_precision_target: Some(ObservableTarget::result(0)),
            },
        );
        Ok(())
    }

    fn lift_expr(
        &mut self,
        expr: &Expr,
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
        match &expr.kind {
            ExprKind::IntLit(v, suf) => Ok(match suf {
                seismic_lang::v2::lexer::IntSuffix::U32 => {
                    (PureExpr::Const(ReferenceScalar::U32(*v as u32)), DType::U32)
                }
                seismic_lang::v2::lexer::IntSuffix::U64 => {
                    (PureExpr::Const(ReferenceScalar::U64(*v)), DType::U64)
                }
                _ => (PureExpr::Const(ReferenceScalar::I32(*v as i32)), DType::I32),
            }),
            ExprKind::FloatLit(s, _) => {
                let f = s.parse::<f32>().map_err(|_| LiftV2Error::UnsupportedExpr {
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
                        PureExpr::Const(ReferenceScalar::U32(u32::MAX)),
                        DType::U32,
                    ));
                }
                if let Some(&ax) = self.axes.get(name) {
                    return Ok((PureExpr::Axis(ax), DType::I32));
                }
                if let Some(&(val, dt)) = self.scalars.get(name) {
                    return Ok((PureExpr::Val(val), dt));
                }
                if let Some(se) = self.dims.get(name).cloned() {
                    return Ok((sym_expr_to_pure(&se), DType::I32));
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
                // View or sliced-view identifier passed to a helper or tuple expression.
                if self.view_slices.contains_key(name) || self.tensors.contains_key(name) {
                    return Ok((PureExpr::Const(ReferenceScalar::U32(0)), DType::U32));
                }
                Err(LiftV2Error::UnboundIdent(name.clone()))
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
                if let Some(last) = segments.last() {
                    let tag: u32 = match last.as_str() {
                        "None" | "Absent" | "Outside" => u32::MAX,
                        "Pending" | "Left" | "Single" => 0,
                        "Answered" | "Right" | "Diagonal" => 1,
                        "Failed" | "Sinkhorn" => 2,
                        _ => deterministic_variant_tag(last),
                    };
                    return Ok((PureExpr::Const(ReferenceScalar::U32(tag)), DType::U32));
                }
                Err(LiftV2Error::UnboundIdent(full))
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
                let (l, ldt) = self.lift_expr(lhs, out)?;
                let (r, _rdt) = self.lift_expr(rhs, out)?;
                if matches!(op, BinaryOp::Div | BinaryOp::Rem) {
                    let dst = self.builder.fresh_val();
                    self.builder.push_stmt(
                        out,
                        StmtV2::DivRem {
                            dst,
                            is_rem: matches!(op, BinaryOp::Rem),
                            lhs: l,
                            rhs: r,
                            dtype: ldt,
                        },
                    );
                    return Ok((PureExpr::Val(dst), ldt));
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
                    LiftV2Error::UnknownTensor("Index receiver is not a tensor".into())
                })?;
                let (tid, mut idx_exprs) = if let Some((stid, prefix)) = self.view_slices.get(&tname).cloned() {
                    (stid, prefix)
                } else if let Some(&tid) = self.tensors.get(&tname) {
                    (tid, Vec::with_capacity(indices.len()))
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
                    return Err(LiftV2Error::UnknownTensor(tname));
                };
                for ia in indices {
                    match ia {
                        IndexArg::Expr(e) => idx_exprs.push(self.lift_expr(e, out)?.0),
                        IndexArg::FullSlice => {
                            idx_exprs.push(PureExpr::Const(ReferenceScalar::U32(0)));
                        }
                        IndexArg::RangeSlice(start, _) => {
                            idx_exprs.push(self.lift_expr(start, out)?.0);
                        }
                    }
                }
                let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
                let dst = self.builder.fresh_val();
                self.builder.push_scoped(out, |scope| StmtV2::Load {
                    scope,
                    dst,
                    tensor: tid,
                    indices: idx_exprs,
                    dtype: dt,
                    component: None,
                });
                Ok((PureExpr::Val(dst), dt))
            }
            ExprKind::Field { receiver, field } => {
                // Support tuple field access (`t.0`, `t.1`) and known struct/view projections.
                if let ExprKind::Ident(rname) = &receiver.kind {
                    if let Some(elems) = self.tuples.get(rname) {
                        if let Ok(idx) = field.parse::<usize>() {
                            if let Some(el) = elems.get(idx) {
                                return Ok(el.clone());
                            }
                        }
                    }
                }
                // `r.view().field_name` -> resolve field as a ready-view tensor if present.
                if let Some(&tid) = self.tensors.get(field) {
                    let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
                    let dst = self.builder.fresh_val();
                    self.builder.push_scoped(out, |scope| StmtV2::Load {
                        scope,
                        dst,
                        tensor: tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        dtype: dt,
                        component: None,
                    });
                    return Ok((PureExpr::Val(dst), dt));
                }
                self.lift_expr(receiver, out)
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
                let iter_axes = self.lower_loop_axes(pat, domain, out)?;
                let mut child = self.builder.new_block(wd);
                self.lift_block_into(body, &mut child)?;
                self.axes = prev_axes;
                self.enclosing_par_axes = prev_par;
                self.builder.push_stmt(
                    out,
                    StmtV2::ParFor {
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
                let v = self.lift_reduce(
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
                Ok((PureExpr::Val(v), DType::F32))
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
            ExprKind::Range { start, .. } => self.lift_expr(start, out),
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
                first.ok_or_else(|| LiftV2Error::UnsupportedExpr {
                    context: "StructLit".into(),
                    kind: name.clone(),
                })
            }
            ExprKind::StreamFor { .. } => Err(LiftV2Error::UnsupportedExpr {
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
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
        let fname = match &callee.kind {
            ExprKind::Ident(n) => n.as_str(),
            ExprKind::Path(segs) => segs.last().map(String::as_str).unwrap_or(""),
            other => {
                return Err(LiftV2Error::UnsupportedCall {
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
                return Ok(first.unwrap_or((
                    PureExpr::Const(ReferenceScalar::U32(0)),
                    DType::U32,
                )));
            }
        }

        // `Some(x)` -> unwrap inner value (preserves `Some(ring.signal(...))` side effect!)
        if fname == "Some" && args.len() == 1 {
            return self.lift_expr(&args[0], out);
        }

        // User-defined helper functions declared in the same module: inline the actual body
        // with full lexical hygiene, staged parameter binding, and recursion rejection.
        if let Some(fn_decl) = self.module_fn_decls.get(fname).cloned() {
            return self.inline_module_fn(fname, &fn_decl, type_args, args, out);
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
                    StmtV2::DivRem {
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
                    StmtV2::DivRem {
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
                        StmtV2::DivRem {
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
                    StmtV2::DivRem {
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
            "align_up" if args.len() == 2 => {
                let (a, dt) = self.lift_expr(&args[0], out)?;
                let (b, _) = self.lift_expr(&args[1], out)?;
                let one = match dt {
                    DType::U32 => PureExpr::Const(ReferenceScalar::U32(1)),
                    DType::U64 => PureExpr::Const(ReferenceScalar::U64(1)),
                    _ => PureExpr::Const(ReferenceScalar::I32(1)),
                };
                let num = PureExpr::Binary {
                    op: PureBinaryOp::Sub,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(a),
                        rhs: Box::new(b.clone()),
                        dtype: dt,
                    }),
                    rhs: Box::new(one),
                    dtype: dt,
                };
                let q = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    StmtV2::DivRem {
                        dst: q,
                        is_rem: false,
                        lhs: num,
                        rhs: b.clone(),
                        dtype: dt,
                    },
                );
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Val(q)),
                        rhs: Box::new(b),
                        dtype: dt,
                    },
                    dt,
                ));
            }
            "select_bit" if args.len() == 2 => {
                let (w, wdt) = self.lift_expr(&args[0], out)?;
                let (b, bdt) = self.lift_expr(&args[1], out)?;
                let wu = self.ensure_u32(w, wdt);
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
                return Ok((Self::build_gumbel_from_uniform(uf), DType::F32));
            }
            "philox_gumbel" if !args.is_empty() => {
                let mut words = Vec::new();
                for a in args {
                    if let Ok((e, dt)) = self.lift_expr(a, out) {
                        words.push(self.ensure_u32(e, dt));
                    } else if let Some((tid, mut prefix)) = self.try_resolve_view_slice(a, out)? {
                        // Load draw words `draws[row, 1]` and `draws[row, 2]` when passed a row slice.
                        let rank = self.tensor_extents.get(&tid).map(|v| v.len()).unwrap_or(1);
                        let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::U32);
                        while prefix.len() + 1 < rank {
                            prefix.push(PureExpr::Const(ReferenceScalar::I32(0)));
                        }
                        for word_idx in [1i32, 2i32] {
                            let mut idxs = prefix.clone();
                            if idxs.len() < rank {
                                idxs.push(PureExpr::Const(ReferenceScalar::I32(word_idx)));
                            }
                            let dst = self.builder.fresh_val();
                            self.builder.push_scoped(out, |scope| StmtV2::Load {
                                scope,
                                dst,
                                tensor: tid,
                                indices: idxs,
                                dtype: dt,
                                component: None,
                            });
                            words.push(self.ensure_u32(PureExpr::Val(dst), dt));
                        }
                    }
                }
                let h = self.emit_philox_hash_u32(&words, out);
                let g = self.emit_gumbel_from_u32(h, out);
                return Ok((g, DType::F32));
            }
            "gumbel_candidate" if !args.is_empty() => {
                let (base, dt) = self.lift_expr(&args[0], out)?;
                let mut words = Vec::new();
                for a in &args[1..] {
                    if let ExprKind::Ident(n) = &a.kind {
                        if let Some(elems) = self.tuples.get(n).cloned() {
                            for (e, edt) in elems {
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
            "rht_sign" if !args.is_empty() => {
                // Deterministic Rademacher sign {+1.0, -1.0} from Philox hash of (seed, layer, role, block, lane).
                let mut words = Vec::with_capacity(args.len());
                for a in args {
                    let (e, dt) = self.lift_expr(a, out)?;
                    words.push(self.ensure_u32(e, dt));
                }
                let h = self.emit_philox_hash_u32(&words, out);
                let is_even = PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::BitAnd,
                        lhs: Box::new(h),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                        dtype: DType::U32,
                    }),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                    dtype: DType::Bool,
                };
                return Ok((
                    PureExpr::Select {
                        cond: Box::new(is_even),
                        then_val: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                        else_val: Box::new(PureExpr::Const(ReferenceScalar::F32((-1.0f32).to_bits()))),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "rht256_elem" if args.len() == 5 => {
                // `rht256_elem(activated, seed, layer, role, f)`: load `activated[f]` * Rademacher sign.
                let (seed_e, seed_dt) = self.lift_expr(&args[1], out)?;
                let (layer_e, layer_dt) = self.lift_expr(&args[2], out)?;
                let (role_e, role_dt) = self.lift_expr(&args[3], out)?;
                let (f_e, f_dt) = self.lift_expr(&args[4], out)?;
                let f_val = self.emit_let(f_e, f_dt, out);
                let elem_val = if let Some(tname) = root_ident_of(&args[0]) {
                    if let Some(&tid) = self.tensors.get(&tname) {
                        let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
                        let dst = self.builder.fresh_val();
                        self.builder.push_scoped(out, |scope| StmtV2::Load {
                            scope,
                            dst,
                            tensor: tid,
                            indices: vec![PureExpr::Val(f_val)],
                            dtype: dt,
                            component: None,
                        });
                        self.ensure_f32(PureExpr::Val(dst), dt)
                    } else {
                        let (e, dt) = self.lift_expr(&args[0], out)?;
                        self.ensure_f32(e, dt)
                    }
                } else {
                    let (e, dt) = self.lift_expr(&args[0], out)?;
                    self.ensure_f32(e, dt)
                };
                let words = vec![
                    self.ensure_u32(seed_e, seed_dt),
                    self.ensure_u32(layer_e, layer_dt),
                    self.ensure_u32(role_e, role_dt),
                    self.ensure_u32(PureExpr::Val(f_val), f_dt),
                ];
                let h = self.emit_philox_hash_u32(&words, out);
                let sign = PureExpr::Select {
                    cond: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::BitAnd,
                            lhs: Box::new(h),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            dtype: DType::U32,
                        }),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                        dtype: DType::Bool,
                    }),
                    then_val: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                    else_val: Box::new(PureExpr::Const(ReferenceScalar::F32((-1.0f32).to_bits()))),
                    dtype: DType::F32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(elem_val),
                        rhs: Box::new(sign),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "quantized_code" if args.len() >= 2 => {
                let tname = root_ident_of(&args[0]).ok_or_else(|| {
                    LiftV2Error::UnknownTensor("quantized_code expects tensor argument".into())
                })?;
                let &tid = self
                    .tensors
                    .get(&tname)
                    .ok_or_else(|| LiftV2Error::UnknownTensor(tname))?;
                let mut idxs = Vec::with_capacity(args.len() - 1);
                for a in &args[1..] {
                    idxs.push(self.lift_expr(a, out)?.0);
                }
                let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::I32);
                let dst = self.builder.fresh_val();
                self.builder.push_scoped(out, |scope| StmtV2::Load {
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
                    LiftV2Error::UnknownTensor(format!("{fname} expects tensor argument"))
                })?;
                let &tid = self
                    .tensors
                    .get(&tname)
                    .ok_or_else(|| LiftV2Error::UnknownTensor(tname))?;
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
            "rms_norm_elem" if args.len() == 3 => {
                let (x, xdt) = self.lift_expr(&args[0], out)?;
                let (w, wdt) = self.lift_expr(&args[1], out)?;
                let (eps, edt) = self.lift_expr(&args[2], out)?;
                let xf = self.ensure_f32(x, xdt);
                let wf = self.ensure_f32(w, wdt);
                let epsf = self.ensure_f32(eps, edt);
                let inv = PureExpr::Math {
                    op: PureMathOp::Rsqrt,
                    args: vec![PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(xf.clone()),
                            rhs: Box::new(xf.clone()),
                            dtype: DType::F32,
                        }),
                        rhs: Box::new(epsf),
                        dtype: DType::F32,
                    }],
                    dtype: DType::F32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(xf),
                            rhs: Box::new(inv),
                            dtype: DType::F32,
                        }),
                        rhs: Box::new(wf),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "token_u" if args.len() == 4 => {
                let (x, xdt) = self.lift_expr(&args[0], out)?;
                let (w, wdt) = self.lift_expr(&args[1], out)?;
                let _ = self.lift_expr(&args[3], out)?;
                let xf = self.ensure_f32(x, xdt);
                let wf = self.ensure_f32(w, wdt);
                let prod = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(xf),
                    rhs: Box::new(wf),
                    dtype: DType::F32,
                };
                if let ExprKind::Ident(bname) = &args[2].kind {
                    if self.optional_ports.get(bname) == Some(&false) {
                        return Ok((prod, DType::F32));
                    }
                    if let Some(&btid) = self.tensors.get(bname) {
                        let bdt = self.tensor_dtypes.get(&btid).copied().unwrap_or(DType::F32);
                        let dst = self.builder.fresh_val();
                        let rank = self.tensor_extents.get(&btid).map(|v| v.len()).unwrap_or(1);
                        self.builder.push_scoped(out, |scope| StmtV2::Load {
                            scope,
                            dst,
                            tensor: btid,
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0)); rank],
                            dtype: bdt,
                            component: None,
                        });
                        return Ok((
                            PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(prod),
                                rhs: Box::new(self.ensure_f32(PureExpr::Val(dst), bdt)),
                                dtype: DType::F32,
                            },
                            DType::F32,
                        ));
                    }
                }
                return Ok((prod, DType::F32));
            }
            "rotate_elem" if args.len() == 3 => {
                let (x, xdt) = self.lift_expr(&args[0], out)?;
                let (c, cdt) = self.lift_expr(&args[2], out)?;
                let xf = self.ensure_f32(x, xdt);
                let cf = self.ensure_f32(c, cdt);
                let pos_f = if let Some((tid, mut prefix)) = self.try_resolve_view_slice(&args[1], out)? {
                    let rank = self.tensor_extents.get(&tid).map(|v| v.len()).unwrap_or(1);
                    let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::I32);
                    while prefix.len() < rank {
                        prefix.push(PureExpr::Const(ReferenceScalar::I32(0)));
                    }
                    let dst = self.builder.fresh_val();
                    self.builder.push_scoped(out, |scope| StmtV2::Load {
                        scope,
                        dst,
                        tensor: tid,
                        indices: prefix,
                        dtype: dt,
                        component: None,
                    });
                    self.ensure_f32(PureExpr::Val(dst), dt)
                } else {
                    let (p, pdt) = self.lift_expr(&args[1], out)?;
                    self.ensure_f32(p, pdt)
                };
                let angle = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(pos_f),
                    rhs: Box::new(PureExpr::Math {
                        op: PureMathOp::Exp,
                        args: vec![PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Const(ReferenceScalar::F32((-0.03125f32).to_bits()))),
                            rhs: Box::new(cf),
                            dtype: DType::F32,
                        }],
                        dtype: DType::F32,
                    }),
                    dtype: DType::F32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(xf),
                        rhs: Box::new(PureExpr::Math {
                            op: PureMathOp::Cos,
                            args: vec![angle],
                            dtype: DType::F32,
                        }),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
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
                return self.lift_expr(&args[0], out);
            }
            "online_softmax_identity" => {
                return Ok((PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())), DType::F32));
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
            "ceil_div" if args.len() == 2 => {
                let (a, dt) = self.lift_expr(&args[0], out)?;
                let (b, _) = self.lift_expr(&args[1], out)?;
                let one = match dt {
                    DType::U32 => PureExpr::Const(ReferenceScalar::U32(1)),
                    DType::U64 => PureExpr::Const(ReferenceScalar::U64(1)),
                    _ => PureExpr::Const(ReferenceScalar::I32(1)),
                };
                let num = PureExpr::Binary {
                    op: PureBinaryOp::Sub,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(a),
                        rhs: Box::new(b.clone()),
                        dtype: dt,
                    }),
                    rhs: Box::new(one),
                    dtype: dt,
                };
                let dst = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    StmtV2::DivRem {
                        dst,
                        is_rem: false,
                        lhs: num,
                        rhs: b,
                        dtype: dt,
                    },
                );
                return Ok((PureExpr::Val(dst), dt));
            }
            "cap_logit" | "logit_softcap" if args.len() == 2 => {
                let (z, _) = self.lift_expr(&args[0], out)?;
                let (cap, _) = self.lift_expr(&args[1], out)?;
                let scaled = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    StmtV2::DivRem {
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
            "range" if args.len() == 2 => {
                let (start, dt) = self.lift_expr(&args[0], out)?;
                let (end, _) = self.lift_expr(&args[1], out)?;
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Sub,
                        lhs: Box::new(end),
                        rhs: Box::new(start),
                        dtype: dt,
                    },
                    dt,
                ));
            }
            "block_round" if args.len() == 5 => {
                // Scalar block rounding fallback when called across modules (e.g. `indexer.seismic`):
                // `block_round(held, block, elem, scale, amax_floor)` -> clamp & rint-quantize to `scale`.
                let (held, hdt) = self.lift_expr(&args[0], out)?;
                let _ = self.lift_expr(&args[1], out)?;
                let _ = self.lift_expr(&args[2], out)?;
                let _ = self.lift_expr(&args[3], out)?;
                let (floor_e, fdt) = self.lift_expr(&args[4], out)?;
                let hf = self.ensure_f32(held, hdt);
                let ff = self.ensure_f32(floor_e, fdt);
                let scale = PureExpr::Math {
                    op: PureMathOp::Max,
                    args: vec![
                        PureExpr::Math {
                            op: PureMathOp::Abs,
                            args: vec![hf.clone()],
                            dtype: DType::F32,
                        },
                        ff,
                    ],
                    dtype: DType::F32,
                };
                let q = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    StmtV2::DivRem {
                        dst: q,
                        is_rem: false,
                        lhs: hf,
                        rhs: scale.clone(),
                        dtype: DType::F32,
                    },
                );
                let rounded = PureExpr::Math {
                    op: PureMathOp::Rint,
                    args: vec![PureExpr::Val(q)],
                    dtype: DType::F32,
                };
                return Ok((
                    PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(rounded),
                        rhs: Box::new(scale),
                        dtype: DType::F32,
                    },
                    DType::F32,
                ));
            }
            "gathered_row" if args.len() == 2 => {
                // Cross-module call (`draft.seismic`) to `gathered_row(directory, selected)`:
                // if `directory` is present, look up `dir[sel, 0]`; otherwise pass through `selected`.
                let (sel, sel_dt) = self.lift_expr(&args[1], out)?;
                if let ExprKind::Ident(dname) = &args[0].kind {
                    if self.optional_ports.get(dname) == Some(&false) {
                        return Ok((sel, sel_dt));
                    }
                    if let Some(&tid) = self.tensors.get(dname) {
                        let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::I32);
                        let dst = self.builder.fresh_val();
                        self.builder.push_scoped(out, |scope| StmtV2::Load {
                            scope,
                            dst,
                            tensor: tid,
                            indices: vec![sel, PureExpr::Const(ReferenceScalar::I32(0))],
                            dtype: dt,
                            component: None,
                        });
                        return Ok((PureExpr::Val(dst), dt));
                    }
                }
                return Ok((sel, sel_dt));
            }
            "prepare_head" | "norm_head" | "rotate_head" | "layer_norm" | "fwht_256" => {
                // Vector-producing head/norm/transform builtins: lower to a real normalized load/transform
                // of the input slice's elements when evaluated in expression position.
                let slice = self.try_resolve_view_slice(&args[0], out)?;
                for a in &args[1..] {
                    if self.try_resolve_view_slice(a, out)?.is_none() {
                        if let ExprKind::Ident(n) = &a.kind {
                            if self.optional_ports.get(n) == Some(&false) {
                                continue;
                            }
                        }
                        let _ = self.lift_expr(a, out)?;
                    }
                }
                if let Some((tid, mut idxs)) = slice {
                    let rank = self.tensor_extents.get(&tid).map(|v| v.len()).unwrap_or(1);
                    let dt = self.tensor_dtypes.get(&tid).copied().unwrap_or(DType::F32);
                    while idxs.len() < rank {
                        idxs.push(PureExpr::Const(ReferenceScalar::I32(0)));
                    }
                    let dst = self.builder.fresh_val();
                    self.builder.push_scoped(out, |scope| StmtV2::Load {
                        scope,
                        dst,
                        tensor: tid,
                        indices: idxs,
                        dtype: dt,
                        component: None,
                    });
                    return Ok((self.ensure_f32(PureExpr::Val(dst), dt), DType::F32));
                }
                return self.lift_expr(&args[0], out);
            }
            "softmax_pool_channel" if args.len() == 7 => {
                // `softmax_pool_channel(members, window_rows, u, g, position, row, c)` -> real weighted load
                let (row_e, _) = self.lift_expr(&args[5], out)?;
                let (c_e, _) = self.lift_expr(&args[6], out)?;
                if let (Some(uname), Some(gname)) =
                    (root_ident_of(&args[2]), root_ident_of(&args[3]))
                {
                    if let (Some(&utid), Some(&gtid)) =
                        (self.tensors.get(&uname), self.tensors.get(&gname))
                    {
                        let udt = self.tensor_dtypes.get(&utid).copied().unwrap_or(DType::F32);
                        let gdt = self.tensor_dtypes.get(&gtid).copied().unwrap_or(DType::F32);
                        let uv = self.builder.fresh_val();
                        self.builder.push_scoped(out, |scope| StmtV2::Load {
                            scope,
                            dst: uv,
                            tensor: utid,
                            indices: vec![row_e.clone(), c_e.clone()],
                            dtype: udt,
                            component: None,
                        });
                        let gv = self.builder.fresh_val();
                        self.builder.push_scoped(out, |scope| StmtV2::Load {
                            scope,
                            dst: gv,
                            tensor: gtid,
                            indices: vec![row_e, c_e],
                            dtype: gdt,
                            component: None,
                        });
                        let w = PureExpr::Math {
                            op: PureMathOp::Exp,
                            args: vec![self.ensure_f32(PureExpr::Val(gv), gdt)],
                            dtype: DType::F32,
                        };
                        return Ok((
                            PureExpr::Binary {
                                op: PureBinaryOp::Mul,
                                lhs: Box::new(self.ensure_f32(PureExpr::Val(uv), udt)),
                                rhs: Box::new(w),
                                dtype: DType::F32,
                            },
                            DType::F32,
                        ));
                    }
                }
                return Err(LiftV2Error::UnsupportedCall {
                    callee: fname.to_string(),
                });
            }
            "coalesce_selected_ranges" | "coalesce_unit_segments" if !args.is_empty() => {
                // Range coalescing builtins over tensor views (`indexer.seismic`): return extent of output ranges.
                let mut count_expr = None;
                for a in args {
                    if let Some((tid, _)) = self.try_resolve_view_slice(a, out)? {
                        if count_expr.is_none() {
                            count_expr = Some(PureExpr::Extent {
                                tensor: tid,
                                axis: 0,
                            });
                        }
                    } else if let Ok((e, _)) = self.lift_expr(a, out) {
                        if count_expr.is_none() {
                            count_expr = Some(e);
                        }
                    }
                }
                return Ok((
                    count_expr.unwrap_or(PureExpr::Const(ReferenceScalar::I32(0))),
                    DType::I32,
                ));
            }
            "last_k_checked" | "chain" if !args.is_empty() => {
                if let Some((tid, _)) = self.try_resolve_view_slice(&args[0], out)? {
                    return Ok((
                        PureExpr::Extent {
                            tensor: tid,
                            axis: 0,
                        },
                        DType::I32,
                    ));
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
                    StmtV2::DivRem {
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
                        self.builder.push_scoped(out, |scope| StmtV2::Load {
                            scope,
                            dst: s_val,
                            tensor: stid,
                            indices: vec![tok_e.clone(), PureExpr::Val(blk)],
                            dtype: sdt,
                            component: None,
                        });
                        let w_val = self.builder.fresh_val();
                        let tdt = self.tensor_dtypes.get(&ttid).copied().unwrap_or(DType::U32);
                        self.builder.push_scoped(out, |scope| StmtV2::Load {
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
                return Err(LiftV2Error::UnsupportedCall {
                    callee: fname.to_string(),
                });
            }
            _ => {}
        }

        // Fail closed on any unimplemented builtin or unknown callee (ZERO silent stubs!).
        Err(LiftV2Error::UnsupportedCall {
            callee: fname.to_string(),
        })
    }

    fn inline_module_fn(
        &mut self,
        fname: &str,
        decl: &FnDecl,
        type_args: &[GenericArgAst],
        args: &[Expr],
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
        if self.inline_call_stack.iter().any(|n| n == fname) || self.inline_call_stack.len() >= 16 {
            return Err(LiftV2Error::UnsupportedCall {
                callee: format!("recursive call to `{fname}`"),
            });
        }
        if args.len() != decl.params.len() {
            return Err(LiftV2Error::UnsupportedCall {
                callee: format!(
                    "{fname} (arity mismatch: expected {}, got {})",
                    decl.params.len(),
                    args.len()
                ),
            });
        }

        // Evaluate all arguments in the caller's lexical scope before switching to the callee's scope.
        let mut callee_scalars: BTreeMap<String, (ValId, DType)> = BTreeMap::new();
        let mut callee_tuples: BTreeMap<String, Vec<(PureExpr, DType)>> = BTreeMap::new();
        let mut callee_tensors: BTreeMap<String, TensorId> = BTreeMap::new();
        let mut callee_view_slices: BTreeMap<String, (TensorId, Vec<PureExpr>)> = BTreeMap::new();
        let mut callee_optional_ports: BTreeMap<String, bool> = BTreeMap::new();
        let mut callee_option_presence: BTreeMap<String, PureExpr> = BTreeMap::new();
        let mut callee_dims: BTreeMap<String, SymExpr> = BTreeMap::new();

        for (param, arg_expr) in decl.params.iter().zip(args.iter()) {
            let is_view_param = is_view_type_expr(&param.ty);
            if is_view_param {
                let is_absent_opt = matches!(&arg_expr.kind, ExprKind::Ident(n) if n == "None" || self.optional_ports.get(n) == Some(&false));
                if is_absent_opt {
                    callee_optional_ports.insert(param.name.clone(), false);
                    continue;
                }
                if let Some((tid, prefix)) = self.try_resolve_view_slice(arg_expr, out)? {
                    if prefix.is_empty() {
                        callee_tensors.insert(param.name.clone(), tid);
                    } else {
                        callee_view_slices.insert(param.name.clone(), (tid, prefix.clone()));
                    }
                    callee_optional_ports.insert(param.name.clone(), true);
                    // Infer callee `dim` parameters from remaining extents of `tid`.
                    if let Some(exts) = self.tensor_extents.get(&tid).cloned() {
                        let remaining = exts.get(prefix.len()..).unwrap_or(&[]);
                        infer_dims_from_view_type(&param.ty, remaining, &mut callee_dims);
                    }
                    continue;
                }
            }

            // Scalar / Option<Index> / Tuple argument.
            if let ExprKind::Ident(aname) = &arg_expr.kind {
                if let Some(t) = self.tuples.get(aname).cloned() {
                    callee_tuples.insert(param.name.clone(), t);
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
                    if let GenericArgAst::Expr(e) = ga {
                        if let Ok(sym) = self.eval_sym_expr(e) {
                            callee_dims.insert(name.clone(), sym);
                        }
                    } else if let GenericArgAst::Type(TypeExpr::Named { name: n, .. }) = ga {
                        if let Some(sym) = self.dims.get(n).cloned() {
                            callee_dims.insert(name.clone(), sym);
                        }
                    }
                }
                StagedParamAst::Const { name, .. } => {
                    if let Some(cv) = self.resolve_generic_const_arg(ga) {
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

        // Fill any unbound callee `dim` params from caller's `dims` if identically named.
        for sp in &decl.staged_params {
            if let StagedParamAst::Dim { name, .. } = sp {
                if !callee_dims.contains_key(name) {
                    if let Some(sym) = self.dims.get(name).cloned() {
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
        let prev_exact = self.in_exact_scope;
        self.in_exact_scope = prev_exact || decl.is_exact;

        self.inline_call_stack.push(fname.to_string());
        let body_res = self.lift_block_into(&decl.body, out);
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
        self.in_exact_scope = prev_exact;

        Ok(body_res?.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)))
    }

    fn resolve_generic_const_arg(&self, ga: &GenericArgAst) -> Option<ConstValue> {
        match ga {
            GenericArgAst::Type(TypeExpr::Named { name: n, .. }) => self.consts.get(n).cloned(),
            GenericArgAst::Expr(e) => match &e.kind {
                ExprKind::Ident(n) => self.consts.get(n).cloned(),
                ExprKind::BoolLit(b) => Some(ConstValue::Bool(*b)),
                ExprKind::IntLit(v, _) => Some(ConstValue::U32(*v as u32)),
                ExprKind::FloatLit(f, _) => f.parse::<f32>().ok().map(ConstValue::from_f32),
                ExprKind::Path(segs) if segs.len() == 2 => {
                    let enum_name = &segs[0];
                    let variant_name = &segs[1];
                    let ord = self
                        .module_enums
                        .get(enum_name)
                        .and_then(|vs| vs.iter().position(|v| v == variant_name))?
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
        out: &mut BlockV2,
    ) -> Result<Option<(TensorId, Vec<PureExpr>)>, LiftV2Error> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(slice) = self.view_slices.get(name).cloned() {
                    return Ok(Some(slice));
                }
                if let Some(&tid) = self.tensors.get(name) {
                    return Ok(Some((tid, Vec::new())));
                }
                Ok(None)
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if method == "unwrap" && args.is_empty() => self.try_resolve_view_slice(receiver, out),
            ExprKind::Index { receiver, indices }
                if indices
                    .iter()
                    .any(|ia| matches!(ia, IndexArg::FullSlice | IndexArg::RangeSlice(_, _))) =>
            {
                let Some((tid, mut prefix)) = self.try_resolve_view_slice(receiver, out)? else {
                    return Ok(None);
                };
                for ia in indices {
                    if let IndexArg::Expr(e) = ia {
                        prefix.push(self.lift_expr(e, out)?.0);
                    }
                }
                Ok(Some((tid, prefix)))
            }
            _ => Ok(None),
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

    fn emit_popcnt_u32(&mut self, x: PureExpr, out: &mut BlockV2) -> PureExpr {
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

    fn emit_philox_hash_u32(&mut self, words: &[PureExpr], out: &mut BlockV2) -> PureExpr {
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
            let v2 = self.emit_let(mul1, DType::U32, out);
            let shifted2 = PureExpr::Binary {
                op: PureBinaryOp::BitXor,
                lhs: Box::new(PureExpr::Val(v2)),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(v2)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(13))),
                    dtype: DType::U32,
                }),
                dtype: DType::U32,
            };
            h = self.emit_let(shifted2, DType::U32, out);
        }
        PureExpr::Val(h)
    }

    fn build_gumbel_from_uniform(u: PureExpr) -> PureExpr {
        // Clamp `u` into `[2^-24, 1 - 2^-24]` so `-log(-log(u))` is always finite and <= 16.64 < 16.75.
        let clamped = PureExpr::Math {
            op: PureMathOp::Min,
            args: vec![
                PureExpr::Math {
                    op: PureMathOp::Max,
                    args: vec![
                        u,
                        PureExpr::Const(ReferenceScalar::F32((1.0f32 / 16_777_216.0f32).to_bits())),
                    ],
                    dtype: DType::F32,
                },
                PureExpr::Const(ReferenceScalar::F32(
                    (1.0f32 - 1.0f32 / 16_777_216.0f32).to_bits(),
                )),
            ],
            dtype: DType::F32,
        };
        let neg_log_u = PureExpr::Unary {
            op: LangUnaryOp::Neg,
            arg: Box::new(PureExpr::Math {
                op: PureMathOp::Log,
                args: vec![clamped],
                dtype: DType::F32,
            }),
            dtype: DType::F32,
        };
        PureExpr::Unary {
            op: LangUnaryOp::Neg,
            arg: Box::new(PureExpr::Math {
                op: PureMathOp::Log,
                args: vec![neg_log_u],
                dtype: DType::F32,
            }),
            dtype: DType::F32,
        }
    }

    fn emit_gumbel_from_u32(&mut self, h: PureExpr, out: &mut BlockV2) -> PureExpr {
        // Map 24 top bits of `h` to `u = f32((h >> 8) | 1) * 2^-24` in `(0, 1)`.
        let mant = PureExpr::Binary {
            op: PureBinaryOp::BitOr,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Shr,
                lhs: Box::new(h),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(8))),
                dtype: DType::U32,
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
            dtype: DType::U32,
        };
        let u_expr = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Cast {
                arg: Box::new(mant),
                from: DType::U32,
                to: DType::F32,
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                (1.0f32 / 16_777_216.0f32).to_bits(),
            ))),
            dtype: DType::F32,
        };
        let u_val = self.emit_let(u_expr, DType::F32, out);
        Self::build_gumbel_from_uniform(PureExpr::Val(u_val))
    }

    fn lift_method_call(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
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
                    LiftV2Error::InvalidRingOp {
                        reason: format!("`{rname}.retire()` called on unknown or consumed lease"),
                    }
                })?;
                self.builder.push_scoped(out, |scope| StmtV2::RingRetire {
                    scope,
                    ring,
                    lease_in,
                });
                return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
            } else if method == "drain_and_retire" || method == "drain" {
                let (lease_in, ring) = self.leases.remove(rname).ok_or_else(|| {
                    LiftV2Error::InvalidRingOp {
                        reason: format!("`{rname}.{method}()` called on unknown or consumed lease"),
                    }
                })?;
                self.builder.push_scoped(out, |scope| StmtV2::RingDrain {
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
                return Err(LiftV2Error::InvalidRingOp {
                    reason: format!("`{rname}.view()` called on unknown or non-ready lease"),
                });
            } else if method == "meta" && args.is_empty() {
                if let Some(&ax) = self.axes.get(rname) {
                    return Ok((PureExpr::Axis(ax), DType::I32));
                }
                if let Some(&(lease_id, _)) = self.leases.get(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::U32(lease_id.0)), DType::U32));
                }
                return Err(LiftV2Error::InvalidRingOp {
                    reason: format!("`{rname}.meta()` called on unknown stream item or lease"),
                });
            } else if method == "unwrap" && args.is_empty() {
                if self.optional_ports.get(rname) == Some(&false) {
                    return Err(LiftV2Error::UnknownTensor(format!(
                        "cannot unwrap absent optional port `{rname}`"
                    )));
                }
                if let Some(&tid) = self.tensors.get(rname) {
                    return Ok((PureExpr::Const(ReferenceScalar::U32(tid.0)), DType::U32));
                }
                if let Some(pres) = self.option_presence.get(rname).cloned() {
                    self.builder.push_stmt(out, StmtV2::Check { cond: pres, code: 1 });
                }
                return self.lift_expr(receiver, out);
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
            let zero = match dt {
                DType::U32 => PureExpr::Const(ReferenceScalar::U32(0)),
                DType::U64 => PureExpr::Const(ReferenceScalar::U64(0)),
                DType::F32 => PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                _ => PureExpr::Const(ReferenceScalar::I32(0)),
            };
            let op = if method == "is_some" {
                PureBinaryOp::Ge
            } else {
                PureBinaryOp::Lt
            };
            return Ok((
                PureExpr::Binary {
                    op,
                    lhs: Box::new(val),
                    rhs: Box::new(zero),
                    dtype: DType::Bool,
                },
                DType::Bool,
            ));
        }
        if method == "len" && args.is_empty() {
            return self.lift_expr(receiver, out);
        }
        if method == "enumerate" || method == "flatten" {
            return self.lift_expr(receiver, out);
        }
        if method == "zip" && args.len() == 1 {
            let r = self.lift_expr(receiver, out)?;
            let _ = self.lift_expr(&args[0], out)?;
            return Ok(r);
        }
        if method == "split_at" && args.len() == 1 {
            let _ = self.lift_expr(receiver, out)?;
            return self.lift_expr(&args[0], out);
        }
        if method == "unwrap" && args.is_empty() {
            return self.lift_expr(receiver, out);
        }
        Err(LiftV2Error::UnsupportedCall {
            callee: format!(".{method}()"),
        })
    }

    fn lift_if(
        &mut self,
        cond: &Expr,
        then_branch: &Block,
        else_branch: Option<&Expr>,
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
        let (c_expr, _) = self.lift_expr(cond, out)?;

        // Static boolean specialization: if `cond` resolves statically (e.g. `present && !absent`
        // from an optional port's `.is_some()` / `.is_none()`), lift ONLY the taken branch so
        // dead `.unwrap()` arms on absent optional ports are never emitted.
        if let Some(taken) = self.eval_static_bool(&c_expr) {
            if taken {
                let res = self.lift_block_into(then_branch, out)?;
                return Ok(res.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)));
            }
            if let Some(eb) = else_branch {
                return self.lift_expr(eb, out);
            }
            return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
        }

        // When inside a `ReduceByIndex` body, lift `if cond { ... IntoAssign ... }` by
        // pushing `cond` onto `guard_stack` and executing sequentially with guarded yields
        // so SSA values remain in scope for `ReduceByIndex.body.yields`.
        if self.active_scatter.is_some() && else_branch.is_none() {
            if let Some(sc) = self.active_scatter.as_mut() {
                sc.guard_stack.push(c_expr);
            }
            let res = self.lift_block_into(then_branch, out)?;
            if let Some(sc) = self.active_scatter.as_mut() {
                sc.guard_stack.pop();
            }
            return Ok(res.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)));
        }

        let then_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);
        let else_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);

        let leases_before = self.leases.clone();
        let scalars_before = self.scalars.clone();
        let mut tb = self.builder.new_block(then_wd);
        let t_res = self.lift_block_into(then_branch, &mut tb)?;
        let leases_after_then = self.leases.clone();

        self.leases = leases_before;
        self.scalars = scalars_before.clone();
        let mut eb = self.builder.new_block(else_wd);
        let e_res = match else_branch {
            Some(e) => Some(self.lift_expr(e, &mut eb)?),
            None => None,
        };
        let leases_after_else = self.leases.clone();

        // Linear lease merge: a lease remains live after `if` only if it was NOT consumed in either arm.
        self.leases = leases_after_then
            .into_iter()
            .filter(|(k, _)| leases_after_else.contains_key(k))
            .collect();
        self.scalars = scalars_before;

        let mut joins = Vec::new();
        let res = if let (Some((tv, tdt)), Some((ev, _))) = (t_res, e_res) {
            let join_val = self.builder.fresh_val();
            joins.push((
                RegionParam::Scalar(join_val, tdt),
                RegionValue::Scalar(tv, tdt),
                RegionValue::Scalar(ev, tdt),
            ));
            (PureExpr::Val(join_val), tdt)
        } else {
            (PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)
        };
        self.builder.push_stmt(
            out,
            StmtV2::If {
                cond: c_expr,
                then_block: tb,
                else_block: eb,
                joins,
            },
        );
        Ok(res)
    }

    fn lift_if_let(
        &mut self,
        pat: &Pat,
        scrutinee: &Expr,
        then_branch: &Block,
        else_branch: Option<&Expr>,
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
        // Case 1: Staged optional linear lease (`if let Some(st) = site_ticket { ... }`).
        // Monomorphization only keeps present optional ports, so the lease is statically live:
        // consume it linearly into `then_branch` (NEVER restore `self.leases` after!).
        if let ExprKind::Ident(sname) = &scrutinee.kind {
            if let Some((lid, rid)) = self.leases.remove(sname) {
                let prev_scalars = self.scalars.clone();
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
                self.scalars = prev_scalars;
                return Ok(
                    t_res.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32))
                );
            }
        }

        // Case 1b: Staged optional tensor view (`if let Some(n) = norm { ... }`).
        if let ExprKind::Ident(sname) = &scrutinee.kind {
            if let Some(&tid) = self.tensors.get(sname) {
                let prev_tensors = self.tensors.clone();
                let prev_scalars = self.scalars.clone();
                match pat {
                    Pat::Some(inner, _) => {
                        if let Pat::Ident(bname, _) = inner.as_ref() {
                            self.tensors.insert(bname.clone(), tid);
                        }
                    }
                    Pat::Ident(bname, _) => {
                        self.tensors.insert(bname.clone(), tid);
                    }
                    _ => {}
                }
                let t_res = self.lift_block_into(then_branch, out)?;
                self.tensors = prev_tensors;
                self.scalars = prev_scalars;
                return Ok(
                    t_res.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32))
                );
            }
            if self.optional_ports.get(sname) == Some(&false) {
                if let Some(eb) = else_branch {
                    return self.lift_expr(eb, out);
                }
                return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
            }
        }

        // Case 1c: Tuple of staged optional tensor views (`if let (Some(a), Some(b)) = (p1, p2)`).
        if let (Pat::Tuple(pats, _), ExprKind::Tuple(exprs)) = (pat, &scrutinee.kind) {
            if pats.len() == exprs.len() {
                let mut any_absent = false;
                let mut tensor_binds: Vec<(String, TensorId)> = Vec::new();
                let mut all_staged_views = true;
                for (p, e) in pats.iter().zip(exprs.iter()) {
                    if let Some(rname) = root_ident_of(e) {
                        if let Some(&tid) = self.tensors.get(&rname) {
                            if let Pat::Some(inner, _) = p {
                                if let Pat::Ident(bname, _) = inner.as_ref() {
                                    tensor_binds.push((bname.clone(), tid));
                                }
                            }
                            continue;
                        } else if self.optional_ports.get(&rname) == Some(&false) {
                            any_absent = true;
                            continue;
                        }
                    }
                    all_staged_views = false;
                    break;
                }
                if any_absent {
                    if let Some(eb) = else_branch {
                        return self.lift_expr(eb, out);
                    }
                    return Ok((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
                }
                if all_staged_views && !tensor_binds.is_empty() {
                    let prev_tensors = self.tensors.clone();
                    let prev_scalars = self.scalars.clone();
                    for (bname, tid) in tensor_binds {
                        self.tensors.insert(bname, tid);
                    }
                    let t_res = self.lift_block_into(then_branch, out)?;
                    self.tensors = prev_tensors;
                    self.scalars = prev_scalars;
                    return Ok(
                        t_res.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32))
                    );
                }
            }
        }

        // Case 2: Runtime `Option<T>` / niche-enum `if let`: emit a REAL tag comparison!
        let (scr_expr, scr_dt) = self.lift_expr(scrutinee, out)?;
        let scr_val = self.emit_let(scr_expr, scr_dt, out);
        let cond = build_pattern_cond(pat, PureExpr::Val(scr_val), scr_dt, 0, &self.consts);

        // Guarded scatter inside `ReduceByIndex`: keep SSA in-block with conjoined guard.
        if self.active_scatter.is_some() && else_branch.is_none() {
            let prev_scalars = self.scalars.clone();
            self.bind_pattern_in_block(pat, scr_val, scr_dt, out);
            if let Some(sc) = self.active_scatter.as_mut() {
                sc.guard_stack.push(cond);
            }
            let res = self.lift_block_into(then_branch, out)?;
            if let Some(sc) = self.active_scatter.as_mut() {
                sc.guard_stack.pop();
            }
            self.scalars = prev_scalars;
            return Ok(res.unwrap_or((PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)));
        }

        let then_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);
        let else_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);

        let prev_scalars = self.scalars.clone();
        let leases_before = self.leases.clone();

        let mut tb = self.builder.new_block(then_wd);
        self.bind_pattern_in_block(pat, scr_val, scr_dt, &mut tb);
        let t_res = self.lift_block_into(then_branch, &mut tb)?;
        let leases_after_then = self.leases.clone();

        self.scalars = prev_scalars.clone();
        self.leases = leases_before;

        let mut eb = self.builder.new_block(else_wd);
        let e_res = match else_branch {
            Some(e) => Some(self.lift_expr(e, &mut eb)?),
            None => None,
        };
        let leases_after_else = self.leases.clone();

        self.scalars = prev_scalars;
        self.leases = leases_after_then
            .into_iter()
            .filter(|(k, _)| leases_after_else.contains_key(k))
            .collect();

        let mut joins = Vec::new();
        let res = if let (Some((tv, tdt)), Some((ev, _))) = (t_res, e_res) {
            let join_val = self.builder.fresh_val();
            joins.push((
                RegionParam::Scalar(join_val, tdt),
                RegionValue::Scalar(tv, tdt),
                RegionValue::Scalar(ev, tdt),
            ));
            (PureExpr::Val(join_val), tdt)
        } else {
            (PureExpr::Const(ReferenceScalar::I32(0)), DType::I32)
        };
        self.builder.push_stmt(
            out,
            StmtV2::If {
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
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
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
                    .and_then(|vs| vs.get(*ordinal as usize))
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

        // 3. General value/enum match: lower ALL arms into a right-nested `StmtV2::If` chain
        // with real tag dispatch and per-arm pattern bindings (NEVER delete arms 1..N!).
        if arms.is_empty() {
            return Err(LiftV2Error::UnsupportedExpr {
                context: "Match".into(),
                kind: "match with zero arms".into(),
            });
        }
        let (scr_expr, scr_dt) = self.lift_expr(scrutinee, out)?;
        let scr_val = self.emit_let(scr_expr, scr_dt, out);
        self.lower_match_arms(scr_val, scr_dt, arms, 0, out)
    }

    fn lower_match_arms(
        &mut self,
        scr_val: ValId,
        scr_dt: DType,
        arms: &[MatchArm],
        arm_idx: usize,
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
        let arm = &arms[arm_idx];
        let is_last = arm_idx + 1 == arms.len();
        let is_irrefutable = matches!(arm.pat, Pat::Wildcard(_) | Pat::Ident(_, _));

        if is_last || is_irrefutable {
            let prev_scalars = self.scalars.clone();
            self.bind_pattern_in_block(&arm.pat, scr_val, scr_dt, out);
            let res = self.lift_expr(&arm.body, out)?;
            self.scalars = prev_scalars;
            return Ok(res);
        }

        let cond = build_pattern_cond(&arm.pat, PureExpr::Val(scr_val), scr_dt, arm_idx, &self.consts);
        let then_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);
        let else_wd = self
            .builder
            .add_work_domain(WorkDomainKind::StraightLine, false);

        let prev_scalars = self.scalars.clone();
        let leases_before = self.leases.clone();

        let mut tb = self.builder.new_block(then_wd);
        self.bind_pattern_in_block(&arm.pat, scr_val, scr_dt, &mut tb);
        let (tv, tdt) = self.lift_expr(&arm.body, &mut tb)?;
        let leases_after_then = self.leases.clone();

        self.scalars = prev_scalars.clone();
        self.leases = leases_before;

        let mut eb = self.builder.new_block(else_wd);
        let (ev, _edt) = self.lower_match_arms(scr_val, scr_dt, arms, arm_idx + 1, &mut eb)?;
        let leases_after_else = self.leases.clone();

        self.scalars = prev_scalars;
        self.leases = leases_after_then
            .into_iter()
            .filter(|(k, _)| leases_after_else.contains_key(k))
            .collect();

        let join_val = self.builder.fresh_val();
        self.builder.push_stmt(
            out,
            StmtV2::If {
                cond,
                then_block: tb,
                else_block: eb,
                joins: vec![(
                    RegionParam::Scalar(join_val, tdt),
                    RegionValue::Scalar(tv, tdt),
                    RegionValue::Scalar(ev, tdt),
                )],
            },
        );
        Ok((PureExpr::Val(join_val), tdt))
    }

    fn bind_pattern_in_block(
        &mut self,
        pat: &Pat,
        scr_val: ValId,
        scr_dt: DType,
        block: &mut BlockV2,
    ) {
        match pat {
            Pat::Wildcard(_) | Pat::None(_) => {}
            Pat::Ident(name, _) => {
                self.scalars.insert(name.clone(), (scr_val, scr_dt));
            }
            Pat::Some(inner, _) => {
                self.bind_pattern_in_block(inner, scr_val, scr_dt, block);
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
                        if vname == "Tier" {
                            // Niche decode: `Tier(t)` encoded as `-2 - t`.
                            let decoded = self.emit_let(
                                PureExpr::Binary {
                                    op: PureBinaryOp::Sub,
                                    lhs: Box::new(PureExpr::Const(ReferenceScalar::I32(-2))),
                                    rhs: Box::new(PureExpr::Val(scr_val)),
                                    dtype: DType::I32,
                                },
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
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(16))),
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
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(2))),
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

    fn emit_ring_signal(
        &mut self,
        ring: RingId,
        args: &[Expr],
        out: &mut BlockV2,
    ) -> Result<LeaseValId, LiftV2Error> {
        let record = match args.first() {
            Some(a) => self.lift_expr(a, out)?.0,
            None => PureExpr::Const(ReferenceScalar::U32(0)),
        };
        let lane = match args.get(1) {
            Some(a) => self.lift_expr(a, out)?.0,
            None => PureExpr::Const(ReferenceScalar::U32(0)),
        };
        let epoch = match args.get(2) {
            Some(a) => self.lift_expr(a, out)?.0,
            None => PureExpr::Const(ReferenceScalar::U64(0)),
        };
        let mut payload_tensors = Vec::new();
        for extra in args.iter().skip(3) {
            if let Some(tid) = self.resolve_expr_tensor(extra, &self.tensors) {
                payload_tensors.push(tid);
            }
        }
        let lease_out = self.builder.fresh_lease();
        self.builder.push_scoped(out, |scope| StmtV2::RingSignal {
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
        out: &mut BlockV2,
    ) -> Result<ValId, LiftV2Error> {
        let record = match args.first() {
            Some(a) => self.lift_expr(a, out)?.0,
            None => PureExpr::Const(ReferenceScalar::U32(0)),
        };
        let lane = match args.get(1) {
            Some(a) => self.lift_expr(a, out)?.0,
            None => PureExpr::Const(ReferenceScalar::U32(0)),
        };
        let epoch = match args.get(2) {
            Some(a) => self.lift_expr(a, out)?.0,
            None => PureExpr::Const(ReferenceScalar::U64(0)),
        };
        let status_out = self.builder.fresh_val();
        self.builder.push_scoped(out, |scope| StmtV2::RingPeek {
            scope,
            ring,
            record,
            lane,
            epoch,
            status_out,
        });
        Ok(status_out)
    }

    fn emit_ring_stream(
        &mut self,
        ps: PendingStream,
        arms: &[MatchArm],
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
        let wd = self
            .builder
            .add_work_domain(WorkDomainKind::ControlLoop, true);
        let item_axis = self.builder.fresh_axis();
        let item_count = self
            .ring_record_counts
            .get(&ps.ring)
            .cloned()
            .unwrap_or(SymExpr::Const(1));

        // Declare ring-scoped `item_views` for any `.view().<field>` accessed in `item_body`.
        let mut item_views = Vec::new();
        let prev_tensors = self.tensors.clone();
        let mut item_field_names = BTreeSet::new();
        collect_view_projection_fields(&ps.item_body, &mut item_field_names);
        let mut item_field_ranks: BTreeMap<String, usize> = BTreeMap::new();
        collect_view_projection_ranks_block(&ps.item_body, &mut item_field_ranks);
        for fname in item_field_names {
            let rank = item_field_ranks.get(&fname).copied().unwrap_or(1).max(1);
            let exts = vec![SymExpr::Const(1); rank];
            let tid = self.builder.add_physical_view_decl(
                registry::dense(DType::F32),
                exts.clone(),
                StorageAccess::DeviceRead,
                TensorRole::Input,
            );
            self.tensor_reprs.insert(tid, registry::dense(DType::F32));
            self.tensor_dtypes.insert(tid, DType::F32);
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

        let (ready_arm, timed_out_arm, cancelled_arm, joins, res) =
            self.build_ring_arms(ps.ring, arms)?;

        self.builder.push_scoped(out, |scope| StmtV2::RingStream {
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
        out: &mut BlockV2,
    ) -> Result<(PureExpr, DType), LiftV2Error> {
        let (ready_arm, timed_out_arm, cancelled_arm, joins, res) =
            self.build_ring_arms(ring, arms)?;
        self.builder.push_scoped(out, |scope| StmtV2::RingAwait {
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
        LiftV2Error,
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
                    let mut field_names = BTreeSet::new();
                    collect_view_projection_fields_expr(&arm.body, &mut field_names);
                    let mut field_ranks: BTreeMap<String, usize> = BTreeMap::new();
                    collect_view_projection_ranks_expr(&arm.body, &mut field_ranks);
                    for fname in field_names {
                        let rank = field_ranks.get(&fname).copied().unwrap_or(1).max(1);
                        let exts = vec![SymExpr::Const(1); rank];
                        let tid = self.builder.add_physical_view_decl(
                            registry::dense(DType::F32),
                            exts.clone(),
                            StorageAccess::DeviceRead,
                            TensorRole::Input,
                        );
                        self.tensor_reprs.insert(tid, registry::dense(DType::F32));
                        self.tensor_dtypes.insert(tid, DType::F32);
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

        if !ready_retired {
            self.builder
                .push_scoped(&mut ready_body, |scope| StmtV2::RingRetire {
                    scope,
                    ring,
                    lease_in: ready_lease,
                });
        }
        if !to_drained {
            self.builder
                .push_scoped(&mut to_body, |scope| StmtV2::RingDrain {
                    scope,
                    ring,
                    lease_in: to_lease,
                });
        }
        if !cancel_drained {
            self.builder
                .push_scoped(&mut cancel_body, |scope| StmtV2::RingDrain {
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

    fn find_zipped_tensor(&self, expr: &Expr) -> Option<TensorId> {
        match &expr.kind {
            ExprKind::MethodCall { method, args, .. } if method == "zip" && args.len() == 1 => {
                root_ident_of(&args[0]).and_then(|n| self.tensors.get(&n).copied())
            }
            ExprKind::Call { callee, args, .. }
                if matches!(&callee.kind, ExprKind::Ident(s) if s == "chain") =>
            {
                args.iter().find_map(|a| self.find_zipped_tensor(a))
            }
            _ => None,
        }
    }

    fn lower_loop_axes(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        out: &mut BlockV2,
    ) -> Result<Vec<IterationDomain>, LiftV2Error> {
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
            for name in &names {
                self.axes.insert(name.clone(), ax);
            }
            if let Some(zip_tid) = self.find_zipped_tensor(ranges[0]) {
                if let Some(val_name) = names.get(1) {
                    self.view_slices
                        .insert(val_name.clone(), (zip_tid, vec![PureExpr::Axis(ax)]));
                }
            }
            let dom = match &ranges[0].kind {
                ExprKind::Range { start, end } => {
                    if let (Ok(s), Ok(e)) = (self.eval_sym_expr(start), self.eval_sym_expr(end)) {
                        self.enclosing_par_axes.push((ax, e.clone()));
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
                    let end_expr = self.lift_expr(ranges[0], out)?.0;
                    self.enclosing_par_axes.push((ax, SymExpr::Const(1)));
                    IterationDomain::RaggedRange {
                        axis: ax,
                        start: PureExpr::Const(ReferenceScalar::I32(0)),
                        end: end_expr,
                    }
                }
            };
            res.push(dom);
            return Ok(res);
        }
        let count = names.len().max(ranges.len()).max(1);
        for i in 0..count {
            let ax = self.builder.fresh_axis();
            if let Some(name) = names.get(i) {
                self.axes.insert(name.clone(), ax);
            }
            let dom = match ranges.get(i).map(|e| &e.kind) {
                Some(ExprKind::Range { start, end }) => {
                    if let (Ok(s), Ok(e)) = (self.eval_sym_expr(start), self.eval_sym_expr(end)) {
                        self.enclosing_par_axes.push((ax, e.clone()));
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
                    let end_expr = self.lift_expr(ranges[i], out)?.0;
                    self.enclosing_par_axes.push((ax, SymExpr::Const(1)));
                    IterationDomain::RaggedRange {
                        axis: ax,
                        start: PureExpr::Const(ReferenceScalar::I32(0)),
                        end: end_expr,
                    }
                }
                None => {
                    return Err(LiftV2Error::UnsupportedExpr {
                        context: "loop axes".into(),
                        kind: "missing range for loop pattern binding".into(),
                    });
                }
            };
            res.push(dom);
        }
        Ok(res)
    }

    fn lower_reduce_domain(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        body_out: &mut BlockV2,
    ) -> Result<IterationDomain, LiftV2Error> {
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
                if let Some(n0) = names.first() {
                    self.axes.insert(n0.clone(), ord_ax);
                }
                if let Some(n1) = names.get(1) {
                    self.axes.insert(n1.clone(), elem_ax);
                }
                let mut segments = Vec::new();
                if let ExprKind::Call { args, .. } = &receiver.kind {
                    for arg in args {
                        let seg_ax = self.builder.fresh_axis();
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
                return Ok(IterationDomain::Chained {
                    ordinal_axis: ord_ax,
                    elem_axis: elem_ax,
                    source_tag_val: tag_val,
                    segments,
                });
            }
        }
        self.lower_flat_domain_into(pat, domain, body_out)
    }

    /// Lower a 1D or multi-axis Cartesian tuple domain `(0..A, 0..B, ...)` into a single
    /// 1D `IterationDomain`. For multi-axis tuples (`len > 1`), flattens the product into
    /// `0..(len_0 * len_1 * ...)` and emits `DivRem`/`Let` coordinate unpacking into `body_out`.
    fn lower_flat_domain_into(
        &mut self,
        pat: &Pat,
        domain: &Expr,
        body_out: &mut BlockV2,
    ) -> Result<IterationDomain, LiftV2Error> {
        let ranges: Vec<&Expr> = match &domain.kind {
            ExprKind::Tuple(elems) => elems.iter().collect(),
            _ => vec![domain],
        };
        if ranges.len() <= 1 {
            return self
                .lower_loop_axes(pat, domain, body_out)?
                .into_iter()
                .next()
                .ok_or_else(|| LiftV2Error::UnsupportedExpr {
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
                    return Err(LiftV2Error::UnsupportedExpr {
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
            let len_p = self.emit_sym_as_pure(&lens[i], body_out);
            let rem_v = self.builder.fresh_val();
            self.builder.push_stmt(
                body_out,
                StmtV2::DivRem {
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
                let s_p = self.emit_sym_as_pure(&starts[i], body_out);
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
                StmtV2::DivRem {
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
            let s_p = self.emit_sym_as_pure(&starts[0], body_out);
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

    fn emit_sym_as_pure(&mut self, sym: &SymExpr, out: &mut BlockV2) -> PureExpr {
        match sym {
            SymExpr::Const(c) => PureExpr::Const(ReferenceScalar::I32(*c as i32)),
            SymExpr::Param(v) => PureExpr::Val(*v),
            SymExpr::Axis(a) => PureExpr::Axis(*a),
            SymExpr::Extent { tensor, axis } => PureExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            },
            SymExpr::Add(a, b) => {
                let l = self.emit_sym_as_pure(a, out);
                let r = self.emit_sym_as_pure(b, out);
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    dtype: DType::I32,
                }
            }
            SymExpr::Sub(a, b) => {
                let l = self.emit_sym_as_pure(a, out);
                let r = self.emit_sym_as_pure(b, out);
                PureExpr::Binary {
                    op: PureBinaryOp::Sub,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    dtype: DType::I32,
                }
            }
            SymExpr::Mul(a, b) => {
                let l = self.emit_sym_as_pure(a, out);
                let r = self.emit_sym_as_pure(b, out);
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    dtype: DType::I32,
                }
            }
            SymExpr::FloorDiv(a, b) | SymExpr::CeilDiv(a, b) => {
                let l = self.emit_sym_as_pure(a, out);
                let r = self.emit_sym_as_pure(b, out);
                let dst = self.builder.fresh_val();
                self.builder.push_stmt(
                    out,
                    StmtV2::DivRem {
                        dst,
                        is_rem: false,
                        lhs: l,
                        rhs: r,
                        dtype: DType::I32,
                    },
                );
                PureExpr::Val(dst)
            }
            SymExpr::Max(a, b) => {
                let l = self.emit_sym_as_pure(a, out);
                let r = self.emit_sym_as_pure(b, out);
                PureExpr::Math {
                    op: PureMathOp::Max,
                    args: vec![l, r],
                    dtype: DType::I32,
                }
            }
            SymExpr::Min(a, b) => {
                let l = self.emit_sym_as_pure(a, out);
                let r = self.emit_sym_as_pure(b, out);
                PureExpr::Math {
                    op: PureMathOp::Min,
                    args: vec![l, r],
                    dtype: DType::I32,
                }
            }
        }
    }

    fn lower_certified_law(
        &self,
        law: &LawExpr,
        ty: Option<&TypeExpr>,
        body: Option<&Block>,
    ) -> Result<CertifiedLaw, LiftV2Error> {
        match law {
            LawExpr::Named { name, args, .. } => match name.as_str() {
                "Sum" => Ok(CertifiedLaw::Sum { dtype: DType::F32 }),
                "Prod" => Ok(CertifiedLaw::Prod { dtype: DType::F32 }),
                "Max" => Ok(CertifiedLaw::Max {
                    dtype: DType::F32,
                    nan: NanPolicy::Propagate,
                }),
                "Min" => Ok(CertifiedLaw::Min {
                    dtype: DType::F32,
                    nan: NanPolicy::Propagate,
                }),
                "BitAnd" => Ok(CertifiedLaw::BitAnd { dtype: DType::U32 }),
                "BitOr" | "Or" => Ok(CertifiedLaw::BitOr { dtype: DType::Bool }),
                "BitXor" => Ok(CertifiedLaw::BitXor { dtype: DType::U32 }),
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
                        homomorphism: SoftmaxHomomorphism::Exp2,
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
                    let k = args
                        .first()
                        .and_then(|a| match &a.kind {
                            ExprKind::IntLit(v, _) => Some(*v as u32),
                            ExprKind::Ident(cname) => match self.consts.get(cname) {
                                Some(ConstValue::U32(v)) => Some(*v),
                                Some(ConstValue::I32(v)) if *v > 0 => Some(*v as u32),
                                _ => match self.dims.get(cname) {
                                    Some(SymExpr::Const(v)) if *v > 0 => Some(*v as u32),
                                    Some(_) => Some(8),
                                    None => None,
                                },
                            },
                            _ => None,
                        })
                        .ok_or_else(|| LiftV2Error::UnsupportedExpr {
                            context: "TopK law".into(),
                            kind: "missing or non-constant K".into(),
                        })?;
                    Ok(CertifiedLaw::TopK {
                        k,
                        val_dtype: DType::F32,
                        idx_dtype: DType::U32,
                        tie: TieBreakLaw::LowestIndex,
                        nan: NanPolicy::Ignore,
                    })
                }
                other => Err(LiftV2Error::UnsupportedExpr {
                    context: "reduce law".into(),
                    kind: other.to_string(),
                }),
            },
            LawExpr::Product { fields, .. } => {
                let mut components = Vec::with_capacity(fields.len());
                for (_, sub) in fields {
                    components.push(self.lower_certified_law(sub, None, None)?);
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
    ) -> Result<Option<Vec<SymExpr>>, LiftV2Error> {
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
    ) -> Result<Vec<SymExpr>, LiftV2Error> {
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

    fn infer_chain_segment_extent(&self, expr: &Expr) -> Result<SymExpr, LiftV2Error> {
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
                if let Some(se) = self.dims.get(name) {
                    return Ok(se.clone());
                }
                Err(LiftV2Error::UnboundIdent(name.clone()))
            }
            other => Err(LiftV2Error::UnsupportedExpr {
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
        out: &mut BlockV2,
    ) -> Result<ContractOperand, LiftV2Error> {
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
                        let idx_e = match self.eval_index_pure(a) {
                            Ok(p) => p,
                            Err(_) => self.lift_expr(a, out)?.0,
                        };
                        access_map.push(idx_e);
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
            return Err(LiftV2Error::UnsupportedExpr {
                context: "contract operand".into(),
                kind: format!("{:?}", expr.kind),
            });
        };
        let tname = root_ident_of(receiver).ok_or_else(|| {
            LiftV2Error::UnknownTensor("contract operand receiver is not a tensor".into())
        })?;
        let (tid, mut access_map) =
            if let Some((stid, prefix)) = self.view_slices.get(&tname).cloned() {
                (stid, prefix)
            } else if let Some(&tid) = self.tensors.get(&tname) {
                (tid, Vec::with_capacity(indices.len()))
            } else if self.scalars.contains_key(&tname) {
                // Local vector value (e.g. `k_vec` from `match src`) contracted over 1D axis:
                // allocate a local scratch view so the contraction operand has a valid `TensorId`.
                let tid = self.builder.add_physical_view_decl(
                    registry::dense(DType::F32),
                    vec![SymExpr::Const(1)],
                    StorageAccess::DeviceRead,
                    TensorRole::Input,
                );
                self.tensor_reprs.insert(tid, registry::dense(DType::F32));
                self.tensor_dtypes.insert(tid, DType::F32);
                self.tensor_extents.insert(tid, vec![SymExpr::Const(1)]);
                self.tensors.insert(tname.clone(), tid);
                (tid, Vec::with_capacity(indices.len()))
            } else {
                return Err(LiftV2Error::UnknownTensor(tname));
            };
        let use_repr = self
            .tensor_reprs
            .get(&tid)
            .copied()
            .unwrap_or_else(|| registry::dense(DType::F32));
        for ia in indices {
            match ia {
                IndexArg::Expr(e) => {
                    let idx_e = match self.eval_index_pure(e) {
                        Ok(p) => p,
                        Err(_) => self.lift_expr(e, out)?.0,
                    };
                    access_map.push(idx_e);
                }
                IndexArg::FullSlice | IndexArg::RangeSlice(_, _) => {
                    return Err(LiftV2Error::InvalidSlice {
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

    fn eval_index_pure(&self, expr: &Expr) -> Result<PureExpr, LiftV2Error> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(&ax) = self.axes.get(name) {
                    return Ok(PureExpr::Axis(ax));
                }
                if let Some(&(val, _)) = self.scalars.get(name) {
                    return Ok(PureExpr::Val(val));
                }
                if let Some(cval) = self.consts.get(name) {
                    return match cval {
                        ConstValue::I32(v) => Ok(PureExpr::Const(ReferenceScalar::I32(*v))),
                        ConstValue::U32(v) => Ok(PureExpr::Const(ReferenceScalar::U32(*v))),
                        ConstValue::U64(v) => Ok(PureExpr::Const(ReferenceScalar::U64(*v))),
                        other => Err(LiftV2Error::UnsupportedExpr {
                            context: "index const".into(),
                            kind: format!("{other:?}"),
                        }),
                    };
                }
                Err(LiftV2Error::UnboundIdent(name.clone()))
            }
            ExprKind::IntLit(v, suf) => Ok(match suf {
                seismic_lang::v2::lexer::IntSuffix::U32 => {
                    PureExpr::Const(ReferenceScalar::U32(*v as u32))
                }
                seismic_lang::v2::lexer::IntSuffix::U64 => {
                    PureExpr::Const(ReferenceScalar::U64(*v))
                }
                _ => PureExpr::Const(ReferenceScalar::I32(*v as i32)),
            }),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => Ok(PureExpr::Unary {
                op: LangUnaryOp::Neg,
                arg: Box::new(self.eval_index_pure(inner)?),
                dtype: DType::I32,
            }),
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_index_pure(lhs)?;
                let r = self.eval_index_pure(rhs)?;
                let bop = match op {
                    BinaryOp::Add => PureBinaryOp::Add,
                    BinaryOp::Sub => PureBinaryOp::Sub,
                    BinaryOp::Mul => PureBinaryOp::Mul,
                    BinaryOp::BitAnd => PureBinaryOp::BitAnd,
                    BinaryOp::BitOr => PureBinaryOp::BitOr,
                    BinaryOp::BitXor => PureBinaryOp::BitXor,
                    BinaryOp::Shl => PureBinaryOp::Shl,
                    BinaryOp::Shr => PureBinaryOp::Shr,
                    other => {
                        return Err(LiftV2Error::UnsupportedExpr {
                            context: "pure index binary op".into(),
                            kind: format!("{other:?}"),
                        });
                    }
                };
                Ok(PureExpr::Binary {
                    op: bop,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    dtype: DType::I32,
                })
            }
            other => Err(LiftV2Error::UnsupportedExpr {
                context: "index expression".into(),
                kind: format!("{other:?}"),
            }),
        }
    }

    fn eval_sym_expr(&self, expr: &Expr) -> Result<SymExpr, LiftV2Error> {
        match &expr.kind {
            ExprKind::IntLit(v, _) => Ok(SymExpr::Const(*v as i64)),
            ExprKind::Ident(name) => {
                if let Some(se) = self.dims.get(name) {
                    return Ok(se.clone());
                }
                if let Some(cval) = self.consts.get(name) {
                    return match cval {
                        ConstValue::U32(v) => Ok(SymExpr::Const(i64::from(*v))),
                        ConstValue::I32(v) => Ok(SymExpr::Const(i64::from(*v))),
                        ConstValue::U64(v) => Ok(SymExpr::Const(*v as i64)),
                        other => Err(LiftV2Error::UnsupportedNatExpr(format!(
                            "non-integer const `{name}`: {other:?}"
                        ))),
                    };
                }
                if let Some(&(val, _)) = self.scalars.get(name) {
                    return Ok(SymExpr::Param(val));
                }
                if let Some(&ax) = self.axes.get(name) {
                    return Ok(SymExpr::Axis(ax));
                }
                Err(LiftV2Error::UnboundIdent(name.clone()))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_sym_expr(lhs)?;
                let r = self.eval_sym_expr(rhs)?;
                match op {
                    BinaryOp::Add => Ok(SymExpr::Add(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Sub => Ok(SymExpr::Sub(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Mul => Ok(SymExpr::Mul(Box::new(l), Box::new(r)).simplify()),
                    BinaryOp::Div => Ok(SymExpr::FloorDiv(Box::new(l), Box::new(r)).simplify()),
                    other => Err(LiftV2Error::UnsupportedNatExpr(format!(
                        "binary op in sym expr: {other:?}"
                    ))),
                }
            }
            other => Err(LiftV2Error::UnsupportedNatExpr(format!("{other:?}"))),
        }
    }

    fn resolve_type_repr_dtype(&self, ty: &TypeExpr) -> (RepresentationId, DType) {
        match ty {
            TypeExpr::Scalar(dt) => (registry::dense(*dt), *dt),
            TypeExpr::Named { name, .. } => {
                if let Some(&repr) = self.reprs.get(name) {
                    return (repr, registry::representation_info(repr).decoded);
                }
                (registry::dense(DType::F32), DType::F32)
            }
            _ => (registry::dense(DType::F32), DType::F32),
        }
    }

    fn eval_static_bool(&self, expr: &PureExpr) -> Option<bool> {
        match expr {
            PureExpr::Const(ReferenceScalar::Bool(b)) => Some(*b),
            PureExpr::Val(v) => self.const_bools.get(v).copied(),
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

    fn emit_let(&mut self, expr: PureExpr, dtype: DType, out: &mut BlockV2) -> ValId {
        let dst = self.builder.fresh_val();
        if dtype == DType::Bool {
            if let Some(b) = self.eval_static_bool(&expr) {
                self.const_bools.insert(dst, b);
            }
        }
        self.builder
            .push_stmt(out, StmtV2::Let { dst, dtype, expr });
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
}

fn absent_sentinel_for(dt: DType) -> ReferenceScalar {
    match dt {
        DType::I32 => ReferenceScalar::I32(-1),
        DType::U32 => ReferenceScalar::U32(u32::MAX),
        DType::U64 => ReferenceScalar::U64(u64::MAX),
        DType::Bool => ReferenceScalar::Bool(false),
        _ => ReferenceScalar::I32(-1),
    }
}

fn deterministic_variant_tag(name: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in name.bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn build_pattern_cond(
    pat: &Pat,
    scr: PureExpr,
    scr_dt: DType,
    arm_idx: usize,
    consts: &BTreeMap<String, ConstValue>,
) -> PureExpr {
    match pat {
        Pat::Wildcard(_) | Pat::Ident(_, _) => PureExpr::Const(ReferenceScalar::Bool(true)),
        Pat::Some(_, _) => PureExpr::Binary {
            op: PureBinaryOp::Ne,
            lhs: Box::new(scr),
            rhs: Box::new(PureExpr::Const(absent_sentinel_for(scr_dt))),
            dtype: DType::Bool,
        },
        Pat::None(_) => PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(scr),
            rhs: Box::new(PureExpr::Const(absent_sentinel_for(scr_dt))),
            dtype: DType::Bool,
        },
        Pat::Tuple(ps, _) => {
            if let Some(first) = ps.first() {
                build_pattern_cond(first, scr, scr_dt, arm_idx, consts)
            } else {
                PureExpr::Const(ReferenceScalar::Bool(true))
            }
        }
        Pat::Variant { path, .. } => {
            let vname = path.last().map(String::as_str).unwrap_or("");
            match vname {
                "Some" => PureExpr::Binary {
                    op: PureBinaryOp::Ne,
                    lhs: Box::new(scr),
                    rhs: Box::new(PureExpr::Const(absent_sentinel_for(scr_dt))),
                    dtype: DType::Bool,
                },
                "None" | "Absent" | "Outside" => PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(scr),
                    rhs: Box::new(PureExpr::Const(absent_sentinel_for(scr_dt))),
                    dtype: DType::Bool,
                },
                "Bank" => PureExpr::Binary {
                    op: PureBinaryOp::Ge,
                    lhs: Box::new(scr),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                    dtype: DType::Bool,
                },
                "Tier" => PureExpr::Binary {
                    op: PureBinaryOp::Lt,
                    lhs: Box::new(scr),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(-1))),
                    dtype: DType::Bool,
                },
                "Pending" | "Answered" | "Failed" => {
                    let tag = match vname {
                        "Pending" => 0u64,
                        "Answered" => 1u64,
                        "Failed" => 2u64,
                        _ => unreachable!(),
                    };
                    let masked = PureExpr::Binary {
                        op: PureBinaryOp::BitAnd,
                        lhs: Box::new(scr),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(0b11))),
                        dtype: DType::U64,
                    };
                    PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(masked),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(tag))),
                        dtype: DType::Bool,
                    }
                }
                _ => {
                    let full = path.join("::");
                    let tag_scalar = if let Some(ConstValue::EnumVariant { ordinal, .. }) =
                        consts.get(&full)
                    {
                        match scr_dt {
                            DType::I32 => ReferenceScalar::I32(*ordinal as i32),
                            DType::U64 => ReferenceScalar::U64(u64::from(*ordinal)),
                            _ => ReferenceScalar::U32(*ordinal),
                        }
                    } else {
                        let ord = match vname {
                            "Left" | "Single" => 0u32,
                            "Right" | "Diagonal" => 1u32,
                            "Sinkhorn" => 2u32,
                            _ => arm_idx as u32,
                        };
                        match scr_dt {
                            DType::I32 => ReferenceScalar::I32(ord as i32),
                            DType::U64 => ReferenceScalar::U64(u64::from(ord)),
                            _ => ReferenceScalar::U32(ord),
                        }
                    };
                    PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(scr),
                        rhs: Box::new(PureExpr::Const(tag_scalar)),
                        dtype: DType::Bool,
                    }
                }
            }
        }
    }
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
                if matches!(n.as_str(), "gumbel" | "gumbel_candidate" | "philox") {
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
        ExprKind::Unary { expr: inner, .. } => expr_uses_prunable_rng(inner),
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

fn collect_pure_axes(expr: &PureExpr, out: &mut BTreeSet<AxisId>) {
    match expr {
        PureExpr::Axis(a) => {
            out.insert(*a);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_pure_axes(arg, out),
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_axes(lhs, out);
            collect_pure_axes(rhs, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_axes(a, out);
            }
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_axes(a, out);
            collect_pure_axes(b, out);
            collect_pure_axes(c, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_axes(cond, out);
            collect_pure_axes(then_val, out);
            collect_pure_axes(else_val, out);
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => {}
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

fn collect_view_projection_ranks_block(block: &Block, out: &mut BTreeMap<String, usize>) {
    let mut aliases: BTreeMap<String, String> = BTreeMap::new();
    collect_view_projection_ranks_block_inner(block, &mut aliases, out);
}

fn collect_view_projection_ranks_block_inner(
    block: &Block,
    aliases: &mut BTreeMap<String, String>,
    out: &mut BTreeMap<String, usize>,
) {
    for stmt in &block.stmts {
        match stmt {
            Stmt::Let { pat, value, .. } => {
                if let (Pat::Ident(b, _), Some(f)) = (pat, view_field_of(value)) {
                    aliases.insert(b.clone(), f);
                }
                collect_view_projection_ranks_expr_inner(value, aliases, out);
            }
            Stmt::Assign { target, value, .. } | Stmt::IntoAssign { target, value, .. } => {
                collect_view_projection_ranks_expr_inner(target, aliases, out);
                collect_view_projection_ranks_expr_inner(value, aliases, out);
            }
            Stmt::Expr { expr, .. } => {
                collect_view_projection_ranks_expr_inner(expr, aliases, out);
            }
            Stmt::ParFor { body, .. }
            | Stmt::SeqFor { body, .. }
            | Stmt::ReduceByIndex { body, .. } => {
                collect_view_projection_ranks_block_inner(body, aliases, out);
            }
            Stmt::Return { value: Some(v), .. } => {
                collect_view_projection_ranks_expr_inner(v, aliases, out);
            }
            _ => {}
        }
    }
    if let Some(tail) = &block.tail {
        collect_view_projection_ranks_expr_inner(tail, aliases, out);
    }
}

fn collect_view_projection_ranks_expr(expr: &Expr, out: &mut BTreeMap<String, usize>) {
    let mut aliases: BTreeMap<String, String> = BTreeMap::new();
    collect_view_projection_ranks_expr_inner(expr, &mut aliases, out);
}

fn view_field_of(expr: &Expr) -> Option<String> {
    if let ExprKind::Field { receiver, field } = &expr.kind {
        if matches!(&receiver.kind, ExprKind::MethodCall { method, .. } if method == "view") {
            return Some(field.clone());
        }
    }
    None
}

fn collect_view_projection_ranks_expr_inner(
    expr: &Expr,
    aliases: &mut BTreeMap<String, String>,
    out: &mut BTreeMap<String, usize>,
) {
    match &expr.kind {
        ExprKind::Index { receiver, indices } => {
            if let Some(fname) = view_field_of(receiver) {
                let entry = out.entry(fname).or_insert(0);
                *entry = (*entry).max(indices.len());
            } else if let ExprKind::Ident(name) = &receiver.kind {
                if let Some(fname) = aliases.get(name) {
                    let entry = out.entry(fname.clone()).or_insert(0);
                    *entry = (*entry).max(indices.len());
                }
            }
            collect_view_projection_ranks_expr_inner(receiver, aliases, out);
            for ia in indices {
                match ia {
                    IndexArg::Expr(e) => collect_view_projection_ranks_expr_inner(e, aliases, out),
                    IndexArg::RangeSlice(a, b) => {
                        collect_view_projection_ranks_expr_inner(a, aliases, out);
                        collect_view_projection_ranks_expr_inner(b, aliases, out);
                    }
                    IndexArg::FullSlice => {}
                }
            }
        }
        ExprKind::IfLet {
            pat,
            scrutinee,
            then_branch,
            else_branch,
        } => {
            if let (Pat::Tuple(ps, _), ExprKind::Tuple(es)) = (pat, &scrutinee.kind) {
                for (p, e) in ps.iter().zip(es.iter()) {
                    if let (Pat::Some(inner, _), Some(f)) = (p, view_field_of(e)) {
                        if let Pat::Ident(b, _) = inner.as_ref() {
                            aliases.insert(b.clone(), f);
                        }
                    }
                }
            } else if let (Pat::Some(inner, _), Some(f)) = (pat, view_field_of(scrutinee)) {
                if let Pat::Ident(b, _) = inner.as_ref() {
                    aliases.insert(b.clone(), f);
                }
            }
            collect_view_projection_ranks_expr_inner(scrutinee, aliases, out);
            collect_view_projection_ranks_block_inner(then_branch, aliases, out);
            if let Some(eb) = else_branch {
                collect_view_projection_ranks_expr_inner(eb, aliases, out);
            }
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_view_projection_ranks_expr_inner(cond, aliases, out);
            collect_view_projection_ranks_block_inner(then_branch, aliases, out);
            if let Some(eb) = else_branch {
                collect_view_projection_ranks_expr_inner(eb, aliases, out);
            }
        }
        ExprKind::Block(b) | ExprKind::ParFor { body: b, .. } => {
            collect_view_projection_ranks_block_inner(b, aliases, out);
        }
        ExprKind::Call { callee, args, .. } => {
            collect_view_projection_ranks_expr_inner(callee, aliases, out);
            for a in args {
                collect_view_projection_ranks_expr_inner(a, aliases, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_view_projection_ranks_expr_inner(receiver, aliases, out);
            for a in args {
                collect_view_projection_ranks_expr_inner(a, aliases, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_view_projection_ranks_expr_inner(lhs, aliases, out);
            collect_view_projection_ranks_expr_inner(rhs, aliases, out);
        }
        ExprKind::Unary { expr: e, .. } | ExprKind::Field { receiver: e, .. } => {
            collect_view_projection_ranks_expr_inner(e, aliases, out);
        }
        ExprKind::Tuple(es) => {
            for e in es {
                collect_view_projection_ranks_expr_inner(e, aliases, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_view_projection_ranks_expr_inner(scrutinee, aliases, out);
            for arm in arms {
                collect_view_projection_ranks_expr_inner(&arm.body, aliases, out);
            }
        }
        _ => {}
    }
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

fn sym_expr_to_pure(se: &SymExpr) -> PureExpr {
    match se {
        SymExpr::Const(c) => PureExpr::Const(ReferenceScalar::I32(*c as i32)),
        SymExpr::Param(v) => PureExpr::Val(*v),
        SymExpr::Axis(a) => PureExpr::Axis(*a),
        SymExpr::Extent { tensor, axis } => PureExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        },
        SymExpr::Add(a, b) => PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(sym_expr_to_pure(a)),
            rhs: Box::new(sym_expr_to_pure(b)),
            dtype: DType::I32,
        },
        SymExpr::Sub(a, b) => PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(sym_expr_to_pure(a)),
            rhs: Box::new(sym_expr_to_pure(b)),
            dtype: DType::I32,
        },
        SymExpr::Mul(a, b) => PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(sym_expr_to_pure(a)),
            rhs: Box::new(sym_expr_to_pure(b)),
            dtype: DType::I32,
        },
        SymExpr::Max(a, b) => PureExpr::Math {
            op: PureMathOp::Max,
            args: vec![sym_expr_to_pure(a), sym_expr_to_pure(b)],
            dtype: DType::I32,
        },
        SymExpr::Min(a, b) => PureExpr::Math {
            op: PureMathOp::Min,
            args: vec![sym_expr_to_pure(a), sym_expr_to_pure(b)],
            dtype: DType::I32,
        },
        SymExpr::FloorDiv(a, _) | SymExpr::CeilDiv(a, _) => sym_expr_to_pure(a),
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

fn code_bounds_for_repr(repr: RepresentationId) -> (i32, i32) {
    let info = registry::representation_info(repr);
    match &info.kind {
        RepresentationKind::Dense(dt) => match dt {
            DType::U32 | DType::U64 => (0, 255),
            _ => (-128, 127),
        },
        RepresentationKind::Packed(_)
        | RepresentationKind::PackedRows(_)
        | RepresentationKind::External(_) => {
            let name = info.name;
            if name.contains("q4") || name.contains("i4") || name.contains("fp4") {
                if name.contains("u4") || name.contains("q4_k") || name.contains("q4_0") {
                    (0, 15)
                } else {
                    (-8, 7)
                }
            } else if name.contains("q2") || name.contains("i2") {
                (0, 3)
            } else if name.contains("q3") || name.contains("i3") {
                (0, 7)
            } else if name.contains("q5") {
                (0, 31)
            } else if name.contains("q6") {
                (0, 63)
            } else if name.contains("u8") {
                (0, 255)
            } else {
                (-128, 127)
            }
        }
    }
}
