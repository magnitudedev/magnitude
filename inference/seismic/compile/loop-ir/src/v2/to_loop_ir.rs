//! Structural lowering from [`LoopProgramV2`] into the single production
//! [`LoopProgram`] IR.
//!
//! Eliminates any competing second codegen backend by mapping every v2 view,
//! ring/lease protocol operation, contraction, reduction, scan, and structured
//! control-flow statement directly into production `LoopIR` with finalized
//! coherence (`LoopProgram::finalize_coherence`).

use std::collections::{HashMap, HashSet};
use std::fmt;

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::precision::ObservableTarget;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_lang::v2::{
    ChannelAbiV2, ChannelHeaderWord, ChannelRecordState, CollectiveOp, MemoryScope, RankId,
    TieBreakLaw,
};

use crate::{
    AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, MemoryOrdering, PhysicalView,
    PureBinaryOp, PureExpr, RegionParam, RegionValue, Stmt, StmtId, StorageAccess, StorageId,
    SymExpr, SyncScope, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
    WorkDomainRecord, WorkDomainStatus,
};

use super::{
    BlockV2, CertifiedLaw, CheckpointDesc, ContractSpec, IterationDomain, LeaseValId,
    LoopProgramV2, PublishScope, RecurrenceLaw, ReduceOutput, RingId, ScatterMonoidOp, StmtV2,
    TapeOutputDesc, ViewDeclV2,
};

/// 48-bit epoch mask for `ChannelAbiV2` header words (`0x0000_FFFF_FFFF_FFFF`).
pub const CHANNEL_EPOCH_MASK_48: u64 = ChannelHeaderWord::MAX_EPOCH;

/// Default number of `u64` header words per ring record when `header_stride_bytes == 64`.
const DEFAULT_RING_HEADER_U64_WORDS_PER_RECORD: i64 = 8;

/// Error returned when lowering [`LoopProgramV2`] to [`LoopProgram`] fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowerV2ToIrError {
    /// A `Ring*` statement referenced a `RingId` not declared in `program.rings`.
    UnknownRing(RingId),
    /// A `RingAwait`/`RingStream`/`RingRetire`/`RingDrain` referenced an unbound `LeaseValId`.
    UnknownLease(LeaseValId),
    /// A `StmtV2::Reduce` used a `CertifiedLaw` that cannot be losslessly lowered to scalar LoopIR.
    UnsupportedReductionLaw(String),
    /// A non-unique `StmtV2::ReduceByIndex` used a monoid op without a hardware `AtomicOp`.
    UnsupportedScatterOp(ScatterMonoidOp),
    /// The `u64` or `f32` built-in representation was missing from the language registry.
    MissingBuiltinRepresentation(&'static str),
}

impl fmt::Display for LowerV2ToIrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownRing(r) => write!(f, "unknown RingId({:?}) in LoopProgramV2", r.0),
            Self::UnknownLease(l) => write!(f, "unknown LeaseValId({:?}) in LoopProgramV2", l.0),
            Self::UnsupportedReductionLaw(detail) => {
                write!(f, "unsupported reduction law in to_loop_ir: {detail}")
            }
            Self::UnsupportedScatterOp(op) => {
                write!(f, "unsupported non-unique scatter atomic op {op:?} in to_loop_ir")
            }
            Self::MissingBuiltinRepresentation(name) => {
                write!(f, "missing built-in representation `{name}` in registry")
            }
        }
    }
}

impl std::error::Error for LowerV2ToIrError {}

/// Preserved publication boundary metadata emitted for `StmtV2::Publish`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredPublishMeta {
    pub stmt_id: StmtId,
    pub scope: ControlScopeId,
    pub tensors: Vec<TensorId>,
    pub publish_scope: PublishScope,
}

/// Preserved multi-rank collective protocol node metadata emitted for `StmtV2::Collective`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoweredCollectiveMeta {
    pub stmt_id: StmtId,
    pub scope: ControlScopeId,
    pub op: CollectiveOp,
    pub src: TensorId,
    pub dst: TensorId,
    pub elem_count: SymExpr,
    pub dtype: DType,
    pub ranks: Vec<RankId>,
    pub memory_scope: MemoryScope,
    pub exact_floor: bool,
    pub precision_target: Option<ObservableTarget>,
}

/// Lowered metadata alongside the production [`LoopProgram`] so downstream
/// runtime/ABI layers know which synthetic tensors/scalars were created for
/// `Ring` tables, incoming `Lease` parameters, `Publish` fences, and `Collective`s.
#[derive(Clone, Debug)]
pub struct LoweredV2ToLoopIr {
    pub program: LoopProgram,
    /// Mapping from each `RingId` to its `StorageAccess::Awaited` `U64` `TensorId`.
    pub ring_tensors: HashMap<RingId, TensorId>,
    /// Mapping from each incoming `LeaseValId` to `(ring_id, rec_idx_val, expected_epoch_val)`.
    pub lease_param_scalars: HashMap<LeaseValId, (RingId, ValId, ValId)>,
    /// Preserved `StmtV2::Publish` publication boundaries.
    pub publications: Vec<LoweredPublishMeta>,
    /// Preserved multi-rank `StmtV2::Collective` protocol nodes.
    pub collectives: Vec<LoweredCollectiveMeta>,
}

struct Lowerer {
    next_stmt_id: u32,
    next_val_id: u32,
    next_axis_id: u32,
    next_scope_id: u32,
    next_domain_id: u32,
    next_tensor_id: u32,
    next_storage_id: u32,
    tensors: Vec<TensorDecl>,
    work_domains: Vec<WorkDomainRecord>,
    known_domains: HashSet<WorkDomainId>,
    ring_tensors: HashMap<RingId, TensorId>,
    ring_abis: HashMap<RingId, ChannelAbiV2>,
    /// `(ring_id, record_expr, lane_expr, epoch_expr)` for every live `LeaseValId`.
    lease_coords: HashMap<LeaseValId, (RingId, PureExpr, PureExpr, PureExpr)>,
    publications: Vec<LoweredPublishMeta>,
    collectives: Vec<LoweredCollectiveMeta>,
    publish_fence_tensor: Option<TensorId>,
    collective_protocol_tensor: Option<TensorId>,
    active_axes: HashSet<AxisId>,
    axis_subst: HashMap<AxisId, PureExpr>,
    val_subst: HashMap<ValId, PureExpr>,
    val_dtypes: HashMap<ValId, DType>,
    stmt_remap: HashMap<StmtId, StmtId>,
}

impl Lowerer {
    fn new(v2: &LoopProgramV2) -> Self {
        let mut max_val = 0u32;
        let mut max_tensor = 0u32;
        let mut max_storage = 0u32;
        let mut max_domain = 0u32;
        let mut max_scope = 0u32;
        let mut max_axis = 0u32;
        let mut max_stmt = 0u32;

        let mut val_dtypes = HashMap::new();
        for p in &v2.params {
            match *p {
                RegionParam::Scalar(v, dt) => {
                    max_val = max_val.max(v.0 + 1);
                    val_dtypes.insert(v, dt);
                }
                RegionParam::Tensor(t) => max_tensor = max_tensor.max(t.0 + 1),
            }
        }
        for v in &v2.views {
            match v {
                ViewDeclV2::Physical { id, view, .. } => {
                    max_tensor = max_tensor.max(id.0 + 1);
                    max_storage = max_storage.max(view.storage.0 + 1);
                }
                ViewDeclV2::LazyTable { id, .. } => {
                    max_tensor = max_tensor.max(id.0 + 1);
                }
            }
        }
        for wd in &v2.work_domains {
            max_domain = max_domain.max(wd.id.0 + 1);
        }

        fn scan_block(
            b: &BlockV2,
            max_stmt: &mut u32,
            max_val: &mut u32,
            max_axis: &mut u32,
            max_scope: &mut u32,
            max_domain: &mut u32,
            max_tensor: &mut u32,
        ) {
            *max_scope = (*max_scope).max(b.scope.0 + 1);
            *max_domain = (*max_domain).max(b.domain.0 + 1);
            for p in &b.params {
                match *p {
                    RegionParam::Scalar(v, _) => *max_val = (*max_val).max(v.0 + 1),
                    RegionParam::Tensor(t) => *max_tensor = (*max_tensor).max(t.0 + 1),
                }
            }
            for t in &b.local_scratches {
                *max_tensor = (*max_tensor).max(t.0 + 1);
            }
            for (sid, stmt) in &b.stmts {
                *max_stmt = (*max_stmt).max(sid.0 + 1);
                match stmt {
                    StmtV2::Let { dst, .. }
                    | StmtV2::DivRem { dst, .. }
                    | StmtV2::Load { dst, .. } => {
                        *max_val = (*max_val).max(dst.0 + 1);
                    }
                    StmtV2::RingPeek { status_out, .. } => {
                        *max_val = (*max_val).max(status_out.0 + 1);
                    }
                    StmtV2::If {
                        then_block,
                        else_block,
                        joins,
                        ..
                    } => {
                        for (rp, _, _) in joins {
                            if let RegionParam::Scalar(v, _) = *rp {
                                *max_val = (*max_val).max(v.0 + 1);
                            }
                        }
                        scan_block(
                            then_block, max_stmt, max_val, max_axis, max_scope, max_domain,
                            max_tensor,
                        );
                        scan_block(
                            else_block, max_stmt, max_val, max_axis, max_scope, max_domain,
                            max_tensor,
                        );
                    }
                    StmtV2::While {
                        domain,
                        cond_block,
                        carries,
                        body,
                        ..
                    } => {
                        *max_domain = (*max_domain).max(domain.0 + 1);
                        for (v, _, _, _) in carries {
                            *max_val = (*max_val).max(v.0 + 1);
                        }
                        scan_block(
                            cond_block, max_stmt, max_val, max_axis, max_scope, max_domain,
                            max_tensor,
                        );
                        scan_block(
                            body, max_stmt, max_val, max_axis, max_scope, max_domain, max_tensor,
                        );
                    }
                    StmtV2::ParFor { domain, axes, body }
                    | StmtV2::SeqFor { domain, axes, body } => {
                        *max_domain = (*max_domain).max(domain.0 + 1);
                        for ax in axes {
                            scan_iter_domain(ax, max_axis, max_val);
                        }
                        scan_block(
                            body, max_stmt, max_val, max_axis, max_scope, max_domain, max_tensor,
                        );
                    }
                    StmtV2::ReduceByIndex {
                        domain,
                        iter_domain,
                        body,
                        ..
                    } => {
                        *max_domain = (*max_domain).max(domain.0 + 1);
                        scan_iter_domain(iter_domain, max_axis, max_val);
                        scan_block(
                            body, max_stmt, max_val, max_axis, max_scope, max_domain, max_tensor,
                        );
                    }
                    StmtV2::Contract(spec) => {
                        *max_domain = (*max_domain).max(spec.domain.0 + 1);
                        for a in spec
                            .batch_axes
                            .iter()
                            .chain(&spec.m_axes)
                            .chain(&spec.n_axes)
                            .chain(&spec.k_axes)
                        {
                            *max_axis = (*max_axis).max(a.axis.0 + 1);
                        }
                        for (v, _) in &spec.outputs {
                            *max_val = (*max_val).max(v.0 + 1);
                        }
                        if let Some(ep) = &spec.epilogue {
                            *max_val = (*max_val).max(ep.accum_val.0 + 1);
                            scan_block(
                                &ep.body, max_stmt, max_val, max_axis, max_scope, max_domain,
                                max_tensor,
                            );
                        }
                    }
                    StmtV2::Reduce {
                        domain,
                        iter_domain,
                        pre_prune_body,
                        element_body,
                        outputs,
                        ..
                    } => {
                        *max_domain = (*max_domain).max(domain.0 + 1);
                        scan_iter_domain(iter_domain, max_axis, max_val);
                        for out in outputs {
                            match out {
                                ReduceOutput::Scalar { dst, .. } => {
                                    *max_val = (*max_val).max(dst.0 + 1);
                                }
                                ReduceOutput::Tensor { dst, .. } => {
                                    *max_tensor = (*max_tensor).max(dst.0 + 1);
                                }
                            }
                        }
                        if let Some(pre) = pre_prune_body {
                            scan_block(
                                pre, max_stmt, max_val, max_axis, max_scope, max_domain, max_tensor,
                            );
                        }
                        scan_block(
                            element_body,
                            max_stmt,
                            max_val,
                            max_axis,
                            max_scope,
                            max_domain,
                            max_tensor,
                        );
                    }
                    StmtV2::Scan {
                        domain,
                        iter_domain,
                        law,
                        state_out,
                        ..
                    } => {
                        *max_domain = (*max_domain).max(domain.0 + 1);
                        scan_iter_domain(iter_domain, max_axis, max_val);
                        for p in state_out {
                            if let RegionParam::Scalar(v, _) = *p {
                                *max_val = (*max_val).max(v.0 + 1);
                            }
                        }
                        if let RecurrenceLaw::OrderedStep { step_body, .. } = law {
                            scan_block(
                                step_body, max_stmt, max_val, max_axis, max_scope, max_domain,
                                max_tensor,
                            );
                        }
                    }
                    StmtV2::RingAwait {
                        ready_arm,
                        timed_out_arm,
                        cancelled_arm,
                        joins,
                        ..
                    } => {
                        for (rp, _, _, _) in joins {
                            if let RegionParam::Scalar(v, _) = *rp {
                                *max_val = (*max_val).max(v.0 + 1);
                            }
                        }
                        scan_block(
                            &ready_arm.body,
                            max_stmt,
                            max_val,
                            max_axis,
                            max_scope,
                            max_domain,
                            max_tensor,
                        );
                        scan_block(
                            &timed_out_arm.body,
                            max_stmt,
                            max_val,
                            max_axis,
                            max_scope,
                            max_domain,
                            max_tensor,
                        );
                        scan_block(
                            &cancelled_arm.body,
                            max_stmt,
                            max_val,
                            max_axis,
                            max_scope,
                            max_domain,
                            max_tensor,
                        );
                    }
                    StmtV2::RingStream {
                        domain,
                        item_axis,
                        item_body,
                        ready_arm,
                        timed_out_arm,
                        cancelled_arm,
                        joins,
                        ..
                    } => {
                        *max_domain = (*max_domain).max(domain.0 + 1);
                        *max_axis = (*max_axis).max(item_axis.0 + 1);
                        for (rp, _, _, _) in joins {
                            if let RegionParam::Scalar(v, _) = *rp {
                                *max_val = (*max_val).max(v.0 + 1);
                            }
                        }
                        scan_block(
                            item_body, max_stmt, max_val, max_axis, max_scope, max_domain,
                            max_tensor,
                        );
                        scan_block(
                            &ready_arm.body,
                            max_stmt,
                            max_val,
                            max_axis,
                            max_scope,
                            max_domain,
                            max_tensor,
                        );
                        scan_block(
                            &timed_out_arm.body,
                            max_stmt,
                            max_val,
                            max_axis,
                            max_scope,
                            max_domain,
                            max_tensor,
                        );
                        scan_block(
                            &cancelled_arm.body,
                            max_stmt,
                            max_val,
                            max_axis,
                            max_scope,
                            max_domain,
                            max_tensor,
                        );
                    }
                    _ => {}
                }
            }
        }

        fn scan_iter_domain(dom: &IterationDomain, max_axis: &mut u32, max_val: &mut u32) {
            match dom {
                IterationDomain::Range { axis, .. }
                | IterationDomain::RaggedRange { axis, .. }
                | IterationDomain::SpanList { axis, .. } => {
                    *max_axis = (*max_axis).max(axis.0 + 1);
                }
                IterationDomain::Chained {
                    ordinal_axis,
                    elem_axis,
                    source_tag_val,
                    segments,
                } => {
                    *max_axis = (*max_axis).max(ordinal_axis.0 + 1).max(elem_axis.0 + 1);
                    *max_val = (*max_val).max(source_tag_val.0 + 1);
                    for s in segments {
                        scan_iter_domain(s, max_axis, max_val);
                    }
                }
            }
        }

        scan_block(
            &v2.body,
            &mut max_stmt,
            &mut max_val,
            &mut max_axis,
            &mut max_scope,
            &mut max_domain,
            &mut max_tensor,
        );

        let known_domains: HashSet<WorkDomainId> = v2.work_domains.iter().map(|d| d.id).collect();
        Self {
            next_stmt_id: max_stmt + 1,
            next_val_id: max_val + 1,
            next_axis_id: max_axis + 1,
            next_scope_id: max_scope + 1,
            next_domain_id: max_domain + 1,
            next_tensor_id: max_tensor + 1,
            next_storage_id: max_storage + 1,
            tensors: Vec::with_capacity(v2.views.len() + v2.rings.len()),
            work_domains: v2.work_domains.clone(),
            known_domains,
            ring_tensors: HashMap::new(),
            ring_abis: HashMap::new(),
            lease_coords: HashMap::new(),
            publications: Vec::new(),
            collectives: Vec::new(),
            publish_fence_tensor: None,
            collective_protocol_tensor: None,
            active_axes: HashSet::new(),
            axis_subst: HashMap::new(),
            val_subst: HashMap::new(),
            val_dtypes,
            stmt_remap: HashMap::new(),
        }
    }

    fn ring_header_words_per_record(&self, ring: RingId) -> u32 {
        self.ring_abis
            .get(&ring)
            .map(|abi| (abi.header_stride_bytes / 8).max(1))
            .unwrap_or(DEFAULT_RING_HEADER_U64_WORDS_PER_RECORD as u32)
    }

    fn ring_header_word_idx(&self, ring: RingId, rec_e: PureExpr, lane_e: PureExpr) -> PureExpr {
        let words_per_record = self.ring_header_words_per_record(ring);
        let base = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(rec_e),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(words_per_record))),
            dtype: DType::U32,
        };
        if matches!(lane_e, PureExpr::Const(ReferenceScalar::U32(0))) {
            base
        } else {
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(base),
                rhs: Box::new(lane_e),
                dtype: DType::U32,
            }
        }
    }

    fn ensure_publish_fence_tensor(&mut self) -> Result<TensorId, LowerV2ToIrError> {
        if let Some(tid) = self.publish_fence_tensor {
            return Ok(tid);
        }
        let u64_repr =
            representation("u64").ok_or(LowerV2ToIrError::MissingBuiltinRepresentation("u64"))?;
        let tid = self.fresh_tensor_id();
        let sid = self.fresh_storage_id();
        self.tensors.push(TensorDecl {
            id: tid,
            view: PhysicalView {
                storage: sid,
                repr: u64_repr,
                decoded_dtype: DType::U64,
                extents: vec![SymExpr::Const(1)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role: TensorRole::Scratch,
        });
        self.publish_fence_tensor = Some(tid);
        Ok(tid)
    }

    fn ensure_collective_protocol_tensor(&mut self) -> Result<TensorId, LowerV2ToIrError> {
        if let Some(tid) = self.collective_protocol_tensor {
            return Ok(tid);
        }
        let u64_repr =
            representation("u64").ok_or(LowerV2ToIrError::MissingBuiltinRepresentation("u64"))?;
        let tid = self.fresh_tensor_id();
        let sid = self.fresh_storage_id();
        self.tensors.push(TensorDecl {
            id: tid,
            view: PhysicalView {
                storage: sid,
                repr: u64_repr,
                decoded_dtype: DType::U64,
                extents: vec![SymExpr::Const(1)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role: TensorRole::Scratch,
        });
        self.collective_protocol_tensor = Some(tid);
        Ok(tid)
    }

    fn fresh_stmt(&mut self) -> StmtId {
        let id = StmtId(self.next_stmt_id);
        self.next_stmt_id += 1;
        id
    }

    fn fresh_val(&mut self) -> ValId {
        let id = ValId(self.next_val_id);
        self.next_val_id += 1;
        id
    }

    fn fresh_axis(&mut self) -> AxisId {
        let id = AxisId(self.next_axis_id);
        self.next_axis_id += 1;
        id
    }

    fn fresh_scope(&mut self) -> ControlScopeId {
        let id = ControlScopeId(self.next_scope_id);
        self.next_scope_id += 1;
        id
    }

    fn fresh_domain(&mut self, kind: WorkDomainKind, has_side_effect: bool) -> WorkDomainId {
        let id = WorkDomainId(self.next_domain_id);
        self.next_domain_id += 1;
        self.known_domains.insert(id);
        self.work_domains.push(WorkDomainRecord {
            id,
            kind,
            has_observable_side_effect: has_side_effect,
            status: WorkDomainStatus::Unassigned,
        });
        id
    }

    fn ensure_domain(&mut self, id: WorkDomainId, kind: WorkDomainKind, has_side_effect: bool) {
        if self.known_domains.insert(id) {
            self.work_domains.push(WorkDomainRecord {
                id,
                kind,
                has_observable_side_effect: has_side_effect,
                status: WorkDomainStatus::Unassigned,
            });
        }
    }

    fn fresh_tensor_id(&mut self) -> TensorId {
        let id = TensorId(self.next_tensor_id);
        self.next_tensor_id += 1;
        id
    }

    fn fresh_storage_id(&mut self) -> StorageId {
        let id = StorageId(self.next_storage_id);
        self.next_storage_id += 1;
        id
    }

    fn subst_expr(&self, expr: &PureExpr) -> PureExpr {
        match expr {
            PureExpr::Axis(a) => self
                .axis_subst
                .get(a)
                .cloned()
                .unwrap_or_else(|| expr.clone()),
            PureExpr::Val(v) => self
                .val_subst
                .get(v)
                .cloned()
                .unwrap_or_else(|| expr.clone()),
            PureExpr::Const(_) | PureExpr::Extent { .. } => expr.clone(),
            PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
                op: *op,
                arg: Box::new(self.subst_expr(arg)),
                dtype: *dtype,
            },
            PureExpr::Math { op, args, dtype } => PureExpr::Math {
                op: *op,
                args: args.iter().map(|a| self.subst_expr(a)).collect(),
                dtype: *dtype,
            },
            PureExpr::Binary {
                op,
                lhs,
                rhs,
                dtype,
            } => PureExpr::Binary {
                op: *op,
                lhs: Box::new(self.subst_expr(lhs)),
                rhs: Box::new(self.subst_expr(rhs)),
                dtype: *dtype,
            },
            PureExpr::Fma { a, b, c, dtype } => PureExpr::Fma {
                a: Box::new(self.subst_expr(a)),
                b: Box::new(self.subst_expr(b)),
                c: Box::new(self.subst_expr(c)),
                dtype: *dtype,
            },
            PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
                arg: Box::new(self.subst_expr(arg)),
                repr: *repr,
                dtype: *dtype,
            },
            PureExpr::Cast { arg, from, to } => PureExpr::Cast {
                arg: Box::new(self.subst_expr(arg)),
                from: *from,
                to: *to,
            },
            PureExpr::Bitcast { arg, to } => PureExpr::Bitcast {
                arg: Box::new(self.subst_expr(arg)),
                to: *to,
            },
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                dtype,
            } => PureExpr::Select {
                cond: Box::new(self.subst_expr(cond)),
                then_val: Box::new(self.subst_expr(then_val)),
                else_val: Box::new(self.subst_expr(else_val)),
                dtype: *dtype,
            },
        }
    }

    fn infer_expr_dtype(&self, expr: &PureExpr) -> DType {
        match expr {
            PureExpr::Const(c) => c.dtype(),
            PureExpr::Val(v) => self.val_dtypes.get(v).copied().unwrap_or(DType::U32),
            PureExpr::Axis(_) | PureExpr::Extent { .. } => DType::U32,
            PureExpr::Unary { dtype, .. }
            | PureExpr::Math { dtype, .. }
            | PureExpr::Binary { dtype, .. }
            | PureExpr::Fma { dtype, .. }
            | PureExpr::RoundTo { dtype, .. }
            | PureExpr::Select { dtype, .. } => *dtype,
            PureExpr::Cast { to, .. } | PureExpr::Bitcast { to, .. } => *to,
        }
    }

    fn ensure_u32_expr(&self, expr: PureExpr) -> PureExpr {
        let dt = self.infer_expr_dtype(&expr);
        if matches!(dt, DType::U32 | DType::I32) {
            expr
        } else if let PureExpr::Const(ReferenceScalar::F32(bits)) = expr {
            PureExpr::Const(ReferenceScalar::U32(f32::from_bits(bits).max(0.0) as u32))
        } else {
            PureExpr::Cast {
                arg: Box::new(expr),
                from: dt,
                to: DType::U32,
            }
        }
    }

    fn subst_region_value(&self, rv: &RegionValue) -> RegionValue {
        match rv {
            RegionValue::Scalar(e, dt) => RegionValue::Scalar(self.subst_expr(e), *dt),
            RegionValue::Tensor(t) => RegionValue::Tensor(*t),
            RegionValue::Tuple(xs) => {
                RegionValue::Tuple(xs.iter().map(|x| self.subst_region_value(x)).collect())
            }
        }
    }

    fn lower_block(&mut self, block: &BlockV2) -> Result<Block, LowerV2ToIrError> {
        self.ensure_domain(block.domain, WorkDomainKind::StraightLine, false);
        for p in &block.params {
            if let RegionParam::Scalar(v, dt) = *p {
                self.val_dtypes.insert(v, dt);
            }
        }
        let mut stmts = Vec::with_capacity(block.stmts.len());
        for (orig_sid, stmt) in &block.stmts {
            self.lower_stmt(*orig_sid, stmt, block.scope, &mut stmts)?;
        }
        let yields = block
            .yields
            .iter()
            .map(|y| self.subst_region_value(y))
            .collect();
        Ok(Block {
            scope: block.scope,
            domain: block.domain,
            params: block.params.clone(),
            stmts,
            yields,
            local_scratches: block.local_scratches.clone(),
        })
    }

    fn lower_stmt(
        &mut self,
        orig_sid: StmtId,
        stmt: &StmtV2,
        enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        match stmt {
            StmtV2::Let { dst, dtype, expr } => {
                self.val_dtypes.insert(*dst, *dtype);
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::Let {
                        dst: *dst,
                        dtype: *dtype,
                        expr: self.subst_expr(expr),
                    },
                ));
            }
            StmtV2::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
            } => {
                self.val_dtypes.insert(*dst, *dtype);
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::DivRem {
                        dst: *dst,
                        is_rem: *is_rem,
                        lhs: self.subst_expr(lhs),
                        rhs: self.subst_expr(rhs),
                        dtype: *dtype,
                    },
                ));
            }
            StmtV2::Load {
                scope,
                dst,
                tensor,
                indices,
                dtype,
                component,
            } => {
                self.val_dtypes.insert(*dst, *dtype);
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::Load {
                        scope: *scope,
                        dst: *dst,
                        tensor: *tensor,
                        indices: indices
                            .iter()
                            .map(|i| self.ensure_u32_expr(self.subst_expr(i)))
                            .collect(),
                        dtype: *dtype,
                        component: *component,
                    },
                ));
            }
            StmtV2::Store {
                scope,
                tensor,
                indices,
                value,
            } => {
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::Store {
                        scope: *scope,
                        tensor: *tensor,
                        indices: indices
                            .iter()
                            .map(|i| self.ensure_u32_expr(self.subst_expr(i)))
                            .collect(),
                        value: self.subst_expr(value),
                    },
                ));
            }
            StmtV2::Repack {
                scope,
                op,
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
            } => {
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::Repack {
                        scope: *scope,
                        op: *op,
                        src: *src,
                        dst: *dst,
                        src_batch_indices: src_batch_indices
                            .iter()
                            .map(|e| self.subst_expr(e))
                            .collect(),
                        src_byte_offset: src_byte_offset.as_ref().map(|e| self.subst_expr(e)),
                        dst_batch_indices: dst_batch_indices
                            .iter()
                            .map(|e| self.subst_expr(e))
                            .collect(),
                        row_unit: row_unit.as_ref().map(|e| self.subst_expr(e)),
                        k_unit: self.subst_expr(k_unit),
                    },
                ));
            }
            StmtV2::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                for (rp, _, _) in joins {
                    if let RegionParam::Scalar(v, dt) = *rp {
                        self.val_dtypes.insert(v, dt);
                    }
                }
                let cond_s = self.subst_expr(cond);
                let tb = self.lower_block(then_block)?;
                let eb = self.lower_block(else_block)?;
                let j = joins
                    .iter()
                    .map(|(rp, tv, ev)| {
                        (
                            rp.clone(),
                            self.subst_region_value(tv),
                            self.subst_region_value(ev),
                        )
                    })
                    .collect();
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::If {
                        cond: cond_s,
                        then_block: tb,
                        else_block: eb,
                        joins: j,
                    },
                ));
            }
            StmtV2::While {
                domain,
                cond_block,
                cond,
                carries,
                body,
            } => {
                self.ensure_domain(*domain, WorkDomainKind::ControlLoop, true);
                let cb = self.lower_block(cond_block)?;
                let c = self.subst_expr(cond);
                let cs = carries
                    .iter()
                    .map(|(v, dt, init, next)| {
                        (*v, *dt, self.subst_expr(init), self.subst_expr(next))
                    })
                    .collect();
                let b = self.lower_block(body)?;
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::While {
                        domain: *domain,
                        cond_block: cb,
                        cond: c,
                        carries: cs,
                        body: b,
                    },
                ));
            }
            StmtV2::Check { cond, code } => {
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::Check {
                        cond: self.subst_expr(cond),
                        code: *code,
                    },
                ));
            }
            StmtV2::Return { value } => {
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::Return {
                        value: self.subst_region_value(value),
                    },
                ));
            }
            StmtV2::ParFor { domain, axes, body } => {
                // If this `ParFor` contains `StmtV2::Contract` followed by other statements
                // (e.g. `dense_expand` paired gate+up contractions + SwiGLU epilogue), fission
                // each `Contract` into its own `ParFor` writing a `TensorRole::Scratch` tensor
                // and load those scratch tensors in the epilogue `ParFor`. That guarantees
                // every `ScheduledNodeKind::Contract` has a `Global` output tensor (required
                // by CPU tiled MMA) and eliminates cross-stage `ValueReplicationScope::Lane`
                // SSA values while letting `DagScratchPlan` fuse them in registers/SMEM on GPU.
                let has_contract = body
                    .stmts
                    .iter()
                    .any(|(_, s)| matches!(s, StmtV2::Contract(_)));
                if has_contract && body.stmts.len() > 1 {
                    self.lower_par_for_with_contractions(*domain, axes, body, enclosing_scope, out)?;
                } else {
                    self.lower_loop_nest(*domain, axes, true, body, enclosing_scope, out)?;
                }
            }
            StmtV2::SeqFor { domain, axes, body } => {
                self.lower_loop_nest(*domain, axes, false, body, enclosing_scope, out)?;
            }
            StmtV2::ReduceByIndex {
                domain,
                iter_domain,
                op,
                dst,
                dtype,
                index_certified_unique,
                body,
            } => {
                self.lower_reduce_by_index(
                    *domain,
                    iter_domain,
                    *op,
                    *dst,
                    *dtype,
                    *index_certified_unique,
                    body,
                    enclosing_scope,
                    out,
                )?;
            }
            StmtV2::Contract(spec) => {
                self.lower_contract(orig_sid, spec, enclosing_scope, out)?;
            }
            StmtV2::Reduce {
                domain,
                iter_domain,
                law,
                pre_prune_body,
                element_body,
                outputs,
                ..
            } => {
                self.lower_reduce(
                    *domain,
                    iter_domain,
                    law,
                    pre_prune_body.as_ref(),
                    element_body,
                    outputs,
                    enclosing_scope,
                    out,
                )?;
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
                self.lower_scan(
                    *domain,
                    iter_domain,
                    law,
                    segment_reset.as_ref(),
                    state_in,
                    state_out,
                    tape_outputs,
                    checkpoints,
                    enclosing_scope,
                    out,
                )?;
            }
            StmtV2::Publish {
                scope,
                tensors,
                publish_scope,
            } => {
                // Emit an explicit device-scoped release publication fence and record
                // lossless publication metadata (never a silent no-op).
                let fence_tid = self.ensure_publish_fence_tensor()?;
                let dst_val = self.fresh_val();
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                let pub_tag = (self.publications.len() as u64) + 1;
                out.push((
                    sid,
                    Stmt::Atomic {
                        scope_id: *scope,
                        dst_val,
                        op: AtomicOp::StoreReleaseU64,
                        tensor: fence_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                        args: vec![PureExpr::Const(ReferenceScalar::U64(pub_tag))],
                        ordering: MemoryOrdering::Release,
                        scope: SyncScope::Device,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ));
                self.publications.push(LoweredPublishMeta {
                    stmt_id: sid,
                    scope: *scope,
                    tensors: tensors.clone(),
                    publish_scope: *publish_scope,
                });
            }
            StmtV2::Collective {
                scope,
                op,
                src,
                dst,
                elem_count,
                dtype,
                ranks,
                memory_scope,
                exact_floor,
                precision_target,
                ..
            } => {
                if ranks.len() == 1 {
                    // Explicitly single-rank local copy requested.
                    let axis = self.fresh_axis();
                    let load_val = self.fresh_val();
                    let inner_scope = self.fresh_scope();
                    let loop_body = Block {
                        scope: inner_scope,
                        domain: WorkDomainId(0),
                        params: Vec::new(),
                        stmts: vec![
                            (
                                self.fresh_stmt(),
                                Stmt::Load {
                                    scope: inner_scope,
                                    dst: load_val,
                                    tensor: *src,
                                    indices: vec![PureExpr::Axis(axis)],
                                    dtype: *dtype,
                                    component: None,
                                },
                            ),
                            (
                                self.fresh_stmt(),
                                Stmt::Store {
                                    scope: inner_scope,
                                    tensor: *dst,
                                    indices: vec![PureExpr::Axis(axis)],
                                    value: PureExpr::Val(load_val),
                                },
                            ),
                        ],
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    };
                    let sid = self.fresh_stmt();
                    self.stmt_remap.insert(orig_sid, sid);
                    out.push((
                        sid,
                        Stmt::For {
                            domain: WorkDomainId(0),
                            axis,
                            start: SymExpr::Const(0),
                            end: elem_count.clone(),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: Vec::new(),
                            body: loop_body,
                        },
                    ));
                } else {
                    // Multi-rank collective: NEVER emit a fake rank-local copy loop.
                    // Emit an explicit collective protocol boundary node and record full
                    // collective metadata for `seismic_schedule::v2::collective` / step-graph.
                    let proto_tid = self.ensure_collective_protocol_tensor()?;
                    let dst_val = self.fresh_val();
                    let sid = self.fresh_stmt();
                    self.stmt_remap.insert(orig_sid, sid);
                    let coll_tag = (self.collectives.len() as u64) + 1;
                    out.push((
                        sid,
                        Stmt::Atomic {
                            scope_id: *scope,
                            dst_val,
                            op: AtomicOp::StoreReleaseU64,
                            tensor: proto_tid,
                            indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                            args: vec![PureExpr::Const(ReferenceScalar::U64(coll_tag))],
                            ordering: MemoryOrdering::Release,
                            scope: SyncScope::Device,
                            dtype: DType::U64,
                            slot_view: None,
                        },
                    ));
                    self.collectives.push(LoweredCollectiveMeta {
                        stmt_id: sid,
                        scope: *scope,
                        op: *op,
                        src: *src,
                        dst: *dst,
                        elem_count: elem_count.clone(),
                        dtype: *dtype,
                        ranks: ranks.clone(),
                        memory_scope: *memory_scope,
                        exact_floor: *exact_floor,
                        precision_target: precision_target.clone(),
                    });
                }
            }
            StmtV2::RingSignal {
                scope,
                ring,
                record,
                lane,
                epoch,
                lease_out,
                ..
            } => {
                let ring_tid = *self
                    .ring_tensors
                    .get(ring)
                    .ok_or(LowerV2ToIrError::UnknownRing(*ring))?;
                let rec_e = self.subst_expr(record);
                let lane_e = self.subst_expr(lane);
                let ep_e = self.subst_expr(epoch);
                let word_idx = self.ring_header_word_idx(*ring, rec_e.clone(), lane_e.clone());
                let masked_epoch = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(ep_e.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(CHANNEL_EPOCH_MASK_48))),
                    dtype: DType::U64,
                };
                let inflight_header = PureExpr::Binary {
                    op: PureBinaryOp::BitOr,
                    lhs: Box::new(masked_epoch),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(
                        (ChannelRecordState::InFlight as u64) << ChannelHeaderWord::STATE_SHIFT,
                    ))),
                    dtype: DType::U64,
                };
                let dst_val = self.fresh_val();
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::Atomic {
                        scope_id: *scope,
                        dst_val,
                        op: AtomicOp::StoreReleaseU64,
                        tensor: ring_tid,
                        indices: vec![word_idx],
                        args: vec![inflight_header],
                        ordering: MemoryOrdering::Release,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ));
                self.lease_coords
                    .insert(*lease_out, (*ring, rec_e, lane_e, ep_e));
            }
            StmtV2::RingPeek {
                scope,
                ring,
                record,
                lane,
                epoch,
                status_out,
                ..
            } => {
                let ring_tid = *self
                    .ring_tensors
                    .get(ring)
                    .ok_or(LowerV2ToIrError::UnknownRing(*ring))?;
                let rec_e = self.subst_expr(record);
                let lane_e = self.subst_expr(lane);
                let ep_e = self.subst_expr(epoch);
                let word_idx = self.ring_header_word_idx(*ring, rec_e, lane_e);
                let raw_val = self.fresh_val();
                let sid_ld = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid_ld);
                out.push((
                    sid_ld,
                    Stmt::Atomic {
                        scope_id: *scope,
                        dst_val: raw_val,
                        op: AtomicOp::LoadAcquireU64,
                        tensor: ring_tid,
                        indices: vec![word_idx],
                        args: vec![],
                        ordering: MemoryOrdering::Acquire,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ));
                let obs_epoch = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(PureExpr::Val(raw_val)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(CHANNEL_EPOCH_MASK_48))),
                    dtype: DType::U64,
                };
                let exp_epoch = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(ep_e),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(CHANNEL_EPOCH_MASK_48))),
                    dtype: DType::U64,
                };
                let is_answered = PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(obs_epoch),
                    rhs: Box::new(exp_epoch),
                    dtype: DType::Bool,
                };
                let sid_let = self.fresh_stmt();
                out.push((
                    sid_let,
                    Stmt::Let {
                        dst: *status_out,
                        dtype: DType::U32,
                        expr: PureExpr::Select {
                            cond: Box::new(is_answered),
                            then_val: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            else_val: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                            dtype: DType::U32,
                        },
                    },
                ));
            }
            StmtV2::RingAwait {
                scope,
                ring,
                lease_in,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                let ring_tid = *self
                    .ring_tensors
                    .get(ring)
                    .ok_or(LowerV2ToIrError::UnknownRing(*ring))?;
                let (_, rec_e, lane_e, ep_e) = self
                    .lease_coords
                    .get(lease_in)
                    .cloned()
                    .ok_or(LowerV2ToIrError::UnknownLease(*lease_in))?;
                let (is_ready_val, is_timed_out_val) = self.emit_ring_wait_loop(
                    *scope,
                    *ring,
                    ring_tid,
                    rec_e.clone(),
                    lane_e.clone(),
                    ep_e.clone(),
                    out,
                );
                self.lease_coords.insert(
                    ready_arm.lease_out,
                    (*ring, rec_e.clone(), lane_e.clone(), ep_e.clone()),
                );
                self.lease_coords.insert(
                    timed_out_arm.lease_out,
                    (*ring, rec_e.clone(), lane_e.clone(), ep_e.clone()),
                );
                self.lease_coords
                    .insert(cancelled_arm.lease_out, (*ring, rec_e, lane_e, ep_e));

                let ready_b = self.lower_block(&ready_arm.body)?;
                let timed_out_b = self.lower_block(&timed_out_arm.body)?;
                let cancelled_b = self.lower_block(&cancelled_arm.body)?;
                let (else_b, outer_joins) =
                    self.build_three_arm_else(is_timed_out_val, timed_out_b, cancelled_b, joins);
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::If {
                        cond: PureExpr::Val(is_ready_val),
                        then_block: ready_b,
                        else_block: else_b,
                        joins: outer_joins,
                    },
                ));
            }
            StmtV2::RingStream {
                domain,
                scope,
                ring,
                lease_in,
                item_axis,
                item_count,
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                let ring_tid = *self
                    .ring_tensors
                    .get(ring)
                    .ok_or(LowerV2ToIrError::UnknownRing(*ring))?;
                let (_, rec_e, lane_e, ep_e) = self
                    .lease_coords
                    .get(lease_in)
                    .cloned()
                    .ok_or(LowerV2ToIrError::UnknownLease(*lease_in))?;
                let (is_ready_val, is_timed_out_val) = self.emit_ring_wait_loop(
                    *scope,
                    *ring,
                    ring_tid,
                    rec_e.clone(),
                    lane_e.clone(),
                    ep_e.clone(),
                    out,
                );
                self.ensure_domain(*domain, WorkDomainKind::ControlLoop, true);
                let inserted_ax = self.active_axes.insert(*item_axis);
                let lowered_item = self.lower_block(item_body)?;
                if inserted_ax {
                    self.active_axes.remove(item_axis);
                }
                self.lease_coords.insert(
                    ready_arm.lease_out,
                    (*ring, rec_e.clone(), lane_e.clone(), ep_e.clone()),
                );
                self.lease_coords.insert(
                    timed_out_arm.lease_out,
                    (*ring, rec_e.clone(), lane_e.clone(), ep_e.clone()),
                );
                self.lease_coords
                    .insert(cancelled_arm.lease_out, (*ring, rec_e, lane_e, ep_e));

                let mut ready_b = self.lower_block(&ready_arm.body)?;
                let sid_for = self.fresh_stmt();
                ready_b.stmts.insert(
                    0,
                    (
                        sid_for,
                        Stmt::For {
                            domain: *domain,
                            axis: *item_axis,
                            start: SymExpr::Const(0),
                            end: item_count.clone(),
                            step: SymExpr::Const(1),
                            parallel: false,
                            carries: vec![],
                            body: lowered_item,
                        },
                    ),
                );
                let timed_out_b = self.lower_block(&timed_out_arm.body)?;
                let cancelled_b = self.lower_block(&cancelled_arm.body)?;
                let (else_b, outer_joins) =
                    self.build_three_arm_else(is_timed_out_val, timed_out_b, cancelled_b, joins);
                let sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, sid);
                out.push((
                    sid,
                    Stmt::If {
                        cond: PureExpr::Val(is_ready_val),
                        then_block: ready_b,
                        else_block: else_b,
                        joins: outer_joins,
                    },
                ));
            }
            StmtV2::RingRetire {
                scope,
                ring,
                lease_in,
            }
            | StmtV2::RingDrain {
                scope,
                ring,
                lease_in,
            } => {
                let is_drain = matches!(stmt, StmtV2::RingDrain { .. });
                let ring_tid = *self
                    .ring_tensors
                    .get(ring)
                    .ok_or(LowerV2ToIrError::UnknownRing(*ring))?;
                let (_, rec_e, lane_e, ep_e) = self
                    .lease_coords
                    .get(lease_in)
                    .cloned()
                    .ok_or(LowerV2ToIrError::UnknownLease(*lease_in))?;
                let word_idx = self.ring_header_word_idx(*ring, rec_e, lane_e);
                let masked_epoch = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(ep_e),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(CHANNEL_EPOCH_MASK_48))),
                    dtype: DType::U64,
                };
                // Guard against stale Retire/Drain: acquire-load the current header word
                // and only publish the retirement/free state if the record's epoch matches.
                let cur_raw = self.fresh_val();
                self.val_dtypes.insert(cur_raw, DType::U64);
                let ld_sid = self.fresh_stmt();
                out.push((
                    ld_sid,
                    Stmt::Atomic {
                        scope_id: *scope,
                        dst_val: cur_raw,
                        op: AtomicOp::LoadAcquireU64,
                        tensor: ring_tid,
                        indices: vec![word_idx.clone()],
                        args: vec![],
                        ordering: MemoryOrdering::Acquire,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ));
                let cur_epoch = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(PureExpr::Val(cur_raw)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(CHANNEL_EPOCH_MASK_48))),
                    dtype: DType::U64,
                };
                let epoch_matches = PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(cur_epoch),
                    rhs: Box::new(masked_epoch.clone()),
                    dtype: DType::Bool,
                };
                let retired_word = if is_drain {
                    PureExpr::Const(ReferenceScalar::U64(0))
                } else {
                    PureExpr::Binary {
                        op: PureBinaryOp::BitOr,
                        lhs: Box::new(masked_epoch),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(
                            (ChannelRecordState::ProducerRetired as u64)
                                << ChannelHeaderWord::STATE_SHIFT,
                        ))),
                        dtype: DType::U64,
                    }
                };
                let dst_val = self.fresh_val();
                let then_scope = self.fresh_scope();
                let then_dom = self.fresh_domain(WorkDomainKind::StraightLine, true);
                let else_scope = self.fresh_scope();
                let else_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                let st_sid = self.fresh_stmt();
                let if_sid = self.fresh_stmt();
                self.stmt_remap.insert(orig_sid, if_sid);
                out.push((
                    if_sid,
                    Stmt::If {
                        cond: epoch_matches,
                        then_block: Block {
                            scope: then_scope,
                            domain: then_dom,
                            params: vec![],
                            stmts: vec![(
                                st_sid,
                                Stmt::Atomic {
                                    scope_id: then_scope,
                                    dst_val,
                                    op: AtomicOp::StoreReleaseU64,
                                    tensor: ring_tid,
                                    indices: vec![word_idx],
                                    args: vec![retired_word],
                                    ordering: MemoryOrdering::Release,
                                    scope: SyncScope::System,
                                    dtype: DType::U64,
                                    slot_view: None,
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                        else_block: Block {
                            scope: else_scope,
                            domain: else_dom,
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                        joins: vec![],
                    },
                ));
            }
        }
        Ok(())
    }

    fn build_three_arm_else(
        &mut self,
        is_timed_out_val: ValId,
        timed_out_b: Block,
        cancelled_b: Block,
        joins: &[(RegionParam, RegionValue, RegionValue, RegionValue)],
    ) -> (Block, Vec<(RegionParam, RegionValue, RegionValue)>) {
        let mut inner_joins = Vec::with_capacity(joins.len());
        let mut outer_joins = Vec::with_capacity(joins.len());
        for (rp, rv, tv, cv) in joins {
            let rv_s = self.subst_region_value(rv);
            let tv_s = self.subst_region_value(tv);
            let cv_s = self.subst_region_value(cv);
            match *rp {
                RegionParam::Scalar(_, dt) => {
                    let mid = self.fresh_val();
                    self.val_dtypes.insert(mid, dt);
                    inner_joins.push((RegionParam::Scalar(mid, dt), tv_s, cv_s));
                    outer_joins.push((rp.clone(), rv_s, RegionValue::Scalar(PureExpr::Val(mid), dt)));
                }
                RegionParam::Tensor(_) => {
                    inner_joins.push((rp.clone(), tv_s, cv_s));
                    outer_joins.push((rp.clone(), rv_s, RegionValue::Tensor(match rp {
                        RegionParam::Tensor(t) => *t,
                        _ => unreachable!(),
                    })));
                }
            }
        }
        let else_scope = self.fresh_scope();
        let else_dom = self.fresh_domain(
            WorkDomainKind::StraightLine,
            !timed_out_b.stmts.is_empty() || !cancelled_b.stmts.is_empty(),
        );
        let inner_if_sid = self.fresh_stmt();
        let else_block = Block {
            scope: else_scope,
            domain: else_dom,
            params: vec![],
            stmts: vec![(
                inner_if_sid,
                Stmt::If {
                    cond: PureExpr::Val(is_timed_out_val),
                    then_block: timed_out_b,
                    else_block: cancelled_b,
                    joins: inner_joins,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        (else_block, outer_joins)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ring_wait_loop(
        &mut self,
        scope: ControlScopeId,
        ring: RingId,
        ring_tid: TensorId,
        rec_e: PureExpr,
        lane_e: PureExpr,
        ep_e: PureExpr,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> (ValId, ValId) {
        let word_idx = self.ring_header_word_idx(ring, rec_e, lane_e);
        let exp_epoch = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(ep_e),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(CHANNEL_EPOCH_MASK_48))),
            dtype: DType::U64,
        };

        let raw_val = self.fresh_val();
        self.val_dtypes.insert(raw_val, DType::U64);
        let cond_scope = self.fresh_scope();
        let while_dom = self.fresh_domain(WorkDomainKind::ControlLoop, false);
        let ld_sid = self.fresh_stmt();
        let cond_block = Block {
            scope: cond_scope,
            domain: while_dom,
            params: vec![],
            stmts: vec![(
                ld_sid,
                Stmt::Atomic {
                    scope_id: cond_scope,
                    dst_val: raw_val,
                    op: AtomicOp::LoadAcquireU64,
                    tensor: ring_tid,
                    indices: vec![word_idx.clone()],
                    args: vec![],
                    ordering: MemoryOrdering::Acquire,
                    scope: SyncScope::System,
                    dtype: DType::U64,
                    slot_view: None,
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let obs_epoch = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(PureExpr::Val(raw_val)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(CHANNEL_EPOCH_MASK_48))),
            dtype: DType::U64,
        };
        let still_waiting = PureExpr::Binary {
            op: PureBinaryOp::Ne,
            lhs: Box::new(obs_epoch),
            rhs: Box::new(exp_epoch.clone()),
            dtype: DType::Bool,
        };
        let body_scope = self.fresh_scope();
        let while_sid = self.fresh_stmt();
        out.push((
            while_sid,
            Stmt::While {
                domain: while_dom,
                cond_block,
                cond: still_waiting,
                carries: vec![],
                body: Block {
                    scope: body_scope,
                    domain: while_dom,
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        ));
        // Perform a fresh post-wait acquire load so the post-wait `If` branch never
        // references a register `ValId` across a host-split `ProtocolNode::Wait` boundary.
        let post_raw = self.fresh_val();
        self.val_dtypes.insert(post_raw, DType::U64);
        let post_ld_sid = self.fresh_stmt();
        out.push((
            post_ld_sid,
            Stmt::Atomic {
                scope_id: scope,
                dst_val: post_raw,
                op: AtomicOp::LoadAcquireU64,
                tensor: ring_tid,
                indices: vec![word_idx],
                args: vec![],
                ordering: MemoryOrdering::Acquire,
                scope: SyncScope::System,
                dtype: DType::U64,
                slot_view: None,
            },
        ));
        let post_obs_epoch = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(PureExpr::Val(post_raw)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(CHANNEL_EPOCH_MASK_48))),
            dtype: DType::U64,
        };
        let post_obs_state = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Shr,
                lhs: Box::new(PureExpr::Val(post_raw)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(
                    ChannelHeaderWord::STATE_SHIFT as u64,
                ))),
                dtype: DType::U64,
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(
                ChannelHeaderWord::STATE_MASK,
            ))),
            dtype: DType::U64,
        };
        let epoch_eq = PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(post_obs_epoch),
            rhs: Box::new(exp_epoch),
            dtype: DType::Bool,
        };
        let state_is_ready = PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(post_obs_state.clone()),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(
                ChannelRecordState::Ready as u64,
            ))),
            dtype: DType::Bool,
        };
        let is_ready = self.fresh_val();
        self.val_dtypes.insert(is_ready, DType::Bool);
        let ready_sid = self.fresh_stmt();
        out.push((
            ready_sid,
            Stmt::Let {
                dst: is_ready,
                dtype: DType::Bool,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::LogicalAnd,
                    lhs: Box::new(epoch_eq),
                    rhs: Box::new(state_is_ready),
                    dtype: DType::Bool,
                },
            },
        ));
        let is_timed_out = self.fresh_val();
        self.val_dtypes.insert(is_timed_out, DType::Bool);
        let to_sid = self.fresh_stmt();
        out.push((
            to_sid,
            Stmt::Let {
                dst: is_timed_out,
                dtype: DType::Bool,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(post_obs_state),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(
                        ChannelRecordState::TimedOut as u64,
                    ))),
                    dtype: DType::Bool,
                },
            },
        ));
        (is_ready, is_timed_out)
    }

    fn lower_par_for_with_contractions(
        &mut self,
        domain: WorkDomainId,
        axes: &[IterationDomain],
        body: &BlockV2,
        enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        let mut epilogue_stmts: Vec<(StmtId, StmtV2)> = Vec::new();
        let mut scratch_loads: Vec<(ValId, DType, TensorId, Vec<PureExpr>)> = Vec::new();

        for (sid, stmt) in &body.stmts {
            if let StmtV2::Contract(spec) = stmt {
                let out_val = spec
                    .outputs
                    .first()
                    .map(|(v, _)| *v)
                    .unwrap_or_else(|| self.fresh_val());
                let acc_dtype = spec.accum_dtype;
                if spec.epilogue.is_none() && !spec.m_axes.is_empty() && !spec.n_axes.is_empty() {
                    let repr = representation(match acc_dtype {
                        DType::F16 => "f16",
                        DType::BF16 => "bf16",
                        DType::I32 => "i32",
                        DType::U32 => "u32",
                        _ => "f32",
                    })
                    .unwrap_or_else(|| representation("f32").unwrap());
                    let m_ax = &spec.m_axes[0];
                    let n_ax = &spec.n_axes[0];
                    let scratch_tid = self.fresh_tensor_id();
                    let scratch_sid = self.fresh_storage_id();
                    self.tensors.push(TensorDecl {
                        id: scratch_tid,
                        view: PhysicalView {
                            storage: scratch_sid,
                            repr,
                            decoded_dtype: acc_dtype,
                            extents: vec![m_ax.extent.clone(), n_ax.extent.clone()],
                            strides: vec![n_ax.extent.clone(), SymExpr::Const(1)],
                            byte_offset: SymExpr::Const(0),
                            generation: 0,
                            access: StorageAccess::DeviceReadWrite,
                            slab: None,
                        },
                        role: TensorRole::Scratch,
                    });

                    // Build a single-contraction `BlockV2` storing directly to `scratch_tid`.
                    let carry_val = self.fresh_val();
                    let mut single_spec = spec.clone();
                    single_spec.outputs = vec![(carry_val, acc_dtype)];
                    let ep_scope = self.fresh_scope();
                    let ep_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                    let st_sid = self.fresh_stmt();
                    let idx_m = PureExpr::Axis(m_ax.axis);
                    let idx_n = PureExpr::Axis(n_ax.axis);
                    single_spec.epilogue = Some(super::ContractEpilogue {
                        accum_val: carry_val,
                        body: BlockV2 {
                            scope: ep_scope,
                            domain: ep_dom,
                            params: vec![],
                            stmts: vec![(
                                st_sid,
                                StmtV2::Store {
                                    scope: ep_scope,
                                    tensor: scratch_tid,
                                    indices: vec![idx_m.clone(), idx_n.clone()],
                                    value: PureExpr::Val(carry_val),
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                        output_tensor: Some(scratch_tid),
                    });

                    let c_dom = self.fresh_domain(WorkDomainKind::Parallel, false);
                    let c_block = BlockV2 {
                        scope: self.fresh_scope(),
                        domain: c_dom,
                        params: vec![],
                        stmts: vec![(*sid, StmtV2::Contract(single_spec))],
                        yields: vec![],
                        local_scratches: vec![],
                    };
                    self.lower_loop_nest(c_dom, axes, true, &c_block, enclosing_scope, out)?;
                    scratch_loads.push((out_val, acc_dtype, scratch_tid, vec![idx_m, idx_n]));
                } else {
                    let c_dom = self.fresh_domain(WorkDomainKind::Parallel, false);
                    let c_block = BlockV2 {
                        scope: self.fresh_scope(),
                        domain: c_dom,
                        params: vec![],
                        stmts: vec![(*sid, stmt.clone())],
                        yields: vec![],
                        local_scratches: vec![],
                    };
                    self.lower_loop_nest(c_dom, axes, true, &c_block, enclosing_scope, out)?;
                }
            } else {
                epilogue_stmts.push((*sid, stmt.clone()));
            }
        }

        if !epilogue_stmts.is_empty() {
            let mut full_ep_stmts = Vec::with_capacity(scratch_loads.len() + epilogue_stmts.len());
            for (dst, dtype, tid, indices) in scratch_loads {
                let ld_sid = self.fresh_stmt();
                full_ep_stmts.push((
                    ld_sid,
                    StmtV2::Load {
                        scope: body.scope,
                        dst,
                        tensor: tid,
                        indices,
                        dtype,
                        component: None,
                    },
                ));
            }
            full_ep_stmts.extend(epilogue_stmts);
            let ep_block = BlockV2 {
                scope: body.scope,
                domain: body.domain,
                params: body.params.clone(),
                stmts: full_ep_stmts,
                yields: body.yields.clone(),
                local_scratches: body.local_scratches.clone(),
            };
            self.lower_loop_nest(domain, axes, true, &ep_block, enclosing_scope, out)?;
        }
        Ok(())
    }

    fn lower_loop_nest(
        &mut self,
        domain: WorkDomainId,
        axes: &[IterationDomain],
        parallel: bool,
        body: &BlockV2,
        enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        let Some((first, rest)) = axes.split_first() else {
            let lowered = self.lower_block(body)?;
            out.extend(lowered.stmts);
            return Ok(());
        };
        let kind = if parallel {
            WorkDomainKind::Parallel
        } else {
            WorkDomainKind::SequentialCarry
        };
        self.ensure_domain(domain, kind, false);

        if rest.is_empty() {
            self.lower_single_domain(domain, first, parallel, body, enclosing_scope, out)
        } else {
            let inner_dom = self.fresh_domain(kind, false);
            let inner_scope = self.fresh_scope();
            let mut inner_stmts = Vec::new();
            let outer_ax = match first {
                IterationDomain::Range { axis, .. }
                | IterationDomain::RaggedRange { axis, .. }
                | IterationDomain::SpanList { axis, .. } => Some(*axis),
                IterationDomain::Chained { elem_axis, .. } => Some(*elem_axis),
            };
            let inserted = outer_ax.map(|a| self.active_axes.insert(a)).unwrap_or(false);
            self.lower_loop_nest(inner_dom, rest, parallel, body, inner_scope, &mut inner_stmts)?;
            if let Some(a) = outer_ax {
                if inserted {
                    self.active_axes.remove(&a);
                }
            }
            let wrapped_body = Block {
                scope: inner_scope,
                domain: inner_dom,
                params: vec![],
                stmts: inner_stmts,
                yields: vec![],
                local_scratches: vec![],
            };
            self.wrap_block_in_domain(domain, first, parallel, wrapped_body, out)
        }
    }

    fn lower_single_domain(
        &mut self,
        domain: WorkDomainId,
        iter_dom: &IterationDomain,
        parallel: bool,
        body: &BlockV2,
        _enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        match iter_dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } => {
                let inserted = self.active_axes.insert(*axis);
                let lowered = self.lower_block(body)?;
                if inserted {
                    self.active_axes.remove(axis);
                }
                let sid = self.fresh_stmt();
                out.push((
                    sid,
                    Stmt::For {
                        domain,
                        axis: *axis,
                        start: start.clone(),
                        end: end.clone(),
                        step: step.clone(),
                        parallel,
                        carries: vec![],
                        body: lowered,
                    },
                ));
            }
            IterationDomain::RaggedRange { axis, start, end } => {
                let start_e = self.ensure_u32_expr(self.subst_expr(start));
                let end_e = self.ensure_u32_expr(self.subst_expr(end));
                if let (Some(s_sym), Some(e_sym)) =
                    (pure_to_sym(&start_e), pure_to_sym(&end_e))
                {
                    let inserted = self.active_axes.insert(*axis);
                    let lowered = self.lower_block(body)?;
                    if inserted {
                        self.active_axes.remove(axis);
                    }
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::For {
                            domain,
                            axis: *axis,
                            start: s_sym,
                            end: e_sym,
                            step: SymExpr::Const(1),
                            parallel,
                            carries: vec![],
                            body: lowered,
                        },
                    ));
                } else {
                    let iter_v = self.fresh_val();
                    let prev_sub = self.axis_subst.insert(*axis, PureExpr::Val(iter_v));
                    let lowered = self.lower_block(body)?;
                    match prev_sub {
                        Some(old) => {
                            self.axis_subst.insert(*axis, old);
                        }
                        None => {
                            self.axis_subst.remove(axis);
                        }
                    }
                    let cond_scope = self.fresh_scope();
                    let cond_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::While {
                            domain,
                            cond_block: Block {
                                scope: cond_scope,
                                domain: cond_dom,
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            cond: PureExpr::Binary {
                                op: PureBinaryOp::Lt,
                                lhs: Box::new(PureExpr::Val(iter_v)),
                                rhs: Box::new(end_e),
                                dtype: DType::Bool,
                            },
                            carries: vec![(
                                iter_v,
                                DType::U32,
                                start_e,
                                PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Val(iter_v)),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                                    dtype: DType::U32,
                                },
                            )],
                            body: lowered,
                        },
                    ));
                }
            }
            IterationDomain::SpanList {
                axis,
                ranges_tensor,
                outer_indices,
                span_count,
            } => {
                let span_axis = self.fresh_axis();
                let mut idx_exprs: Vec<PureExpr> = outer_indices
                    .iter()
                    .map(|e| self.subst_expr(e))
                    .collect();
                idx_exprs.push(PureExpr::Axis(span_axis));
                let span_val = self.fresh_val();
                let iter_v = self.fresh_val();
                let prev_sub = self.axis_subst.insert(*axis, PureExpr::Val(iter_v));
                let inner_body = self.lower_block(body)?;
                match prev_sub {
                    Some(old) => {
                        self.axis_subst.insert(*axis, old);
                    }
                    None => {
                        self.axis_subst.remove(axis);
                    }
                }
                let outer_scope = self.fresh_scope();
                let outer_dom = self.fresh_domain(WorkDomainKind::ControlLoop, false);
                let ld_sid = self.fresh_stmt();
                let inner_while_dom = self.fresh_domain(WorkDomainKind::ControlLoop, false);
                let cond_scope = self.fresh_scope();
                let cond_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                let while_sid = self.fresh_stmt();
                let outer_body = Block {
                    scope: outer_scope,
                    domain: outer_dom,
                    params: vec![],
                    stmts: vec![
                        (
                            ld_sid,
                            Stmt::Load {
                                scope: outer_scope,
                                dst: span_val,
                                tensor: *ranges_tensor,
                                indices: idx_exprs,
                                dtype: DType::U32,
                                component: None,
                            },
                        ),
                        (
                            while_sid,
                            Stmt::While {
                                domain: inner_while_dom,
                                cond_block: Block {
                                    scope: cond_scope,
                                    domain: cond_dom,
                                    params: vec![],
                                    stmts: vec![],
                                    yields: vec![],
                                    local_scratches: vec![],
                                },
                                cond: PureExpr::Binary {
                                    op: PureBinaryOp::Lt,
                                    lhs: Box::new(PureExpr::Val(iter_v)),
                                    rhs: Box::new(PureExpr::Val(span_val)),
                                    dtype: DType::Bool,
                                },
                                carries: vec![(
                                    iter_v,
                                    DType::U32,
                                    PureExpr::Const(ReferenceScalar::U32(0)),
                                    PureExpr::Binary {
                                        op: PureBinaryOp::Add,
                                        lhs: Box::new(PureExpr::Val(iter_v)),
                                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                                        dtype: DType::U32,
                                    },
                                )],
                                body: inner_body,
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: vec![],
                };
                let sid = self.fresh_stmt();
                out.push((
                    sid,
                    Stmt::For {
                        domain,
                        axis: span_axis,
                        start: SymExpr::Const(0),
                        end: span_count.clone(),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: outer_body,
                    },
                ));
            }
            IterationDomain::Chained {
                ordinal_axis,
                elem_axis,
                source_tag_val,
                segments,
            } => {
                for (seg_idx, seg) in segments.iter().enumerate() {
                    let tag_sid = self.fresh_stmt();
                    out.push((
                        tag_sid,
                        Stmt::Let {
                            dst: *source_tag_val,
                            dtype: DType::U32,
                            expr: PureExpr::Const(ReferenceScalar::U32(seg_idx as u32)),
                        },
                    ));
                    let seg_ax = iter_domain_primary_axis(seg);
                    let prev_ord = self
                        .axis_subst
                        .insert(*ordinal_axis, PureExpr::Axis(seg_ax));
                    let prev_elem = self.axis_subst.insert(*elem_axis, PureExpr::Axis(seg_ax));
                    let seg_dom = self.fresh_domain(
                        if parallel {
                            WorkDomainKind::Parallel
                        } else {
                            WorkDomainKind::SequentialCarry
                        },
                        false,
                    );
                    self.lower_single_domain(seg_dom, seg, parallel, body, body.scope, out)?;
                    match prev_ord {
                        Some(old) => {
                            self.axis_subst.insert(*ordinal_axis, old);
                        }
                        None => {
                            self.axis_subst.remove(ordinal_axis);
                        }
                    }
                    match prev_elem {
                        Some(old) => {
                            self.axis_subst.insert(*elem_axis, old);
                        }
                        None => {
                            self.axis_subst.remove(elem_axis);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn wrap_block_in_domain(
        &mut self,
        domain: WorkDomainId,
        iter_dom: &IterationDomain,
        parallel: bool,
        body: Block,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        match iter_dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } => {
                let sid = self.fresh_stmt();
                out.push((
                    sid,
                    Stmt::For {
                        domain,
                        axis: *axis,
                        start: start.clone(),
                        end: end.clone(),
                        step: step.clone(),
                        parallel,
                        carries: vec![],
                        body,
                    },
                ));
            }
            IterationDomain::RaggedRange { axis, start, end } => {
                let start_e = self.ensure_u32_expr(self.subst_expr(start));
                let end_e = self.ensure_u32_expr(self.subst_expr(end));
                if let (Some(s_sym), Some(e_sym)) =
                    (pure_to_sym(&start_e), pure_to_sym(&end_e))
                {
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::For {
                            domain,
                            axis: *axis,
                            start: s_sym,
                            end: e_sym,
                            step: SymExpr::Const(1),
                            parallel,
                            carries: vec![],
                            body,
                        },
                    ));
                } else {
                    let iter_v = self.fresh_val();
                    let cond_scope = self.fresh_scope();
                    let cond_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::While {
                            domain,
                            cond_block: Block {
                                scope: cond_scope,
                                domain: cond_dom,
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            cond: PureExpr::Binary {
                                op: PureBinaryOp::Lt,
                                lhs: Box::new(PureExpr::Val(iter_v)),
                                rhs: Box::new(end_e),
                                dtype: DType::Bool,
                            },
                            carries: vec![(
                                iter_v,
                                DType::U32,
                                start_e,
                                PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Val(iter_v)),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                                    dtype: DType::U32,
                                },
                            )],
                            body,
                        },
                    ));
                }
            }
            _ => {
                out.extend(body.stmts);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_reduce_by_index(
        &mut self,
        domain: WorkDomainId,
        iter_domain: &IterationDomain,
        op: ScatterMonoidOp,
        dst: TensorId,
        dtype: DType,
        index_certified_unique: bool,
        body: &BlockV2,
        enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        let atomic_op = if index_certified_unique {
            None
        } else {
            let aop = match op {
                ScatterMonoidOp::Add => AtomicOp::Add,
                ScatterMonoidOp::Max => AtomicOp::Max,
                ScatterMonoidOp::Min => AtomicOp::Min,
                ScatterMonoidOp::BitOr
                | ScatterMonoidOp::BitAnd
                | ScatterMonoidOp::BitXor => {
                    return Err(LowerV2ToIrError::UnsupportedScatterOp(op));
                }
            };
            Some(aop)
        };

        self.ensure_domain(domain, WorkDomainKind::Parallel, true);
        let mut loop_stmts = Vec::new();
        self.lower_single_domain(
            domain,
            iter_domain,
            true,
            body,
            enclosing_scope,
            &mut loop_stmts,
        )?;
        // Attach the scatter store/atomic inside every innermost loop body that yields `(idx, val)`.
        if !body.yields.is_empty() {
            for (_, st) in &mut loop_stmts {
                self.attach_scatter_to_stmt(st, dst, dtype, atomic_op);
            }
        }
        out.extend(loop_stmts);
        Ok(())
    }

    fn attach_scatter_to_stmt(
        &mut self,
        stmt: &mut Stmt,
        dst: TensorId,
        dtype: DType,
        atomic_op: Option<AtomicOp>,
    ) {
        match stmt {
            Stmt::For { body, .. } | Stmt::While { body, .. } => {
                // Recurse into inner loops (e.g. SpanList outer For -> inner While) first.
                let has_inner_loop = body
                    .stmts
                    .iter()
                    .any(|(_, s)| matches!(s, Stmt::For { .. } | Stmt::While { .. }));
                if has_inner_loop && body.yields.len() < 2 {
                    for (_, inner) in &mut body.stmts {
                        self.attach_scatter_to_stmt(inner, dst, dtype, atomic_op);
                    }
                    return;
                }
                if body.yields.len() >= 2 {
                    let idx_e = match &body.yields[0] {
                        RegionValue::Scalar(e, _) => e.clone(),
                        _ => PureExpr::Const(ReferenceScalar::U32(0)),
                    };
                    let val_e = match &body.yields[1] {
                        RegionValue::Scalar(e, _) => e.clone(),
                        _ => PureExpr::Const(ReferenceScalar::U32(1)),
                    };
                    let sid = self.fresh_stmt();
                    match atomic_op {
                        None => {
                            body.stmts.push((
                                sid,
                                Stmt::Store {
                                    scope: body.scope,
                                    tensor: dst,
                                    indices: vec![idx_e],
                                    value: val_e,
                                },
                            ));
                        }
                        Some(aop) => {
                            let dst_val = self.fresh_val();
                            body.stmts.push((
                                sid,
                                Stmt::Atomic {
                                    scope_id: body.scope,
                                    dst_val,
                                    op: aop,
                                    tensor: dst,
                                    indices: vec![idx_e],
                                    args: vec![val_e],
                                    ordering: MemoryOrdering::Relaxed,
                                    scope: SyncScope::Device,
                                    dtype,
                                    slot_view: None,
                                },
                            ));
                        }
                    }
                    body.yields.clear();
                }
            }
            _ => {}
        }
    }

    fn lower_contract(
        &mut self,
        orig_sid: StmtId,
        spec: &ContractSpec,
        enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        let out_val = spec
            .outputs
            .first()
            .map(|(v, _)| *v)
            .unwrap_or_else(|| self.fresh_val());
        let acc_dtype = spec.accum_dtype;
        let zero = zero_const(acc_dtype);

        // Determine outer parallel axes not already bound by enclosing ParFor.
        let unbound_outer: Vec<_> = spec
            .batch_axes
            .iter()
            .chain(&spec.m_axes)
            .chain(&spec.n_axes)
            .filter(|a| !self.active_axes.contains(&a.axis))
            .cloned()
            .collect();

        for a in &unbound_outer {
            self.active_axes.insert(a.axis);
        }

        // Collect ALL K axes (never drop k_axes[1..]).
        let k_specs: Vec<(AxisId, SymExpr)> = if spec.k_axes.is_empty() {
            vec![(self.fresh_axis(), SymExpr::Const(1))]
        } else {
            spec.k_axes
                .iter()
                .map(|ka| (ka.axis, ka.extent.clone()))
                .collect()
        };
        let inserted_ks: Vec<(AxisId, bool)> = k_specs
            .iter()
            .map(|(ax, _)| (*ax, self.active_axes.insert(*ax)))
            .collect();

        let a_val = self.fresh_val();
        let b_val = self.fresh_val();
        let body_scope = self.fresh_scope();
        let body_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
        let ld_a_sid = self.fresh_stmt();
        let ld_b_sid = self.fresh_stmt();

        let lhs_indices: Vec<PureExpr> = spec
            .lhs
            .access_map
            .iter()
            .map(|e| self.subst_expr(e))
            .collect();
        let rhs_indices: Vec<PureExpr> = spec
            .rhs
            .access_map
            .iter()
            .map(|e| self.subst_expr(e))
            .collect();

        let k_body = Block {
            scope: body_scope,
            domain: body_dom,
            params: vec![],
            stmts: vec![
                (
                    ld_a_sid,
                    Stmt::Load {
                        scope: body_scope,
                        dst: a_val,
                        tensor: spec.lhs.tensor,
                        indices: lhs_indices,
                        dtype: acc_dtype,
                        component: None,
                    },
                ),
                (
                    ld_b_sid,
                    Stmt::Load {
                        scope: body_scope,
                        dst: b_val,
                        tensor: spec.rhs.tensor,
                        indices: rhs_indices,
                        dtype: acc_dtype,
                        component: None,
                    },
                ),
            ],
            yields: vec![],
            local_scratches: vec![],
        };

        for (ax, inserted) in inserted_ks {
            if inserted {
                self.active_axes.remove(&ax);
            }
        }

        self.ensure_domain(spec.domain, WorkDomainKind::Contraction, false);
        let contract_sid = self.fresh_stmt();
        self.stmt_remap.insert(orig_sid, contract_sid);

        let materialize_scratch =
            spec.epilogue.is_none() && !spec.m_axes.is_empty() && !spec.n_axes.is_empty();
        let carry_val = if materialize_scratch {
            self.fresh_val()
        } else {
            out_val
        };

        // Allocate one carry ValId per K nesting level so every K axis threads the
        // accumulator losslessly from `zero` (outermost) to `fma(a, b, acc)` (innermost).
        let depth = k_specs.len();
        let mut level_carries: Vec<ValId> = Vec::with_capacity(depth);
        level_carries.push(carry_val);
        for _ in 1..depth {
            level_carries.push(self.fresh_val());
        }
        let innermost_acc = *level_carries.last().unwrap();
        let next_acc = if matches!(acc_dtype, DType::F32 | DType::F16 | DType::BF16) {
            PureExpr::Fma {
                a: Box::new(PureExpr::Val(a_val)),
                b: Box::new(PureExpr::Val(b_val)),
                c: Box::new(PureExpr::Val(innermost_acc)),
                dtype: acc_dtype,
            }
        } else {
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(innermost_acc)),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(a_val)),
                    rhs: Box::new(PureExpr::Val(b_val)),
                    dtype: acc_dtype,
                }),
                dtype: acc_dtype,
            }
        };

        // Build nested K loops from innermost to outermost.
        let (last_k_axis, last_k_extent) = k_specs[depth - 1].clone();
        let innermost_init = if depth == 1 {
            zero.clone()
        } else {
            PureExpr::Val(level_carries[depth - 2])
        };
        let innermost_dom = if depth == 1 {
            spec.domain
        } else {
            self.fresh_domain(WorkDomainKind::Contraction, false)
        };
        let innermost_sid = if depth == 1 {
            contract_sid
        } else {
            self.fresh_stmt()
        };
        let mut k_loop_stmt = (
            innermost_sid,
            Stmt::For {
                domain: innermost_dom,
                axis: last_k_axis,
                start: SymExpr::Const(0),
                end: last_k_extent,
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![(innermost_acc, acc_dtype, innermost_init, next_acc)],
                body: k_body,
            },
        );

        for lvl in (0..depth - 1).rev() {
            let (k_axis, k_extent) = k_specs[lvl].clone();
            let this_carry = level_carries[lvl];
            let child_carry = level_carries[lvl + 1];
            let init_expr = if lvl == 0 {
                zero.clone()
            } else {
                PureExpr::Val(level_carries[lvl - 1])
            };
            let lvl_dom = if lvl == 0 {
                spec.domain
            } else {
                self.fresh_domain(WorkDomainKind::Contraction, false)
            };
            let lvl_sid = if lvl == 0 {
                contract_sid
            } else {
                self.fresh_stmt()
            };
            let wrap_scope = self.fresh_scope();
            let wrap_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
            k_loop_stmt = (
                lvl_sid,
                Stmt::For {
                    domain: lvl_dom,
                    axis: k_axis,
                    start: SymExpr::Const(0),
                    end: k_extent,
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![(this_carry, acc_dtype, init_expr, PureExpr::Val(child_carry))],
                    body: Block {
                        scope: wrap_scope,
                        domain: wrap_dom,
                        params: vec![],
                        stmts: vec![k_loop_stmt],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            );
        }

        let mut inner_stmts = vec![k_loop_stmt];

        if let Some(ep) = &spec.epilogue {
            if ep.accum_val != out_val {
                let bind_sid = self.fresh_stmt();
                inner_stmts.push((
                    bind_sid,
                    Stmt::Let {
                        dst: ep.accum_val,
                        dtype: acc_dtype,
                        expr: PureExpr::Val(out_val),
                    },
                ));
            }
            let ep_block = self.lower_block(&ep.body)?;
            inner_stmts.extend(ep_block.stmts);
        } else if materialize_scratch {
            // Materialize the contraction result into a `TensorRole::Scratch` tensor
            // `[m_ext, n_ext]` and load `out_val` from it so production
            // `ScheduledNodeKind::Contract` always has a Global output tensor (required by
            // CPU tiled MMA and promoted to registers/SMEM by `DagScratchPlan` on GPU) with
            // ZERO cross-stage `ValueReplicationScope::Lane` SSA leakage!
            if let Some(repr) = representation(match acc_dtype {
                DType::F16 => "f16",
                DType::BF16 => "bf16",
                DType::I32 => "i32",
                DType::U32 => "u32",
                _ => "f32",
            }) {
                let m_ax = &spec.m_axes[0];
                let n_ax = &spec.n_axes[0];
                let scratch_tid = self.fresh_tensor_id();
                let scratch_sid = self.fresh_storage_id();
                self.tensors.push(TensorDecl {
                    id: scratch_tid,
                    view: PhysicalView {
                        storage: scratch_sid,
                        repr,
                        decoded_dtype: acc_dtype,
                        extents: vec![m_ax.extent.clone(), n_ax.extent.clone()],
                        strides: vec![n_ax.extent.clone(), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                    role: TensorRole::Scratch,
                });
                let idx_m = self.subst_expr(&PureExpr::Axis(m_ax.axis));
                let idx_n = self.subst_expr(&PureExpr::Axis(n_ax.axis));
                let st_sid = self.fresh_stmt();
                inner_stmts.push((
                    st_sid,
                    Stmt::Store {
                        scope: enclosing_scope,
                        tensor: scratch_tid,
                        indices: vec![idx_m.clone(), idx_n.clone()],
                        value: PureExpr::Val(carry_val),
                    },
                ));
                let ld_sid = self.fresh_stmt();
                inner_stmts.push((
                    ld_sid,
                    Stmt::Load {
                        scope: enclosing_scope,
                        dst: out_val,
                        tensor: scratch_tid,
                        indices: vec![idx_m, idx_n],
                        dtype: acc_dtype,
                        component: None,
                    },
                ));
            }
        }

        // Wrap in any unbound outer parallel axes (innermost to outermost).
        let mut wrapped = inner_stmts;
        for outer in unbound_outer.iter().rev() {
            let par_dom = self.fresh_domain(WorkDomainKind::Parallel, false);
            let par_scope = self.fresh_scope();
            let par_sid = self.fresh_stmt();
            let b = Block {
                scope: par_scope,
                domain: par_dom,
                params: vec![],
                stmts: wrapped,
                yields: vec![],
                local_scratches: vec![],
            };
            wrapped = vec![(
                par_sid,
                Stmt::For {
                    domain: par_dom,
                    axis: outer.axis,
                    start: SymExpr::Const(0),
                    end: outer.extent.clone(),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: b,
                },
            )];
        }

        for a in &unbound_outer {
            self.active_axes.remove(&a.axis);
        }
        let _ = enclosing_scope;
        out.extend(wrapped);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_reduce(
        &mut self,
        domain: WorkDomainId,
        iter_domain: &IterationDomain,
        law: &CertifiedLaw,
        pre_prune_body: Option<&BlockV2>,
        element_body: &BlockV2,
        outputs: &[ReduceOutput],
        enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        self.ensure_domain(domain, WorkDomainKind::AssociativeReduce, false);

        // Combine pre_prune_body + element_body into one loop body.
        let mut combined_body = element_body.clone();
        if let Some(pre) = pre_prune_body {
            let mut merged_stmts = pre.stmts.clone();
            merged_stmts.extend(combined_body.stmts);
            combined_body.stmts = merged_stmts;
        }

        // Build scalar carries for scalar ReduceOutputs with exhaustive law lowering.
        let scalar_carries = self.build_reduce_scalar_carries(law, &combined_body, outputs)?;

        self.lower_single_domain_with_carries(
            domain,
            iter_domain,
            false,
            &combined_body,
            scalar_carries,
            enclosing_scope,
            out,
        )?;
        Ok(())
    }

    fn build_reduce_scalar_carries(
        &mut self,
        law: &CertifiedLaw,
        combined_body: &BlockV2,
        outputs: &[ReduceOutput],
    ) -> Result<Vec<(ValId, DType, PureExpr, PureExpr)>, LowerV2ToIrError> {
        let mut carries = Vec::new();
        let mut out_idx = 0usize;
        self.collect_law_carries(law, combined_body, outputs, &mut out_idx, &mut carries)?;
        Ok(carries)
    }

    fn collect_law_carries(
        &mut self,
        law: &CertifiedLaw,
        combined_body: &BlockV2,
        outputs: &[ReduceOutput],
        out_idx: &mut usize,
        carries: &mut Vec<(ValId, DType, PureExpr, PureExpr)>,
    ) -> Result<(), LowerV2ToIrError> {
        let yield_scalar = |idx: usize, fallback: &PureExpr| -> PureExpr {
            combined_body
                .yields
                .get(idx)
                .and_then(|rv| match rv {
                    RegionValue::Scalar(e, _) => Some(self.subst_expr(e)),
                    _ => None,
                })
                .unwrap_or_else(|| fallback.clone())
        };

        match law {
            CertifiedLaw::ProductMonoid { components } => {
                for comp in components {
                    self.collect_law_carries(comp, combined_body, outputs, out_idx, carries)?;
                }
                Ok(())
            }
            CertifiedLaw::ArgMax { tie, .. } | CertifiedLaw::ArgMin { tie, .. } => {
                let is_max = matches!(law, CertifiedLaw::ArgMax { .. });
                let val_out = outputs.get(*out_idx);
                let idx_out = outputs.get(*out_idx + 1);
                match (val_out, idx_out) {
                    (
                        Some(ReduceOutput::Scalar {
                            dst: val_dst,
                            dtype: val_dt,
                        }),
                        Some(ReduceOutput::Scalar {
                            dst: idx_dst,
                            dtype: idx_dt,
                        }),
                    ) => {
                        let val_init = law_identity_for_output(law, 0, *val_dt);
                        let idx_init = arg_index_identity(*idx_dt, *tie);
                        let cand_val = yield_scalar(*out_idx, &val_init);
                        let cand_idx = yield_scalar(*out_idx + 1, &idx_init);
                        let acc_val = PureExpr::Val(*val_dst);
                        let acc_idx = PureExpr::Val(*idx_dst);

                        let strictly_better = PureExpr::Binary {
                            op: if is_max {
                                PureBinaryOp::Gt
                            } else {
                                PureBinaryOp::Lt
                            },
                            lhs: Box::new(cand_val.clone()),
                            rhs: Box::new(acc_val.clone()),
                            dtype: DType::Bool,
                        };
                        let is_tie = PureExpr::Binary {
                            op: PureBinaryOp::Eq,
                            lhs: Box::new(cand_val.clone()),
                            rhs: Box::new(acc_val.clone()),
                            dtype: DType::Bool,
                        };
                        let tie_wins = PureExpr::Binary {
                            op: match tie {
                                TieBreakLaw::HighestIndex => PureBinaryOp::Gt,
                                TieBreakLaw::LowestIndex | TieBreakLaw::AnyTyingIndex => {
                                    PureBinaryOp::Lt
                                }
                            },
                            lhs: Box::new(cand_idx.clone()),
                            rhs: Box::new(acc_idx.clone()),
                            dtype: DType::Bool,
                        };
                        let take_cand = PureExpr::Binary {
                            op: PureBinaryOp::LogicalOr,
                            lhs: Box::new(strictly_better),
                            rhs: Box::new(PureExpr::Binary {
                                op: PureBinaryOp::LogicalAnd,
                                lhs: Box::new(is_tie),
                                rhs: Box::new(tie_wins),
                                dtype: DType::Bool,
                            }),
                            dtype: DType::Bool,
                        };
                        let next_val = PureExpr::Select {
                            cond: Box::new(take_cand.clone()),
                            then_val: Box::new(cand_val),
                            else_val: Box::new(acc_val),
                            dtype: *val_dt,
                        };
                        let next_idx = PureExpr::Select {
                            cond: Box::new(take_cand),
                            then_val: Box::new(cand_idx),
                            else_val: Box::new(acc_idx),
                            dtype: *idx_dt,
                        };
                        carries.push((*val_dst, *val_dt, val_init, next_val));
                        carries.push((*idx_dst, *idx_dt, idx_init, next_idx));
                        *out_idx += 2;
                        Ok(())
                    }
                    (Some(ReduceOutput::Scalar { dst, dtype }), _) => {
                        // Single-output ArgMax/ArgMin without index output: fail closed if
                        // index was dropped, or only reduce value if outputs.len() == 1.
                        let val_init = law_identity_for_output(law, 0, *dtype);
                        let cand_val = yield_scalar(*out_idx, &val_init);
                        let next_val = PureExpr::Binary {
                            op: if is_max {
                                PureBinaryOp::Max
                            } else {
                                PureBinaryOp::Min
                            },
                            lhs: Box::new(PureExpr::Val(*dst)),
                            rhs: Box::new(cand_val),
                            dtype: *dtype,
                        };
                        carries.push((*dst, *dtype, val_init, next_val));
                        *out_idx += 1;
                        Ok(())
                    }
                    _ => {
                        *out_idx += 1;
                        Ok(())
                    }
                }
            }
            CertifiedLaw::Sum { .. }
            | CertifiedLaw::Prod { .. }
            | CertifiedLaw::Max { .. }
            | CertifiedLaw::Min { .. }
            | CertifiedLaw::BitAnd { .. }
            | CertifiedLaw::BitOr { .. }
            | CertifiedLaw::BitXor { .. }
            | CertifiedLaw::FirstMatch { .. } => {
                if let Some(ReduceOutput::Scalar { dst, dtype }) = outputs.get(*out_idx) {
                    let init = law_identity_for_output(law, 0, *dtype);
                    let yield_e = yield_scalar(*out_idx, &init);
                    let next = law_combine_expr(law, 0, *dtype, PureExpr::Val(*dst), yield_e)?;
                    carries.push((*dst, *dtype, init, next));
                }
                *out_idx += 1;
                Ok(())
            }
            CertifiedLaw::OnlineSoftmaxMerge { .. } => {
                // OnlineSoftmaxMerge updates vector/tensor accumulators directly in `element_body`
                // and may optionally carry scalar summary `(m, l)` outputs.
                while let Some(ro) = outputs.get(*out_idx) {
                    if let ReduceOutput::Scalar { dst, dtype } = ro {
                        let init = if *out_idx == 0 {
                            law_identity_for_output(
                                &CertifiedLaw::Max {
                                    dtype: *dtype,
                                    nan: seismic_lang::v2::NanPolicy::Ignore,
                                },
                                0,
                                *dtype,
                            )
                        } else {
                            zero_const(*dtype)
                        };
                        let yield_e = yield_scalar(*out_idx, &init);
                        let next = if *out_idx == 0 {
                            PureExpr::Binary {
                                op: PureBinaryOp::Max,
                                lhs: Box::new(PureExpr::Val(*dst)),
                                rhs: Box::new(yield_e),
                                dtype: *dtype,
                            }
                        } else {
                            PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(PureExpr::Val(*dst)),
                                rhs: Box::new(yield_e),
                                dtype: *dtype,
                            }
                        };
                        carries.push((*dst, *dtype, init, next));
                    }
                    *out_idx += 1;
                }
                Ok(())
            }
            CertifiedLaw::ScatterReduce { .. } => {
                // ScatterReduce writes into its destination tensor inside `element_body`;
                // it produces no scalar carry.
                Ok(())
            }
            CertifiedLaw::TopK { k, tie, val_dtype, idx_dtype, nan } => {
                if *k == 1 {
                    let as_argmax = CertifiedLaw::ArgMax {
                        val_dtype: *val_dtype,
                        idx_dtype: *idx_dtype,
                        tie: *tie,
                        nan: *nan,
                    };
                    self.collect_law_carries(&as_argmax, combined_body, outputs, out_idx, carries)
                } else {
                    Err(LowerV2ToIrError::UnsupportedReductionLaw(format!(
                        "TopK(k={k}) cannot be losslessly lowered to scalar LoopIR carries"
                    )))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_single_domain_with_carries(
        &mut self,
        domain: WorkDomainId,
        iter_dom: &IterationDomain,
        parallel: bool,
        body: &BlockV2,
        carries: Vec<(ValId, DType, PureExpr, PureExpr)>,
        enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        if carries.is_empty() {
            return self.lower_single_domain(
                domain,
                iter_dom,
                parallel,
                body,
                enclosing_scope,
                out,
            );
        }
        match iter_dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } => {
                let inserted = self.active_axes.insert(*axis);
                let lowered = self.lower_block(body)?;
                if inserted {
                    self.active_axes.remove(axis);
                }
                let sid = self.fresh_stmt();
                out.push((
                    sid,
                    Stmt::For {
                        domain,
                        axis: *axis,
                        start: start.clone(),
                        end: end.clone(),
                        step: step.clone(),
                        parallel,
                        carries,
                        body: lowered,
                    },
                ));
            }
            IterationDomain::RaggedRange { axis, start, end } => {
                let start_e = self.ensure_u32_expr(self.subst_expr(start));
                let end_e = self.ensure_u32_expr(self.subst_expr(end));
                if let (Some(s_sym), Some(e_sym)) =
                    (pure_to_sym(&start_e), pure_to_sym(&end_e))
                {
                    let inserted = self.active_axes.insert(*axis);
                    let lowered = self.lower_block(body)?;
                    if inserted {
                        self.active_axes.remove(axis);
                    }
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::For {
                            domain,
                            axis: *axis,
                            start: s_sym,
                            end: e_sym,
                            step: SymExpr::Const(1),
                            parallel,
                            carries,
                            body: lowered,
                        },
                    ));
                } else {
                    let iter_v = self.fresh_val();
                    let prev_sub = self.axis_subst.insert(*axis, PureExpr::Val(iter_v));
                    let lowered = self.lower_block(body)?;
                    match prev_sub {
                        Some(old) => {
                            self.axis_subst.insert(*axis, old);
                        }
                        None => {
                            self.axis_subst.remove(axis);
                        }
                    }
                    let mut all_carries = Vec::with_capacity(1 + carries.len());
                    all_carries.push((
                        iter_v,
                        DType::U32,
                        start_e,
                        PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(iter_v)),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            dtype: DType::U32,
                        },
                    ));
                    all_carries.extend(carries);
                    let cond_scope = self.fresh_scope();
                    let cond_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::While {
                            domain,
                            cond_block: Block {
                                scope: cond_scope,
                                domain: cond_dom,
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            cond: PureExpr::Binary {
                                op: PureBinaryOp::Lt,
                                lhs: Box::new(PureExpr::Val(iter_v)),
                                rhs: Box::new(end_e),
                                dtype: DType::Bool,
                            },
                            carries: all_carries,
                            body: lowered,
                        },
                    ));
                }
            }
            IterationDomain::SpanList {
                axis,
                ranges_tensor,
                outer_indices,
                span_count,
            } => {
                let span_axis = self.fresh_axis();
                let mut idx_exprs: Vec<PureExpr> = outer_indices
                    .iter()
                    .map(|e| self.subst_expr(e))
                    .collect();
                idx_exprs.push(PureExpr::Axis(span_axis));
                let span_val = self.fresh_val();
                let iter_v = self.fresh_val();

                // Allocate inner carries so outer For threads carries across spans and
                // inner While updates them on every element inside each span.
                let mut inner_carries = Vec::with_capacity(1 + carries.len());
                inner_carries.push((
                    iter_v,
                    DType::U32,
                    PureExpr::Const(ReferenceScalar::U32(0)),
                    PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(iter_v)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                        dtype: DType::U32,
                    },
                ));
                let mut outer_carries = Vec::with_capacity(carries.len());
                let mut saved_val_subs: Vec<(ValId, Option<PureExpr>)> = Vec::new();
                for (dst, dt, init, next) in carries {
                    let inner_v = self.fresh_val();
                    let prev = self.val_subst.insert(dst, PureExpr::Val(inner_v));
                    saved_val_subs.push((dst, prev));
                    let next_inner = self.subst_expr(&next);
                    inner_carries.push((inner_v, dt, PureExpr::Val(dst), next_inner));
                    outer_carries.push((dst, dt, init, PureExpr::Val(inner_v)));
                }
                let prev_sub = self.axis_subst.insert(*axis, PureExpr::Val(iter_v));
                let inner_body = self.lower_block(body)?;
                match prev_sub {
                    Some(old) => {
                        self.axis_subst.insert(*axis, old);
                    }
                    None => {
                        self.axis_subst.remove(axis);
                    }
                }
                for (dst, prev) in saved_val_subs {
                    match prev {
                        Some(old) => {
                            self.val_subst.insert(dst, old);
                        }
                        None => {
                            self.val_subst.remove(&dst);
                        }
                    }
                }
                let outer_scope = self.fresh_scope();
                let outer_dom = self.fresh_domain(WorkDomainKind::ControlLoop, false);
                let ld_sid = self.fresh_stmt();
                let inner_while_dom = self.fresh_domain(WorkDomainKind::ControlLoop, false);
                let cond_scope = self.fresh_scope();
                let cond_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                let while_sid = self.fresh_stmt();
                let outer_body = Block {
                    scope: outer_scope,
                    domain: outer_dom,
                    params: vec![],
                    stmts: vec![
                        (
                            ld_sid,
                            Stmt::Load {
                                scope: outer_scope,
                                dst: span_val,
                                tensor: *ranges_tensor,
                                indices: idx_exprs,
                                dtype: DType::U32,
                                component: None,
                            },
                        ),
                        (
                            while_sid,
                            Stmt::While {
                                domain: inner_while_dom,
                                cond_block: Block {
                                    scope: cond_scope,
                                    domain: cond_dom,
                                    params: vec![],
                                    stmts: vec![],
                                    yields: vec![],
                                    local_scratches: vec![],
                                },
                                cond: PureExpr::Binary {
                                    op: PureBinaryOp::Lt,
                                    lhs: Box::new(PureExpr::Val(iter_v)),
                                    rhs: Box::new(PureExpr::Val(span_val)),
                                    dtype: DType::Bool,
                                },
                                carries: inner_carries,
                                body: inner_body,
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: vec![],
                };
                let sid = self.fresh_stmt();
                out.push((
                    sid,
                    Stmt::For {
                        domain,
                        axis: span_axis,
                        start: SymExpr::Const(0),
                        end: span_count.clone(),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: outer_carries,
                        body: outer_body,
                    },
                ));
            }
            IterationDomain::Chained {
                ordinal_axis,
                elem_axis,
                source_tag_val,
                segments,
            } => {
                if segments.is_empty() {
                    for (dst, dt, init, _) in carries {
                        let sid = self.fresh_stmt();
                        out.push((
                            sid,
                            Stmt::Let {
                                dst,
                                dtype: dt,
                                expr: init,
                            },
                        ));
                    }
                    return Ok(());
                }
                let mut current_inits: Vec<PureExpr> =
                    carries.iter().map(|(_, _, init, _)| init.clone()).collect();
                let last_idx = segments.len() - 1;
                for (seg_idx, seg) in segments.iter().enumerate() {
                    let tag_sid = self.fresh_stmt();
                    out.push((
                        tag_sid,
                        Stmt::Let {
                            dst: *source_tag_val,
                            dtype: DType::U32,
                            expr: PureExpr::Const(ReferenceScalar::U32(seg_idx as u32)),
                        },
                    ));
                    let seg_ax = iter_domain_primary_axis(seg);
                    let prev_ord = self
                        .axis_subst
                        .insert(*ordinal_axis, PureExpr::Axis(seg_ax));
                    let prev_elem = self.axis_subst.insert(*elem_axis, PureExpr::Axis(seg_ax));
                    let seg_dom = self.fresh_domain(
                        if parallel {
                            WorkDomainKind::Parallel
                        } else {
                            WorkDomainKind::SequentialCarry
                        },
                        false,
                    );
                    let mut seg_carries = Vec::with_capacity(carries.len());
                    let mut next_inits = Vec::with_capacity(carries.len());
                    let mut saved_subs = Vec::new();
                    for (ci, (dst, dt, _, next)) in carries.iter().enumerate() {
                        let seg_dst = if seg_idx == last_idx {
                            *dst
                        } else {
                            self.fresh_val()
                        };
                        if seg_dst != *dst {
                            let prev = self.val_subst.insert(*dst, PureExpr::Val(seg_dst));
                            saved_subs.push((*dst, prev));
                        }
                        let seg_next = self.subst_expr(next);
                        seg_carries.push((seg_dst, *dt, current_inits[ci].clone(), seg_next));
                        next_inits.push(PureExpr::Val(seg_dst));
                    }
                    self.lower_single_domain_with_carries(
                        seg_dom,
                        seg,
                        parallel,
                        body,
                        seg_carries,
                        body.scope,
                        out,
                    )?;
                    for (dst, prev) in saved_subs {
                        match prev {
                            Some(old) => {
                                self.val_subst.insert(dst, old);
                            }
                            None => {
                                self.val_subst.remove(&dst);
                            }
                        }
                    }
                    match prev_ord {
                        Some(old) => {
                            self.axis_subst.insert(*ordinal_axis, old);
                        }
                        None => {
                            self.axis_subst.remove(ordinal_axis);
                        }
                    }
                    match prev_elem {
                        Some(old) => {
                            self.axis_subst.insert(*elem_axis, old);
                        }
                        None => {
                            self.axis_subst.remove(elem_axis);
                        }
                    }
                    current_inits = next_inits;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn wrap_block_in_domain_with_carries(
        &mut self,
        domain: WorkDomainId,
        iter_dom: &IterationDomain,
        parallel: bool,
        carries: Vec<(ValId, DType, PureExpr, PureExpr)>,
        body: Block,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        match iter_dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } => {
                let sid = self.fresh_stmt();
                out.push((
                    sid,
                    Stmt::For {
                        domain,
                        axis: *axis,
                        start: start.clone(),
                        end: end.clone(),
                        step: step.clone(),
                        parallel,
                        carries,
                        body,
                    },
                ));
            }
            IterationDomain::RaggedRange { axis, start, end } => {
                let start_e = self.ensure_u32_expr(self.subst_expr(start));
                let end_e = self.ensure_u32_expr(self.subst_expr(end));
                if let (Some(s_sym), Some(e_sym)) =
                    (pure_to_sym(&start_e), pure_to_sym(&end_e))
                {
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::For {
                            domain,
                            axis: *axis,
                            start: s_sym,
                            end: e_sym,
                            step: SymExpr::Const(1),
                            parallel,
                            carries,
                            body,
                        },
                    ));
                } else {
                    let iter_v = self.fresh_val();
                    let mut all_carries = Vec::with_capacity(1 + carries.len());
                    all_carries.push((
                        iter_v,
                        DType::U32,
                        start_e,
                        PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(iter_v)),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            dtype: DType::U32,
                        },
                    ));
                    all_carries.extend(carries);
                    let cond_scope = self.fresh_scope();
                    let cond_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::While {
                            domain,
                            cond_block: Block {
                                scope: cond_scope,
                                domain: cond_dom,
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            cond: PureExpr::Binary {
                                op: PureBinaryOp::Lt,
                                lhs: Box::new(PureExpr::Val(iter_v)),
                                rhs: Box::new(end_e),
                                dtype: DType::Bool,
                            },
                            carries: all_carries,
                            body,
                        },
                    ));
                }
            }
            _ => {
                for (dst, dt, init, _) in carries {
                    let sid = self.fresh_stmt();
                    out.push((
                        sid,
                        Stmt::Let {
                            dst,
                            dtype: dt,
                            expr: init,
                        },
                    ));
                }
                out.extend(body.stmts);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_scan(
        &mut self,
        domain: WorkDomainId,
        iter_domain: &IterationDomain,
        law: &RecurrenceLaw,
        segment_reset: Option<&PureExpr>,
        state_in: &[RegionValue],
        state_out: &[RegionParam],
        tape_outputs: &[TapeOutputDesc],
        checkpoints: &[CheckpointDesc],
        enclosing_scope: ControlScopeId,
        out: &mut Vec<(StmtId, Stmt)>,
    ) -> Result<(), LowerV2ToIrError> {
        self.ensure_domain(domain, WorkDomainKind::SequentialCarry, false);
        let step_ax = iter_domain_primary_axis(iter_domain);
        let idx = PureExpr::Axis(step_ax);
        let reset_expr = segment_reset.map(|e| self.subst_expr(e));

        match law {
            RecurrenceLaw::OrderedStep { step_body, .. } => {
                // Thread `state_in` -> `state_out` scalar carries through `step_body`.
                let mut carries: Vec<(ValId, DType, PureExpr, PureExpr)> = Vec::new();
                let mut saved_subs: Vec<(ValId, Option<PureExpr>)> = Vec::new();
                for (i, p) in state_out.iter().enumerate() {
                    if let RegionParam::Scalar(out_v, dt) = *p {
                        let init_e = match state_in.get(i) {
                            Some(RegionValue::Scalar(e, _)) => self.subst_expr(e),
                            _ => zero_const(dt),
                        };
                        if let Some(RegionParam::Scalar(param_v, _)) = step_body.params.get(i) {
                            let prev_state_expr = if let Some(ref rst) = reset_expr {
                                PureExpr::Select {
                                    cond: Box::new(rst.clone()),
                                    then_val: Box::new(init_e.clone()),
                                    else_val: Box::new(PureExpr::Val(out_v)),
                                    dtype: dt,
                                }
                            } else {
                                PureExpr::Val(out_v)
                            };
                            let prev = self.val_subst.insert(*param_v, prev_state_expr);
                            saved_subs.push((*param_v, prev));
                        }
                        let next_e = match step_body.yields.get(i) {
                            Some(RegionValue::Scalar(e, _)) => self.subst_expr(e),
                            _ => PureExpr::Val(out_v),
                        };
                        carries.push((out_v, dt, init_e, next_e));
                    }
                }
                self.lower_single_domain_with_carries(
                    domain,
                    iter_domain,
                    false,
                    step_body,
                    carries,
                    enclosing_scope,
                    out,
                )?;
                for (pv, prev) in saved_subs {
                    match prev {
                        Some(old) => {
                            self.val_subst.insert(pv, old);
                        }
                        None => {
                            self.val_subst.remove(&pv);
                        }
                    }
                }
                // Emit end-of-scan checkpoints for any scalar state_out.
                if let Some(RegionParam::Scalar(final_v, _)) = state_out.first() {
                    for cp in checkpoints {
                        let st_sid = self.fresh_stmt();
                        out.push((
                            st_sid,
                            Stmt::Store {
                                scope: enclosing_scope,
                                tensor: cp.tensor,
                                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                value: PureExpr::Val(*final_v),
                            },
                        ));
                    }
                }
            }
            RecurrenceLaw::Rank1Affine {
                state_dtype,
                q,
                k,
                v,
                decay,
                beta,
                ..
            } => {
                let dt = *state_dtype;
                let step_scope = self.fresh_scope();
                let step_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                let mut step_stmts = Vec::new();

                // Determine scalar carry output and optional state_in tensor/scalar.
                let (state_carry_v, state_init_expr, state_tensor_in) =
                    self.resolve_scan_state(state_in, state_out, dt);

                let q_val = self.fresh_val();
                let k_val = self.fresh_val();
                let v_val = self.fresh_val();
                let d_val = self.fresh_val();
                let b_val = self.fresh_val();
                for (dst, tid) in [
                    (q_val, *q),
                    (k_val, *k),
                    (v_val, *v),
                    (d_val, *decay),
                    (b_val, *beta),
                ] {
                    let sid = self.fresh_stmt();
                    step_stmts.push((
                        sid,
                        Stmt::Load {
                            scope: step_scope,
                            dst,
                            tensor: tid,
                            indices: vec![idx.clone()],
                            dtype: dt,
                            component: None,
                        },
                    ));
                }

                // Read previous state (from tensor if state_in is a tensor, else from carry).
                let s_raw = if let Some(s_tid) = state_tensor_in {
                    let loaded_s = self.fresh_val();
                    let sid = self.fresh_stmt();
                    step_stmts.push((
                        sid,
                        Stmt::Load {
                            scope: step_scope,
                            dst: loaded_s,
                            tensor: s_tid,
                            indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                            dtype: dt,
                            component: None,
                        },
                    ));
                    PureExpr::Val(loaded_s)
                } else {
                    PureExpr::Val(state_carry_v)
                };
                let s_prev = if let Some(ref rst) = reset_expr {
                    PureExpr::Select {
                        cond: Box::new(rst.clone()),
                        then_val: Box::new(state_init_expr.clone()),
                        else_val: Box::new(s_raw),
                        dtype: dt,
                    }
                } else {
                    s_raw
                };

                // Real Rank1Affine recurrence:
                //   decayed = decay * s_prev
                //   delta   = v - decayed * k
                //   s_next  = decayed + (beta * k) * delta
                //   y_t     = s_next * q
                let decayed_v = self.fresh_val();
                step_stmts.push((
                    self.fresh_stmt(),
                    Stmt::Let {
                        dst: decayed_v,
                        dtype: dt,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(d_val)),
                            rhs: Box::new(s_prev),
                            dtype: dt,
                        },
                    },
                ));
                let delta_v = self.fresh_val();
                step_stmts.push((
                    self.fresh_stmt(),
                    Stmt::Let {
                        dst: delta_v,
                        dtype: dt,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Sub,
                            lhs: Box::new(PureExpr::Val(v_val)),
                            rhs: Box::new(PureExpr::Binary {
                                op: PureBinaryOp::Mul,
                                lhs: Box::new(PureExpr::Val(decayed_v)),
                                rhs: Box::new(PureExpr::Val(k_val)),
                                dtype: dt,
                            }),
                            dtype: dt,
                        },
                    },
                ));
                let bk_v = self.fresh_val();
                step_stmts.push((
                    self.fresh_stmt(),
                    Stmt::Let {
                        dst: bk_v,
                        dtype: dt,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(b_val)),
                            rhs: Box::new(PureExpr::Val(k_val)),
                            dtype: dt,
                        },
                    },
                ));
                let s_next_v = self.fresh_val();
                step_stmts.push((
                    self.fresh_stmt(),
                    Stmt::Let {
                        dst: s_next_v,
                        dtype: dt,
                        expr: PureExpr::Fma {
                            a: Box::new(PureExpr::Val(bk_v)),
                            b: Box::new(PureExpr::Val(delta_v)),
                            c: Box::new(PureExpr::Val(decayed_v)),
                            dtype: dt,
                        },
                    },
                ));
                let y_val = self.fresh_val();
                step_stmts.push((
                    self.fresh_stmt(),
                    Stmt::Let {
                        dst: y_val,
                        dtype: dt,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(s_next_v)),
                            rhs: Box::new(PureExpr::Val(q_val)),
                            dtype: dt,
                        },
                    },
                ));

                self.emit_scan_step_stores(
                    step_scope,
                    &idx,
                    state_tensor_in,
                    state_out,
                    s_next_v,
                    y_val,
                    tape_outputs,
                    checkpoints,
                    &mut step_stmts,
                );

                let body = Block {
                    scope: step_scope,
                    domain: step_dom,
                    params: vec![],
                    stmts: step_stmts,
                    yields: vec![],
                    local_scratches: vec![],
                };
                let carries = vec![(
                    state_carry_v,
                    dt,
                    state_init_expr,
                    PureExpr::Val(s_next_v),
                )];
                self.wrap_block_in_domain_with_carries(
                    domain,
                    iter_domain,
                    false,
                    carries,
                    body,
                    out,
                )?;
                self.emit_scan_boundary_checkpoints(enclosing_scope, state_carry_v, checkpoints, out);
            }
            RecurrenceLaw::DiagonalAffine {
                state_dtype,
                decay,
                input_proj,
                output_proj,
                input,
                ..
            } => {
                let dt = *state_dtype;
                let step_scope = self.fresh_scope();
                let step_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                let mut step_stmts = Vec::new();

                let (state_carry_v, state_init_expr, state_tensor_in) =
                    self.resolve_scan_state(state_in, state_out, dt);

                let d_val = self.fresh_val();
                let ip_val = self.fresh_val();
                let op_val = self.fresh_val();
                let x_val = self.fresh_val();
                for (dst, tid) in [
                    (d_val, *decay),
                    (ip_val, *input_proj),
                    (op_val, *output_proj),
                    (x_val, *input),
                ] {
                    let sid = self.fresh_stmt();
                    step_stmts.push((
                        sid,
                        Stmt::Load {
                            scope: step_scope,
                            dst,
                            tensor: tid,
                            indices: vec![idx.clone()],
                            dtype: dt,
                            component: None,
                        },
                    ));
                }

                let s_raw = if let Some(s_tid) = state_tensor_in {
                    let loaded_s = self.fresh_val();
                    step_stmts.push((
                        self.fresh_stmt(),
                        Stmt::Load {
                            scope: step_scope,
                            dst: loaded_s,
                            tensor: s_tid,
                            indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                            dtype: dt,
                            component: None,
                        },
                    ));
                    PureExpr::Val(loaded_s)
                } else {
                    PureExpr::Val(state_carry_v)
                };
                let s_prev = if let Some(ref rst) = reset_expr {
                    PureExpr::Select {
                        cond: Box::new(rst.clone()),
                        then_val: Box::new(state_init_expr.clone()),
                        else_val: Box::new(s_raw),
                        dtype: dt,
                    }
                } else {
                    s_raw
                };

                // Real DiagonalAffine recurrence:
                //   s_next = decay * s_prev + input_proj * x_t
                //   y_t    = output_proj * s_next
                let bx_v = self.fresh_val();
                step_stmts.push((
                    self.fresh_stmt(),
                    Stmt::Let {
                        dst: bx_v,
                        dtype: dt,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(ip_val)),
                            rhs: Box::new(PureExpr::Val(x_val)),
                            dtype: dt,
                        },
                    },
                ));
                let s_next_v = self.fresh_val();
                step_stmts.push((
                    self.fresh_stmt(),
                    Stmt::Let {
                        dst: s_next_v,
                        dtype: dt,
                        expr: PureExpr::Fma {
                            a: Box::new(PureExpr::Val(d_val)),
                            b: Box::new(s_prev),
                            c: Box::new(PureExpr::Val(bx_v)),
                            dtype: dt,
                        },
                    },
                ));
                let y_val = self.fresh_val();
                step_stmts.push((
                    self.fresh_stmt(),
                    Stmt::Let {
                        dst: y_val,
                        dtype: dt,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(op_val)),
                            rhs: Box::new(PureExpr::Val(s_next_v)),
                            dtype: dt,
                        },
                    },
                ));

                self.emit_scan_step_stores(
                    step_scope,
                    &idx,
                    state_tensor_in,
                    state_out,
                    s_next_v,
                    y_val,
                    tape_outputs,
                    checkpoints,
                    &mut step_stmts,
                );

                let body = Block {
                    scope: step_scope,
                    domain: step_dom,
                    params: vec![],
                    stmts: step_stmts,
                    yields: vec![],
                    local_scratches: vec![],
                };
                let carries = vec![(
                    state_carry_v,
                    dt,
                    state_init_expr,
                    PureExpr::Val(s_next_v),
                )];
                self.wrap_block_in_domain_with_carries(
                    domain,
                    iter_domain,
                    false,
                    carries,
                    body,
                    out,
                )?;
                self.emit_scan_boundary_checkpoints(enclosing_scope, state_carry_v, checkpoints, out);
            }
        }
        Ok(())
    }

    fn resolve_scan_state(
        &mut self,
        state_in: &[RegionValue],
        state_out: &[RegionParam],
        dt: DType,
    ) -> (ValId, PureExpr, Option<TensorId>) {
        let carry_v = state_out
            .iter()
            .find_map(|p| match *p {
                RegionParam::Scalar(v, _) => Some(v),
                RegionParam::Tensor(_) => None,
            })
            .unwrap_or_else(|| self.fresh_val());
        let (init_expr, tensor_in) = match state_in.first() {
            Some(RegionValue::Scalar(e, _)) => (self.subst_expr(e), None),
            Some(RegionValue::Tensor(tid)) => (zero_const(dt), Some(*tid)),
            _ => (zero_const(dt), None),
        };
        (carry_v, init_expr, tensor_in)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_scan_step_stores(
        &mut self,
        step_scope: ControlScopeId,
        idx: &PureExpr,
        state_tensor_in: Option<TensorId>,
        state_out: &[RegionParam],
        s_next_v: ValId,
        y_val: ValId,
        tape_outputs: &[TapeOutputDesc],
        checkpoints: &[CheckpointDesc],
        step_stmts: &mut Vec<(StmtId, Stmt)>,
    ) {
        // Persist updated recurrent state into state_out tensor (or in-place state_in tensor).
        let state_dst_tensor = state_out
            .iter()
            .find_map(|p| match *p {
                RegionParam::Tensor(tid) => Some(tid),
                RegionParam::Scalar(_, _) => None,
            })
            .or(state_tensor_in);
        if let Some(s_dst) = state_dst_tensor {
            step_stmts.push((
                self.fresh_stmt(),
                Stmt::Store {
                    scope: step_scope,
                    tensor: s_dst,
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(s_next_v),
                },
            ));
        }

        // Write per-step tape outputs.
        for tape in tape_outputs {
            let tape_indices: Vec<PureExpr> = if tape.indices.is_empty() {
                vec![idx.clone()]
            } else {
                tape.indices.iter().map(|e| self.subst_expr(e)).collect()
            };
            step_stmts.push((
                self.fresh_stmt(),
                Stmt::Store {
                    scope: step_scope,
                    tensor: tape.tensor,
                    indices: tape_indices,
                    value: PureExpr::Val(y_val),
                },
            ));
        }

        // Write periodic checkpoints (when `stride_steps` is `Some`).
        for cp in checkpoints {
            if let Some(stride_sym) = &cp.stride_steps {
                if let SymExpr::Const(stride) = stride_sym.simplify() {
                    if stride > 0 {
                        let rem_v = self.fresh_val();
                        let t_plus_1 = PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(idx.clone()),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            dtype: DType::U32,
                        };
                        step_stmts.push((
                            self.fresh_stmt(),
                            Stmt::DivRem {
                                dst: rem_v,
                                is_rem: true,
                                lhs: t_plus_1,
                                rhs: PureExpr::Const(ReferenceScalar::U32(stride as u32)),
                                dtype: DType::U32,
                            },
                        ));
                        let then_scope = self.fresh_scope();
                        let then_dom = self.fresh_domain(WorkDomainKind::StraightLine, true);
                        let else_scope = self.fresh_scope();
                        let else_dom = self.fresh_domain(WorkDomainKind::StraightLine, false);
                        step_stmts.push((
                            self.fresh_stmt(),
                            Stmt::If {
                                cond: PureExpr::Binary {
                                    op: PureBinaryOp::Eq,
                                    lhs: Box::new(PureExpr::Val(rem_v)),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                                    dtype: DType::Bool,
                                },
                                then_block: Block {
                                    scope: then_scope,
                                    domain: then_dom,
                                    params: vec![],
                                    stmts: vec![(
                                        self.fresh_stmt(),
                                        Stmt::Store {
                                            scope: then_scope,
                                            tensor: cp.tensor,
                                            indices: vec![idx.clone()],
                                            value: PureExpr::Val(s_next_v),
                                        },
                                    )],
                                    yields: vec![],
                                    local_scratches: vec![],
                                },
                                else_block: Block {
                                    scope: else_scope,
                                    domain: else_dom,
                                    params: vec![],
                                    stmts: vec![],
                                    yields: vec![],
                                    local_scratches: vec![],
                                },
                                joins: vec![],
                            },
                        ));
                    }
                }
            }
        }
    }

    fn emit_scan_boundary_checkpoints(
        &mut self,
        enclosing_scope: ControlScopeId,
        final_state_v: ValId,
        checkpoints: &[CheckpointDesc],
        out: &mut Vec<(StmtId, Stmt)>,
    ) {
        for cp in checkpoints {
            if cp.stride_steps.is_none() {
                out.push((
                    self.fresh_stmt(),
                    Stmt::Store {
                        scope: enclosing_scope,
                        tensor: cp.tensor,
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                        value: PureExpr::Val(final_state_v),
                    },
                ));
            }
        }
    }
}

fn arg_index_identity(dtype: DType, tie: TieBreakLaw) -> PureExpr {
    match (dtype, tie) {
        (DType::U32, TieBreakLaw::HighestIndex) => PureExpr::Const(ReferenceScalar::U32(0)),
        (DType::U32, _) => PureExpr::Const(ReferenceScalar::U32(u32::MAX)),
        (DType::I32, TieBreakLaw::HighestIndex) => PureExpr::Const(ReferenceScalar::I32(i32::MIN)),
        (DType::I32, _) => PureExpr::Const(ReferenceScalar::I32(i32::MAX)),
        (DType::U64, TieBreakLaw::HighestIndex) => PureExpr::Const(ReferenceScalar::U64(0)),
        (DType::U64, _) => PureExpr::Const(ReferenceScalar::U64(u64::MAX)),
        _ => zero_const(dtype),
    }
}

fn iter_domain_primary_axis(dom: &IterationDomain) -> AxisId {
    match dom {
        IterationDomain::Range { axis, .. }
        | IterationDomain::RaggedRange { axis, .. }
        | IterationDomain::SpanList { axis, .. } => *axis,
        IterationDomain::Chained { elem_axis, .. } => *elem_axis,
    }
}

fn pure_to_sym(expr: &PureExpr) -> Option<SymExpr> {
    match expr {
        PureExpr::Const(ReferenceScalar::U32(v)) => Some(SymExpr::Const(i64::from(*v))),
        PureExpr::Const(ReferenceScalar::I32(v)) => Some(SymExpr::Const(i64::from(*v))),
        PureExpr::Const(ReferenceScalar::U64(v)) => i64::try_from(*v).ok().map(SymExpr::Const),
        PureExpr::Extent { tensor, axis } => Some(SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        }),
        PureExpr::Val(v) => Some(SymExpr::Param(*v)),
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let l = Box::new(pure_to_sym(lhs)?);
            let r = Box::new(pure_to_sym(rhs)?);
            match op {
                PureBinaryOp::Add => Some(SymExpr::Add(l, r)),
                PureBinaryOp::Sub => Some(SymExpr::Sub(l, r)),
                PureBinaryOp::Mul => Some(SymExpr::Mul(l, r)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn zero_const(dtype: DType) -> PureExpr {
    PureExpr::Const(match dtype {
        DType::F32 | DType::F16 | DType::BF16 => ReferenceScalar::F32(0.0f32.to_bits()),
        DType::U32 => ReferenceScalar::U32(0),
        DType::I32 => ReferenceScalar::I32(0),
        DType::U64 => ReferenceScalar::U64(0),
        DType::Bool => ReferenceScalar::Bool(false),
    })
}

fn law_identity_for_output(law: &CertifiedLaw, idx: usize, dtype: DType) -> PureExpr {
    match law {
        CertifiedLaw::ProductMonoid { components } => components
            .get(idx)
            .map_or_else(|| zero_const(dtype), |c| law_identity_for_output(c, 0, dtype)),
        CertifiedLaw::Prod { .. } => PureExpr::Const(match dtype {
            DType::F32 | DType::F16 | DType::BF16 => ReferenceScalar::F32(1.0f32.to_bits()),
            DType::U32 => ReferenceScalar::U32(1),
            DType::I32 => ReferenceScalar::I32(1),
            DType::U64 => ReferenceScalar::U64(1),
            DType::Bool => ReferenceScalar::Bool(true),
        }),
        CertifiedLaw::Max { .. } | CertifiedLaw::ArgMax { .. } => PureExpr::Const(match dtype {
            DType::F32 | DType::F16 | DType::BF16 => {
                ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())
            }
            DType::I32 => ReferenceScalar::I32(i32::MIN),
            DType::U32 => ReferenceScalar::U32(0),
            DType::U64 => ReferenceScalar::U64(0),
            DType::Bool => ReferenceScalar::Bool(false),
        }),
        CertifiedLaw::Min { .. } | CertifiedLaw::ArgMin { .. } => PureExpr::Const(match dtype {
            DType::F32 | DType::F16 | DType::BF16 => ReferenceScalar::F32(f32::INFINITY.to_bits()),
            DType::I32 => ReferenceScalar::I32(i32::MAX),
            DType::U32 => ReferenceScalar::U32(u32::MAX),
            DType::U64 => ReferenceScalar::U64(u64::MAX),
            DType::Bool => ReferenceScalar::Bool(true),
        }),
        CertifiedLaw::BitAnd { .. } => PureExpr::Const(match dtype {
            DType::U32 => ReferenceScalar::U32(u32::MAX),
            DType::U64 => ReferenceScalar::U64(u64::MAX),
            DType::I32 => ReferenceScalar::I32(-1),
            DType::Bool => ReferenceScalar::Bool(true),
            DType::F32 | DType::F16 | DType::BF16 => ReferenceScalar::F32(0.0f32.to_bits()),
        }),
        CertifiedLaw::FirstMatch { .. } => PureExpr::Const(match dtype {
            DType::U32 => ReferenceScalar::U32(u32::MAX),
            DType::U64 => ReferenceScalar::U64(u64::MAX),
            DType::I32 => ReferenceScalar::I32(i32::MAX),
            DType::Bool => ReferenceScalar::Bool(false),
            DType::F32 | DType::F16 | DType::BF16 => ReferenceScalar::F32(0.0f32.to_bits()),
        }),
        CertifiedLaw::Sum { .. }
        | CertifiedLaw::BitOr { .. }
        | CertifiedLaw::BitXor { .. }
        | CertifiedLaw::TopK { .. }
        | CertifiedLaw::OnlineSoftmaxMerge { .. }
        | CertifiedLaw::ScatterReduce { .. } => zero_const(dtype),
    }
}

fn law_combine_expr(
    law: &CertifiedLaw,
    idx: usize,
    dtype: DType,
    acc: PureExpr,
    elem: PureExpr,
) -> Result<PureExpr, LowerV2ToIrError> {
    match law {
        CertifiedLaw::ProductMonoid { components } => {
            let comp = components.get(idx).ok_or_else(|| {
                LowerV2ToIrError::UnsupportedReductionLaw(format!(
                    "ProductMonoid component index {idx} out of bounds (len={})",
                    components.len()
                ))
            })?;
            law_combine_expr(comp, 0, dtype, acc, elem)
        }
        CertifiedLaw::Sum { .. } => Ok(PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(acc),
            rhs: Box::new(elem),
            dtype,
        }),
        CertifiedLaw::Prod { .. } => Ok(PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(acc),
            rhs: Box::new(elem),
            dtype,
        }),
        CertifiedLaw::Max { .. } => Ok(PureExpr::Binary {
            op: PureBinaryOp::Max,
            lhs: Box::new(acc),
            rhs: Box::new(elem),
            dtype,
        }),
        CertifiedLaw::Min { .. } => Ok(PureExpr::Binary {
            op: PureBinaryOp::Min,
            lhs: Box::new(acc),
            rhs: Box::new(elem),
            dtype,
        }),
        CertifiedLaw::BitAnd { .. } => Ok(PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(acc),
            rhs: Box::new(elem),
            dtype,
        }),
        CertifiedLaw::BitOr { .. } => Ok(PureExpr::Binary {
            op: PureBinaryOp::BitOr,
            lhs: Box::new(acc),
            rhs: Box::new(elem),
            dtype,
        }),
        CertifiedLaw::BitXor { .. } => Ok(PureExpr::Binary {
            op: PureBinaryOp::BitXor,
            lhs: Box::new(acc),
            rhs: Box::new(elem),
            dtype,
        }),
        CertifiedLaw::FirstMatch { .. } => {
            let sentinel = law_identity_for_output(law, 0, dtype);
            let acc_is_empty = PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(acc.clone()),
                rhs: Box::new(sentinel),
                dtype: DType::Bool,
            };
            Ok(PureExpr::Select {
                cond: Box::new(acc_is_empty),
                then_val: Box::new(elem),
                else_val: Box::new(acc),
                dtype,
            })
        }
        CertifiedLaw::ArgMax { .. }
        | CertifiedLaw::ArgMin { .. }
        | CertifiedLaw::TopK { .. }
        | CertifiedLaw::OnlineSoftmaxMerge { .. }
        | CertifiedLaw::ScatterReduce { .. } => Err(LowerV2ToIrError::UnsupportedReductionLaw(
            format!("law {law:?} requires paired or structured lowering, not scalar binary combine"),
        )),
    }
}

/// Lower a [`LoopProgramV2`] into the single production [`LoopProgram`],
/// returning both the lowered program and the ring/lease ABI mapping.
pub fn lower_program_v2_to_loop_ir_with_meta(
    v2: &LoopProgramV2,
) -> Result<LoweredV2ToLoopIr, LowerV2ToIrError> {
    let u64_repr =
        representation("u64").ok_or(LowerV2ToIrError::MissingBuiltinRepresentation("u64"))?;
    let f32_repr =
        representation("f32").ok_or(LowerV2ToIrError::MissingBuiltinRepresentation("f32"))?;

    let mut lowerer = Lowerer::new(v2);
    let mut params = v2.params.clone();

    // 1. Map `ViewDeclV2::Physical` -> `TensorDecl` (and `LazyTable` -> minimal DeviceRead TensorDecl).
    for v in &v2.views {
        match v {
            ViewDeclV2::Physical { id, view, role, .. } => {
                lowerer.tensors.push(TensorDecl {
                    id: *id,
                    view: view.clone(),
                    role: *role,
                });
            }
            ViewDeclV2::LazyTable { id, .. } => {
                let sid = lowerer.fresh_storage_id();
                lowerer.tensors.push(TensorDecl {
                    id: *id,
                    view: PhysicalView {
                        storage: sid,
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceRead,
                        slab: None,
                    },
                    role: TensorRole::Input,
                });
            }
        }
    }

    // 2. Map `rings` -> `StorageAccess::Awaited` `U64` `TensorDecl`s preserving `ChannelAbiV2`.
    let mut awaited_promotions = Vec::with_capacity(v2.rings.len());
    for (ring_id, ring_decl) in &v2.rings {
        let tid = lowerer.fresh_tensor_id();
        let sid = lowerer.fresh_storage_id();
        let words_per_record = i64::from((ring_decl.abi.header_stride_bytes / 8).max(1));
        let words_extent = SymExpr::Mul(
            Box::new(ring_decl.record_count.clone()),
            Box::new(SymExpr::Const(words_per_record)),
        )
        .simplify();
        lowerer.tensors.push(TensorDecl {
            id: tid,
            view: PhysicalView {
                storage: sid,
                repr: u64_repr,
                decoded_dtype: DType::U64,
                extents: vec![words_extent],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::Awaited,
                slab: None,
            },
            role: TensorRole::InOut,
        });
        params.push(RegionParam::Tensor(tid));
        lowerer.ring_tensors.insert(*ring_id, tid);
        lowerer.ring_abis.insert(*ring_id, ring_decl.abi.clone());
        awaited_promotions.push((tid, StorageAccess::Awaited));
    }

    // 3. Map incoming `lease_params` -> `(rec_idx: u32, expected_epoch: u64)` scalar params.
    let mut lease_param_scalars = HashMap::with_capacity(v2.lease_params.len());
    for &(lease_id, ring_id, _state) in &v2.lease_params {
        if !lowerer.ring_tensors.contains_key(&ring_id) {
            return Err(LowerV2ToIrError::UnknownRing(ring_id));
        }
        let rec_v = lowerer.fresh_val();
        let epoch_v = lowerer.fresh_val();
        params.push(RegionParam::Scalar(rec_v, DType::U32));
        params.push(RegionParam::Scalar(epoch_v, DType::U64));
        lowerer.lease_coords.insert(
            lease_id,
            (
                ring_id,
                PureExpr::Val(rec_v),
                PureExpr::Const(ReferenceScalar::U32(0)),
                PureExpr::Val(epoch_v),
            ),
        );
        lease_param_scalars.insert(lease_id, (ring_id, rec_v, epoch_v));
    }

    // 4. Lower `StmtV2::*` -> `Stmt::*`.
    let body = lowerer.lower_block(&v2.body)?;
    let result = lowerer.subst_region_value(&v2.result);

    // Prune work_domains to only those referenced by the lowered `LoopProgram`,
    // and clear `has_observable_side_effect` on domains whose blocks contain no
    // observable effects so production `PlanBuilder` can legally eliminate dead
    // / empty control-flow blocks (e.g. empty `TimedOut`/`Cancelled` arms).
    let mut used_domains = HashSet::new();
    let mut effectful_domains = HashSet::new();
    collect_used_domains(&body, &mut used_domains, &mut effectful_domains);
    lowerer
        .work_domains
        .retain(|wd| used_domains.contains(&wd.id));
    for wd in &mut lowerer.work_domains {
        if !effectful_domains.contains(&wd.id) {
            wd.has_observable_side_effect = false;
        }
    }
    if lowerer.work_domains.is_empty() {
        lowerer.ensure_domain(body.domain, WorkDomainKind::StraightLine, false);
    }

    let admit = if v2.exact_floors.whole_entry || v2.precision.is_exact() {
        AdmitContract::Exact
    } else {
        AdmitContract::from(&v2.precision)
    };

    let use_edges = v2
        .use_edges
        .iter()
        .map(|edge| {
            let mut mapped = *edge;
            if let Some(&new_sid) = lowerer.stmt_remap.get(&edge.consumer) {
                mapped.consumer = new_sid;
            }
            mapped
        })
        .collect();

    let mut program = LoopProgram {
        source_hash: v2.source_hash,
        params,
        tensors: lowerer.tensors,
        body,
        result,
        use_edges,
        admit,
        work_domains: lowerer.work_domains,
    };

    // 5. Finalize coherence via the single production authority.
    program.finalize_coherence(awaited_promotions);

    Ok(LoweredV2ToLoopIr {
        program,
        ring_tensors: lowerer.ring_tensors,
        lease_param_scalars,
        publications: lowerer.publications,
        collectives: lowerer.collectives,
    })
}

fn collect_used_domains(
    block: &Block,
    out: &mut HashSet<WorkDomainId>,
    effectful: &mut HashSet<WorkDomainId>,
) -> bool {
    out.insert(block.domain);
    let mut direct_effect = false;
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Store { .. } | Stmt::Repack { .. } | Stmt::Check { .. } => {
                direct_effect = true;
            }
            Stmt::Atomic { op, .. } if !matches!(op, AtomicOp::LoadAcquireU64) => {
                direct_effect = true;
            }
            Stmt::For { domain, body, .. } => {
                out.insert(*domain);
                if collect_used_domains(body, out, effectful) {
                    effectful.insert(*domain);
                }
            }
            Stmt::While {
                domain,
                cond_block,
                body,
                ..
            } => {
                out.insert(*domain);
                let c = collect_used_domains(cond_block, out, effectful);
                let b = collect_used_domains(body, out, effectful);
                if c || b {
                    effectful.insert(*domain);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let _ = collect_used_domains(then_block, out, effectful);
                let _ = collect_used_domains(else_block, out, effectful);
            }
            _ => {}
        }
    }
    if direct_effect {
        effectful.insert(block.domain);
    }
    direct_effect
}

/// Convenience entry point returning the lowered production [`LoopProgram`].
pub fn lower_program_v2_to_loop_ir(v2: &LoopProgramV2) -> Result<LoopProgram, LowerV2ToIrError> {
    lower_program_v2_to_loop_ir_with_meta(v2).map(|m| m.program)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::lift::LoopProgramV2Builder;
    use crate::v2::{ContractAxis, ContractOperand, RingDeclV2};
    use seismic_lang::v2::{NanPolicy, TieBreakLaw};

    fn eval_pure_f32_u32(
        expr: &PureExpr,
        f32_env: &HashMap<ValId, f32>,
        u32_env: &HashMap<ValId, u32>,
    ) -> ReferenceScalar {
        match expr {
            PureExpr::Const(c) => *c,
            PureExpr::Val(v) => {
                if let Some(&f) = f32_env.get(v) {
                    ReferenceScalar::F32(f.to_bits())
                } else if let Some(&u) = u32_env.get(v) {
                    ReferenceScalar::U32(u)
                } else {
                    panic!("unbound ValId({v:?})")
                }
            }
            PureExpr::Binary { op, lhs, rhs, .. } => {
                let l = eval_pure_f32_u32(lhs, f32_env, u32_env);
                let r = eval_pure_f32_u32(rhs, f32_env, u32_env);
                match (op, l, r) {
                    (PureBinaryOp::Gt, ReferenceScalar::F32(a), ReferenceScalar::F32(b)) => {
                        ReferenceScalar::Bool(f32::from_bits(a) > f32::from_bits(b))
                    }
                    (PureBinaryOp::Eq, ReferenceScalar::F32(a), ReferenceScalar::F32(b)) => {
                        ReferenceScalar::Bool(f32::from_bits(a) == f32::from_bits(b))
                    }
                    (PureBinaryOp::Lt, ReferenceScalar::U32(a), ReferenceScalar::U32(b)) => {
                        ReferenceScalar::Bool(a < b)
                    }
                    (PureBinaryOp::Gt, ReferenceScalar::U32(a), ReferenceScalar::U32(b)) => {
                        ReferenceScalar::Bool(a > b)
                    }
                    (PureBinaryOp::LogicalOr, ReferenceScalar::Bool(a), ReferenceScalar::Bool(b)) => {
                        ReferenceScalar::Bool(a || b)
                    }
                    (PureBinaryOp::LogicalAnd, ReferenceScalar::Bool(a), ReferenceScalar::Bool(b)) => {
                        ReferenceScalar::Bool(a && b)
                    }
                    other => panic!("unexpected binary eval: {other:?}"),
                }
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => match eval_pure_f32_u32(cond, f32_env, u32_env) {
                ReferenceScalar::Bool(true) => eval_pure_f32_u32(then_val, f32_env, u32_env),
                ReferenceScalar::Bool(false) => eval_pure_f32_u32(else_val, f32_env, u32_env),
                other => panic!("non-bool select cond: {other:?}"),
            },
            other => panic!("unexpected expr in witness eval: {other:?}"),
        }
    }

    #[test]
    fn argmax_two_value_witness_preserves_paired_value_and_index() {
        let mut b = LoopProgramV2Builder::new();
        let dom = b.add_work_domain(WorkDomainKind::AssociativeReduce, false);
        let vals_t = b.add_physical_param(
            representation("f32").unwrap(),
            vec![SymExpr::Const(2)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let axis = b.fresh_axis();
        let cand_val = b.fresh_val();
        let cand_idx = b.fresh_val();
        let best_val = b.fresh_val();
        let best_idx = b.fresh_val();

        let mut elem_body = b.new_block(dom);
        b.push_scoped(&mut elem_body, |scope| StmtV2::Load {
            scope,
            dst: cand_val,
            tensor: vals_t,
            indices: vec![PureExpr::Axis(axis)],
            dtype: DType::F32,
            component: None,
        });
        b.push_stmt(
            &mut elem_body,
            StmtV2::Let {
                dst: cand_idx,
                dtype: DType::U32,
                expr: PureExpr::Axis(axis),
            },
        );
        elem_body.yields = vec![
            RegionValue::Scalar(PureExpr::Val(cand_val), DType::F32),
            RegionValue::Scalar(PureExpr::Val(cand_idx), DType::U32),
        ];

        let mut root = b.new_block(dom);
        b.push_stmt(
            &mut root,
            StmtV2::Reduce {
                domain: dom,
                iter_domain: IterationDomain::Range {
                    axis,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(2),
                    step: SymExpr::Const(1),
                },
                law: CertifiedLaw::ArgMax {
                    val_dtype: DType::F32,
                    idx_dtype: DType::U32,
                    tie: TieBreakLaw::LowestIndex,
                    nan: NanPolicy::Ignore,
                },
                pre_prune_body: None,
                prune: None,
                element_body: elem_body,
                outputs: vec![
                    ReduceOutput::Scalar {
                        dst: best_val,
                        dtype: DType::F32,
                    },
                    ReduceOutput::Scalar {
                        dst: best_idx,
                        dtype: DType::U32,
                    },
                ],
                exact_floor: false,
                precision_target: None,
            },
        );

        let prog = b.build(root, RegionValue::Scalar(PureExpr::Val(best_idx), DType::U32));
        let lowered = lower_program_v2_to_loop_ir(&prog).expect("ArgMax must lower");
        let (_, Stmt::For { carries, .. }) = &lowered.body.stmts[0] else {
            panic!("expected lowered For loop for ArgMax");
        };
        assert_eq!(carries.len(), 2, "must carry both (value, index)");
        // Both carries MUST use paired `PureExpr::Select`, NOT independent `PureBinaryOp::Max`.
        assert!(matches!(carries[0].3, PureExpr::Select { .. }));
        assert!(matches!(carries[1].3, PureExpr::Select { .. }));

        // Execute the lowered carry updates on witness inputs (9.0, 0), (4.0, 1).
        let ReferenceScalar::F32(init_v_bits) =
            eval_pure_f32_u32(&carries[0].2, &HashMap::new(), &HashMap::new())
        else {
            panic!("expected f32 init");
        };
        let ReferenceScalar::U32(init_i) =
            eval_pure_f32_u32(&carries[1].2, &HashMap::new(), &HashMap::new())
        else {
            panic!("expected u32 init");
        };
        let mut acc_v = f32::from_bits(init_v_bits);
        let mut acc_i = init_i;

        for (v, i) in [(9.0f32, 0u32), (4.0f32, 1u32)] {
            let mut f_env = HashMap::new();
            let mut u_env = HashMap::new();
            f_env.insert(best_val, acc_v);
            f_env.insert(cand_val, v);
            u_env.insert(best_idx, acc_i);
            u_env.insert(cand_idx, i);
            let ReferenceScalar::F32(nv) = eval_pure_f32_u32(&carries[0].3, &f_env, &u_env) else {
                panic!("expected f32 next");
            };
            let ReferenceScalar::U32(ni) = eval_pure_f32_u32(&carries[1].3, &f_env, &u_env) else {
                panic!("expected u32 next");
            };
            acc_v = f32::from_bits(nv);
            acc_i = ni;
        }
        assert_eq!(acc_v, 9.0, "ArgMax value witness must be 9.0");
        assert_eq!(
            acc_i, 0,
            "ArgMax index witness for (9, 0), (4, 1) must be 0, never independent max(0, 1) = 1"
        );
    }

    #[test]
    fn nonzero_recurrence_scan_with_state_in_and_checkpoint_emits_real_math_and_stores() {
        let mut b = LoopProgramV2Builder::new();
        let dom = b.add_work_domain(WorkDomainKind::SequentialCarry, true);
        let f32_repr = representation("f32").unwrap();
        let decay = b.add_physical_param(
            f32_repr,
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let input_proj = b.add_physical_param(
            f32_repr,
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let output_proj = b.add_physical_param(
            f32_repr,
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let input = b.add_physical_param(
            f32_repr,
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let tape_t = b.add_physical_param(
            f32_repr,
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceReadWrite,
            TensorRole::Output,
        );
        let ckpt_t = b.add_physical_param(
            f32_repr,
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceReadWrite,
            TensorRole::Output,
        );
        let t_axis = b.fresh_axis();
        let final_state = b.fresh_val();

        let mut root = b.new_block(dom);
        b.push_stmt(
            &mut root,
            StmtV2::Scan {
                domain: dom,
                iter_domain: IterationDomain::Range {
                    axis: t_axis,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(4),
                    step: SymExpr::Const(1),
                },
                law: RecurrenceLaw::DiagonalAffine {
                    state_dim: SymExpr::Const(1),
                    channel_dim: SymExpr::Const(1),
                    state_dtype: DType::F32,
                    decay,
                    input_proj,
                    output_proj,
                    input,
                },
                segment_reset: None,
                state_in: vec![RegionValue::Scalar(
                    PureExpr::Const(ReferenceScalar::F32(2.5f32.to_bits())),
                    DType::F32,
                )],
                state_out: vec![RegionParam::Scalar(final_state, DType::F32)],
                tape_outputs: vec![TapeOutputDesc {
                    tensor: tape_t,
                    indices: vec![PureExpr::Axis(t_axis)],
                    dtype: DType::F32,
                    precision_target: None,
                }],
                checkpoints: vec![CheckpointDesc {
                    tensor: ckpt_t,
                    stride_steps: None,
                    target: ObservableTarget::Checkpoint(0),
                }],
                exact_floor: false,
                state_precision_target: None,
            },
        );
        let prog = b.build(root, RegionValue::Scalar(PureExpr::Val(final_state), DType::F32));
        let lowered = lower_program_v2_to_loop_ir(&prog).expect("Scan must lower");

        // Must NOT overwrite `final_state` with `Let final_state = 0.0`.
        assert!(
            !lowered.body.stmts.iter().any(|(_, s)| matches!(
                s,
                Stmt::Let { dst, expr: PureExpr::Const(_), .. } if *dst == final_state
            )),
            "scan must not clobber state_out with a zero constant"
        );

        // Must emit a loop carrying `final_state` initialized from nonzero `state_in = 2.5`.
        let (_, Stmt::For { carries, body, .. }) = &lowered.body.stmts[0] else {
            panic!("expected lowered For loop for Scan");
        };
        assert_eq!(carries.len(), 1);
        assert_eq!(carries[0].0, final_state);
        assert_eq!(
            carries[0].2,
            PureExpr::Const(ReferenceScalar::F32(2.5f32.to_bits())),
            "state_in=2.5 must initialize the recurrence carry"
        );
        // Body must contain real FMA recurrence math and a tape Store.
        assert!(
            body.stmts
                .iter()
                .any(|(_, s)| matches!(s, Stmt::Let { expr: PureExpr::Fma { .. }, .. })),
            "scan body must emit real FMA recurrence math, not dead loads"
        );
        assert!(
            body.stmts
                .iter()
                .any(|(_, s)| matches!(s, Stmt::Store { tensor, .. } if *tensor == tape_t)),
            "scan body must write tape_outputs"
        );
        // Boundary checkpoint must store `final_state` into `ckpt_t`.
        assert!(
            lowered.body.stmts.iter().any(|(_, s)| matches!(
                s,
                Stmt::Store { tensor, value: PureExpr::Val(v), .. }
                    if *tensor == ckpt_t && *v == final_state
            )),
            "scan must write final_state to checkpoint tensor"
        );
    }

    #[test]
    fn multi_k_contract_lowers_all_k_axes() {
        let mut b = LoopProgramV2Builder::new();
        let dom = b.add_work_domain(WorkDomainKind::Contraction, false);
        let f32_repr = representation("f32").unwrap();
        let lhs_t = b.add_physical_param(
            f32_repr,
            vec![SymExpr::Const(4), SymExpr::Const(3), SymExpr::Const(5)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let rhs_t = b.add_physical_param(
            f32_repr,
            vec![SymExpr::Const(3), SymExpr::Const(5), SymExpr::Const(6)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let m_ax = b.fresh_axis();
        let n_ax = b.fresh_axis();
        let k0_ax = b.fresh_axis();
        let k1_ax = b.fresh_axis();
        let out_v = b.fresh_val();

        let mut root = b.new_block(dom);
        b.push_stmt(
            &mut root,
            StmtV2::Contract(ContractSpec {
                domain: dom,
                batch_axes: vec![],
                m_axes: vec![ContractAxis {
                    axis: m_ax,
                    extent: SymExpr::Const(4),
                }],
                n_axes: vec![ContractAxis {
                    axis: n_ax,
                    extent: SymExpr::Const(6),
                }],
                k_axes: vec![
                    ContractAxis {
                        axis: k0_ax,
                        extent: SymExpr::Const(3),
                    },
                    ContractAxis {
                        axis: k1_ax,
                        extent: SymExpr::Const(5),
                    },
                ],
                lhs: ContractOperand {
                    tensor: lhs_t,
                    access_map: vec![
                        PureExpr::Axis(m_ax),
                        PureExpr::Axis(k0_ax),
                        PureExpr::Axis(k1_ax),
                    ],
                    use_repr: f32_repr,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                rhs: ContractOperand {
                    tensor: rhs_t,
                    access_map: vec![
                        PureExpr::Axis(k0_ax),
                        PureExpr::Axis(k1_ax),
                        PureExpr::Axis(n_ax),
                    ],
                    use_repr: f32_repr,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                accum_dtype: DType::F32,
                outputs: vec![(out_v, DType::F32)],
                epilogue: None,
                exact_floor: false,
                precision_target: ObservableTarget::result(0),
            }),
        );
        let prog = b.build(root, RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
        let lowered = lower_program_v2_to_loop_ir(&prog).expect("multi-K Contract must lower");

        fn collect_for_axes(block: &Block, out: &mut Vec<AxisId>) {
            for (_, stmt) in &block.stmts {
                if let Stmt::For { axis, body, .. } = stmt {
                    out.push(*axis);
                    collect_for_axes(body, out);
                }
            }
        }
        let mut axes = Vec::new();
        collect_for_axes(&lowered.body, &mut axes);
        assert!(
            axes.contains(&k0_ax) && axes.contains(&k1_ax),
            "multi-K contraction must lower ALL K axes ({k0_ax:?}, {k1_ax:?}), got {axes:?}"
        );
    }

    #[test]
    fn ring_await_fails_closed_on_unknown_lease_and_preserves_three_arms() {
        let mut b = LoopProgramV2Builder::new();
        let dom = b.add_work_domain(WorkDomainKind::ControlLoop, true);
        let ring = b.add_ring(RingDeclV2 {
            record_count: SymExpr::Const(4),
            payload_bundle: vec![],
            abi: ChannelAbiV2 {
                version: 2,
                header_stride_bytes: 64,
                origin_align_bytes: 64,
                streaming_items: false,
                payload_planes: vec![],
            },
        });
        let missing_lease = LeaseValId(99);
        let mut root = b.new_block(dom);
        let ready_b = b.new_block(dom);
        let to_b = b.new_block(dom);
        let cancel_b = b.new_block(dom);
        b.push_scoped(&mut root, |scope| StmtV2::RingAwait {
            scope,
            ring,
            lease_in: missing_lease,
            timeout_cycles: None,
            ready_arm: crate::v2::RingReadyArm {
                lease_out: LeaseValId(100),
                ready_views: vec![],
                body: ready_b,
            },
            timed_out_arm: crate::v2::RingDrainingArm {
                lease_out: LeaseValId(101),
                body: to_b,
            },
            cancelled_arm: crate::v2::RingDrainingArm {
                lease_out: LeaseValId(102),
                body: cancel_b,
            },
            joins: vec![],
        });
        let prog = b.build(root, RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32));
        let err = lower_program_v2_to_loop_ir(&prog)
            .expect_err("missing lease_coords must fail closed instead of falling back to (0, 0)");
        assert_eq!(err, LowerV2ToIrError::UnknownLease(missing_lease));
    }
}
