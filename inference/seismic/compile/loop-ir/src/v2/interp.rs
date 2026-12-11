//! Exact reference CPU interpreter for Seismic v2 [`LoopProgramV2`].
//!
//! Differential oracle executing every [`StmtV2`] in strict deterministic
//! reference order (`PrecisionContract::Exact`) using
//! `seismic_lang::reference_math` as the single scalar arithmetic authority:
//! - Never elides explicit casts (`PureExpr::Cast`, `PureExpr::RoundTo`).
//! - Runs [`super::verify::verify_program_v2`] before execution so malformed IR
//!   can never silently produce results.
//! - Supports `ParFor`, `SeqFor` (ordered last-writer-wins), `Contract`,
//!   `Reduce` (scalar & vector/tensor outputs, `Sum`/`Prod`/`Max`/`Min`/`Bit*`/
//!   `ArgMax`/`ArgMin`/`FirstMatch`/`TopK`/`OnlineSoftmaxMerge`/`ProductMonoid`
//!   with `pre_prune_body` + `PruneCert`), `ReduceByIndex`, `Scan`
//!   (`HouseholderDelta`, `DiagonalSsm`, `KimiDelta`, `OrderedStep` with
//!   `TapeOutputDesc` & `CheckpointDesc`), `Publish`, and multi-lane linear
//!   async rings (`RingSignal`, `RingAwait`, `RingStream`, `RingPeek`,
//!   `RingRetire`, `RingDrain`) against [`MockRingState`].

use std::collections::{BTreeMap, HashMap};

use seismic_lang::intrinsics::MathOp;
use seismic_lang::reference_math::{self, ReferenceScalar, ScalarOp};
use seismic_lang::registry;
use seismic_lang::syntax::ast::{BinaryOp, UnaryOp};
use seismic_lang::types::DType;
use seismic_lang::v2::channel::PeekStatus;
use seismic_lang::v2::contract::PruneRule as LangPruneRule;
use seismic_lang::v2::{CollectiveOp, MemoryScope, NanPolicy, TieBreakLaw};

use crate::interp::{InterpArg, InterpTensor, InterpValue};
use crate::{
    AxisId, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, SymExpr, TensorId, ValId,
};

use super::verify::verify_program_v2;
use super::{
    BlockV2, CertifiedLaw, ContractSpec, IterationDomain, LeaseValId, LoopProgramV2, PruneCert,
    PublishScope, RecurrenceLaw, ReduceOutput, RingDrainingArm, RingId, RingReadyArm,
    ScatterMonoidOp, SoftmaxHomomorphism, SoftmaxSummaryKind, StmtV2, ViewDeclV2,
};

// ---------------------------------------------------------------------------
// Canonical PeekStatus <-> u64 encoding for `StmtV2::RingPeek`
// ---------------------------------------------------------------------------

/// Bit-exact `PeekStatus` encoding into `u64` (`status_out` of `StmtV2::RingPeek`):
/// - Tag bits `[0..2)`: `0 = Pending`, `1 = Answered`, `2 = Failed`
/// - Bit `2`: `followed` (independent of completion!)
/// - Bits `[16..32)`: `staged: u16`
pub fn encode_peek_status(status: PeekStatus) -> u64 {
    match status {
        PeekStatus::Pending => 0,
        PeekStatus::Answered { staged, followed } => {
            1u64 | (u64::from(followed) << 2) | (u64::from(staged) << 16)
        }
        PeekStatus::Failed => 2,
    }
}

pub fn decode_peek_status(word: u64) -> PeekStatus {
    match word & 0b11 {
        0 => PeekStatus::Pending,
        1 => {
            let followed = ((word >> 2) & 1) != 0;
            let staged = ((word >> 16) & 0xFFFF) as u16;
            PeekStatus::Answered { staged, followed }
        }
        2 => PeekStatus::Failed,
        other => panic!("invalid encoded PeekStatus tag {other}"),
    }
}

// ---------------------------------------------------------------------------
// MockRingState — deterministic in-memory multi-lane async ring oracle
// ---------------------------------------------------------------------------

/// Scripted outcome for a single `(RingId, record, epoch)` slot in [`MockRingState`].
#[derive(Clone, Debug)]
pub enum MockRingOutcome {
    /// Producer completes with `items` (each item yields `item_views` in `RingStream`)
    /// and whole-record `ready_views` projected inside `RingReadyArm`.
    /// `complete` and `followed` are stored independently to mirror `ChannelHeaderWord`.
    Ready {
        items: Vec<Vec<InterpTensor>>,
        ready_views: Vec<InterpTensor>,
        staged: u16,
        followed: bool,
        complete: bool,
    },
    /// Watchdog timeout after `staged_before_timeout` incremental items.
    TimedOut {
        items_before_timeout: Vec<Vec<InterpTensor>>,
    },
    /// Cancellation after `items_before_cancel` incremental items.
    Cancelled {
        items_before_cancel: Vec<Vec<InterpTensor>>,
    },
    /// Still pending (used by `RingPeek`).
    Pending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MockRingKey {
    pub ring: RingId,
    pub record: u32,
    pub epoch: u64,
}

/// Deterministic in-memory ring protocol oracle for `StmtV2::Ring*`.
#[derive(Clone, Debug, Default)]
pub struct MockRingState {
    outcomes: BTreeMap<MockRingKey, MockRingOutcome>,
    /// Optional explicit `(record, epoch)` bindings for incoming cross-launch `program.lease_params`.
    pub incoming_leases: HashMap<LeaseValId, MockRingKey>,
    /// Audit log of signalled `(ring, record, epoch)` keys.
    pub signalled: Vec<MockRingKey>,
    /// Audit log of retired `(ring, record, epoch)` keys.
    pub retired: Vec<MockRingKey>,
    /// Audit log of individually drained `(ring, record, epoch)` keys.
    pub drained: Vec<MockRingKey>,
    /// Audit log of nonblocking peeks `((ring, record, epoch), PeekStatus)`.
    pub peeked: Vec<(MockRingKey, PeekStatus)>,
}

impl MockRingState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, ring: RingId, record: u32, epoch: u64, outcome: MockRingOutcome) {
        self.outcomes
            .insert(MockRingKey { ring, record, epoch }, outcome);
    }

    /// Bind an incoming cross-launch `LeaseValId` parameter to a concrete `(ring, record, epoch)` key.
    pub fn bind_lease(&mut self, lease: LeaseValId, ring: RingId, record: u32, epoch: u64) {
        self.incoming_leases.insert(
            lease,
            MockRingKey {
                ring,
                record,
                epoch,
            },
        );
    }

    pub fn peek(&mut self, key: MockRingKey) -> PeekStatus {
        let status = match self.outcomes.get(&key) {
            Some(MockRingOutcome::Ready {
                staged, followed, ..
            }) => PeekStatus::Answered {
                staged: *staged,
                followed: *followed,
            },
            Some(MockRingOutcome::TimedOut { .. }) | Some(MockRingOutcome::Cancelled { .. }) => {
                PeekStatus::Failed
            }
            Some(MockRingOutcome::Pending) | None => PeekStatus::Pending,
        };
        self.peeked.push((key, status));
        status
    }
}

// ---------------------------------------------------------------------------
// Interpreter outcome & diagnostics
// ---------------------------------------------------------------------------

/// Counters tracking `Reduce` pruning behavior during reference execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PruneStats {
    pub pre_prune_runs: u64,
    pub evaluated: u64,
    pub pruned: u64,
}

/// Recorded collective execution event for reference interpreter auditing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollectiveEvent {
    pub op: CollectiveOp,
    pub src: TensorId,
    pub dst: TensorId,
    pub elem_count: usize,
    pub memory_scope: MemoryScope,
    pub peer_rank: Option<u64>,
    pub exact_floor: bool,
}

/// Complete execution result of [`eval_program_v2`] / [`eval_program_v2_with_rings`].
#[derive(Clone, Debug)]
pub struct InterpOutcomeV2 {
    pub result: InterpValue,
    pub tensors: BTreeMap<TensorId, InterpTensor>,
    pub published_events: Vec<(Vec<TensorId>, PublishScope)>,
    pub collective_events: Vec<CollectiveEvent>,
    pub prune_stats: PruneStats,
}

/// Execute `program` in strict deterministic reference order (`Exact`) with no rings.
pub fn eval_program_v2(program: &LoopProgramV2, args: &[InterpArg]) -> InterpOutcomeV2 {
    let mut rings = MockRingState::new();
    eval_program_v2_with_rings(program, args, &mut rings)
}

/// Execute `program` in strict deterministic reference order (`Exact`) against `rings`.
///
/// Runs [`verify_program_v2`] first and panics immediately on any structural IR
/// violation, out-of-bounds access, division by zero, or failed `Check`.
pub fn eval_program_v2_with_rings(
    program: &LoopProgramV2,
    args: &[InterpArg],
    rings: &mut MockRingState,
) -> InterpOutcomeV2 {
    if let Err(errs) = verify_program_v2(program) {
        panic!("LoopProgramV2 failed structural verification before interpretation: {errs:#?}");
    }
    assert_eq!(
        args.len(),
        program.params.len(),
        "argument count {} does not match program.params len {}",
        args.len(),
        program.params.len()
    );

    let mut env = InterpEnv {
        vals: HashMap::new(),
        axes: HashMap::new(),
        tensors: BTreeMap::new(),
        leases: HashMap::new(),
        rings,
        published_events: Vec::new(),
        collective_events: Vec::new(),
        prune_stats: PruneStats::default(),
    };

    // Bind params 1-to-1.
    for (param, arg) in program.params.iter().zip(args.iter()) {
        match (param, arg) {
            (RegionParam::Scalar(vid, dtype), InterpArg::Scalar(s)) => {
                env.vals.insert(*vid, eval_cast(*dtype, *s));
            }
            (RegionParam::Tensor(tid), InterpArg::Tensor(t)) => {
                env.tensors.insert(*tid, t.clone());
            }
            (p, a) => panic!("parameter/argument kind mismatch: param={p:?}, arg={a:?}"),
        }
    }

    // Bind incoming cross-launch `program.lease_params` into live lease table.
    for &(lease_id, ring_id, state) in &program.lease_params {
        let key = env
            .rings
            .incoming_leases
            .get(&lease_id)
            .copied()
            .unwrap_or(MockRingKey {
                ring: ring_id,
                record: 0,
                epoch: 0,
            });
        assert_eq!(
            key.ring, ring_id,
            "MockRingState::incoming_leases[{lease_id:?}] ring {:?} != param ring {ring_id:?}",
            key.ring
        );
        env.leases.insert(
            lease_id,
            LiveLease {
                key,
                consumed: state == seismic_lang::v2::LeaseState::Retired,
            },
        );
    }

    // Allocate any non-param physical view declarations (e.g. local scratches) if their extents are evaluable.
    for decl in &program.views {
        if let ViewDeclV2::Physical { id, view, .. } = decl {
            if !env.tensors.contains_key(id) {
                let shape: Option<Vec<usize>> = view
                    .extents
                    .iter()
                    .map(|e| env.try_eval_sym(e).and_then(|v| usize::try_from(v).ok()))
                    .collect();
                if let Some(shape) = shape {
                    env.tensors.insert(*id, InterpTensor::zeros(view.repr, shape));
                }
            }
        }
    }

    let ret = env.exec_block(&program.body);
    let result = ret.unwrap_or_else(|| env.eval_region_value(&program.result));

    InterpOutcomeV2 {
        result,
        tensors: env.tensors,
        published_events: env.published_events,
        collective_events: env.collective_events,
        prune_stats: env.prune_stats,
    }
}

// ---------------------------------------------------------------------------
// Execution Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct LiveLease {
    key: MockRingKey,
    consumed: bool,
}

struct InterpEnv<'r> {
    vals: HashMap<ValId, ReferenceScalar>,
    axes: HashMap<AxisId, i64>,
    tensors: BTreeMap<TensorId, InterpTensor>,
    leases: HashMap<LeaseValId, LiveLease>,
    rings: &'r mut MockRingState,
    published_events: Vec<(Vec<TensorId>, PublishScope)>,
    collective_events: Vec<CollectiveEvent>,
    prune_stats: PruneStats,
}

impl<'r> InterpEnv<'r> {
    fn tensor(&self, id: TensorId) -> &InterpTensor {
        self.tensors
            .get(&id)
            .unwrap_or_else(|| panic!("unbound TensorId({id:?})"))
    }

    fn tensor_mut(&mut self, id: TensorId) -> &mut InterpTensor {
        self.tensors
            .get_mut(&id)
            .unwrap_or_else(|| panic!("unbound mutable TensorId({id:?})"))
    }

    fn try_eval_sym(&self, sym: &SymExpr) -> Option<i64> {
        match sym {
            SymExpr::Const(c) => Some(*c),
            SymExpr::Param(v) => self.vals.get(v).map(|&s| scalar_to_i64(s)),
            SymExpr::Axis(a) => self.axes.get(a).copied(),
            SymExpr::Extent { tensor, axis } => {
                self.tensors.get(tensor).map(|t| t.shape[*axis] as i64)
            }
            SymExpr::Add(a, b) => Some(self.try_eval_sym(a)? + self.try_eval_sym(b)?),
            SymExpr::Sub(a, b) => Some(self.try_eval_sym(a)? - self.try_eval_sym(b)?),
            SymExpr::Mul(a, b) => Some(self.try_eval_sym(a)? * self.try_eval_sym(b)?),
            SymExpr::FloorDiv(a, b) => {
                let d = self.try_eval_sym(b)?;
                (d != 0).then(|| self.try_eval_sym(a).unwrap().div_euclid(d))
            }
            SymExpr::CeilDiv(a, b) => {
                let d = self.try_eval_sym(b)?;
                (d != 0).then(|| (self.try_eval_sym(a).unwrap() + d - 1).div_euclid(d))
            }
            SymExpr::Max(a, b) => Some(self.try_eval_sym(a)?.max(self.try_eval_sym(b)?)),
            SymExpr::Min(a, b) => Some(self.try_eval_sym(a)?.min(self.try_eval_sym(b)?)),
        }
    }

    fn eval_sym(&self, sym: &SymExpr) -> i64 {
        match sym {
            SymExpr::Const(c) => *c,
            SymExpr::Param(v) => {
                let s = self
                    .vals
                    .get(v)
                    .unwrap_or_else(|| panic!("unbound SymExpr::Param({v:?})"));
                scalar_to_i64(*s)
            }
            SymExpr::Axis(a) => *self
                .axes
                .get(a)
                .unwrap_or_else(|| panic!("unbound SymExpr::Axis({a:?})")),
            SymExpr::Extent { tensor, axis } => self.tensor(*tensor).shape[*axis] as i64,
            SymExpr::Add(a, b) => self.eval_sym(a) + self.eval_sym(b),
            SymExpr::Sub(a, b) => self.eval_sym(a) - self.eval_sym(b),
            SymExpr::Mul(a, b) => self.eval_sym(a) * self.eval_sym(b),
            SymExpr::FloorDiv(a, b) => {
                let denom = self.eval_sym(b);
                assert!(denom != 0, "SymExpr::FloorDiv division by zero");
                self.eval_sym(a).div_euclid(denom)
            }
            SymExpr::CeilDiv(a, b) => {
                let denom = self.eval_sym(b);
                assert!(denom != 0, "SymExpr::CeilDiv division by zero");
                (self.eval_sym(a) + denom - 1).div_euclid(denom)
            }
            SymExpr::Max(a, b) => self.eval_sym(a).max(self.eval_sym(b)),
            SymExpr::Min(a, b) => self.eval_sym(a).min(self.eval_sym(b)),
        }
    }

    fn eval_index(&self, expr: &PureExpr) -> i64 {
        scalar_to_i64(self.eval_pure(expr))
    }

    fn eval_pure(&self, expr: &PureExpr) -> ReferenceScalar {
        match expr {
            PureExpr::Const(c) => *c,
            PureExpr::Val(v) => *self
                .vals
                .get(v)
                .unwrap_or_else(|| panic!("unbound PureExpr::Val({v:?})")),
            PureExpr::Axis(a) => {
                let v = *self
                    .axes
                    .get(a)
                    .unwrap_or_else(|| panic!("unbound PureExpr::Axis({a:?})"));
                ReferenceScalar::I32(v as i32)
            }
            PureExpr::Extent { tensor, axis } => {
                ReferenceScalar::I32(self.tensor(*tensor).shape[*axis] as i32)
            }
            PureExpr::Unary { op, arg, .. } => eval_unary(*op, self.eval_pure(arg)),
            PureExpr::Math { op, args, dtype } => {
                let vals: Vec<ReferenceScalar> = args.iter().map(|a| self.eval_pure(a)).collect();
                eval_math(*op, &vals, *dtype)
            }
            PureExpr::Binary { op, lhs, rhs, dtype } => {
                let l = self.eval_pure(lhs);
                let r = self.eval_pure(rhs);
                eval_pure_binary(*op, l, r, *dtype)
            }
            PureExpr::Fma { a, b, c, dtype } => {
                let va = eval_cast(*dtype, self.eval_pure(a));
                let vb = eval_cast(*dtype, self.eval_pure(b));
                let vc = eval_cast(*dtype, self.eval_pure(c));
                let recipe = reference_math::scalar_recipe(
                    ScalarOp::Math(MathOp::Fma),
                    &[*dtype, *dtype, *dtype],
                );
                reference_math::evaluate(&recipe, &[va, vb, vc])
                    .expect("FMA reference_math evaluation failed")
            }
            PureExpr::RoundTo { arg, repr, dtype } => {
                // Explicit rounding boundary: NEVER elided.
                let v = self.eval_pure(arg);
                let target_dtype = registry::representation_info(*repr).decoded;
                let rounded = eval_cast(target_dtype, v);
                if target_dtype != *dtype {
                    eval_cast(*dtype, rounded)
                } else {
                    rounded
                }
            }
            PureExpr::Cast { arg, to, .. } => {
                // Explicit cast: ALWAYS semantic and NEVER elided.
                eval_cast(*to, self.eval_pure(arg))
            }
            PureExpr::Bitcast { arg, to } => {
                let v = self.eval_pure(arg);
                ReferenceScalar::from_bits(*to, v.bits())
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                dtype,
            } => {
                let c = self.eval_pure(cond).bits() != 0;
                let picked = if c {
                    self.eval_pure(then_val)
                } else {
                    self.eval_pure(else_val)
                };
                eval_cast(*dtype, picked)
            }
        }
    }

    fn eval_region_value(&self, rv: &RegionValue) -> InterpValue {
        match rv {
            RegionValue::Scalar(expr, dtype) => {
                InterpValue::Scalar(eval_cast(*dtype, self.eval_pure(expr)))
            }
            RegionValue::Tensor(tid) => InterpValue::Tensor(self.tensor(*tid).clone()),
            RegionValue::Tuple(items) => {
                InterpValue::Tuple(items.iter().map(|i| self.eval_region_value(i)).collect())
            }
        }
    }

    fn bind_region_param_from_value(&mut self, param: &RegionParam, rv: &RegionValue) {
        match (param, rv) {
            (RegionParam::Scalar(vid, dtype), RegionValue::Scalar(expr, _)) => {
                let v = eval_cast(*dtype, self.eval_pure(expr));
                self.vals.insert(*vid, v);
            }
            (RegionParam::Tensor(dst), RegionValue::Tensor(src)) => {
                let t = self.tensor(*src).clone();
                self.tensors.insert(*dst, t);
            }
            (p, r) => panic!("incompatible RegionParam/RegionValue join: {p:?} vs {r:?}"),
        }
    }

    /// Materialize all iteration points of an [`IterationDomain`] in exact deterministic ascending order.
    /// Each point is a list of `(AxisId, i64)` bindings plus optional `(ValId, ReferenceScalar)` tag bindings.
    fn enumerate_domain(&self, dom: &IterationDomain) -> Vec<(Vec<(AxisId, i64)>, Vec<(ValId, ReferenceScalar)>)> {
        match dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } => {
                let s = self.eval_sym(start);
                let e = self.eval_sym(end);
                let st = self.eval_sym(step);
                assert!(st > 0, "IterationDomain::Range step must be > 0, got {st}");
                let mut pts = Vec::new();
                let mut i = s;
                while i < e {
                    pts.push((vec![(*axis, i)], Vec::new()));
                    i += st;
                }
                pts
            }
            IterationDomain::RaggedRange { axis, start, end } => {
                let s = self.eval_index(start);
                let e = self.eval_index(end);
                let mut pts = Vec::new();
                for i in s..e {
                    pts.push((vec![(*axis, i)], Vec::new()));
                }
                pts
            }
            IterationDomain::SpanList {
                axis,
                ranges_tensor,
                outer_indices,
                span_count,
            } => {
                let n_spans = self.eval_sym(span_count);
                let base_idxs: Vec<i64> = outer_indices.iter().map(|e| self.eval_index(e)).collect();
                let ranges = self.tensor(*ranges_tensor);
                let mut pts = Vec::new();
                for s in 0..n_spans {
                    let mut lo_idx = base_idxs.clone();
                    let mut hi_idx = base_idxs.clone();
                    if ranges.shape.len() == base_idxs.len() + 2 {
                        lo_idx.push(s);
                        lo_idx.push(0);
                        hi_idx.push(s);
                        hi_idx.push(1);
                    } else {
                        lo_idx.push(s * 2);
                        hi_idx.push(s * 2 + 1);
                    }
                    let lo = scalar_to_i64(ranges.read(&lo_idx));
                    let hi = scalar_to_i64(ranges.read(&hi_idx));
                    for elem in lo..hi {
                        pts.push((vec![(*axis, elem)], Vec::new()));
                    }
                }
                pts
            }
            IterationDomain::Chained {
                ordinal_axis,
                elem_axis,
                source_tag_val,
                segments,
            } => {
                let mut pts = Vec::new();
                let mut ordinal = 0i64;
                for (seg_idx, seg) in segments.iter().enumerate() {
                    let seg_pts = self.enumerate_domain(seg);
                    for (ax_binds, mut val_binds) in seg_pts {
                        let elem = ax_binds
                            .last()
                            .map(|&(_, v)| v)
                            .expect("segment domain yielded no axis binding");
                        let mut combined_axes = ax_binds;
                        combined_axes.push((*ordinal_axis, ordinal));
                        combined_axes.push((*elem_axis, elem));
                        val_binds.push((*source_tag_val, ReferenceScalar::I32(seg_idx as i32)));
                        pts.push((combined_axes, val_binds));
                        ordinal += 1;
                    }
                }
                pts
            }
        }
    }

    fn exec_block(&mut self, block: &BlockV2) -> Option<InterpValue> {
        for (_, stmt) in &block.stmts {
            if let Some(ret) = self.exec_stmt(stmt) {
                return Some(ret);
            }
        }
        None
    }

    fn exec_stmt(&mut self, stmt: &StmtV2) -> Option<InterpValue> {
        match stmt {
            StmtV2::Let { dst, dtype, expr } => {
                let v = eval_cast(*dtype, self.eval_pure(expr));
                self.vals.insert(*dst, v);
            }
            StmtV2::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
            } => {
                let l = eval_cast(*dtype, self.eval_pure(lhs));
                let r = eval_cast(*dtype, self.eval_pure(rhs));
                let op = if *is_rem { BinaryOp::Rem } else { BinaryOp::Div };
                let res = eval_binary(op, l, r, *dtype);
                self.vals.insert(*dst, eval_cast(*dtype, res));
            }
            StmtV2::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                let idxs: Vec<i64> = indices.iter().map(|e| self.eval_index(e)).collect();
                let v = if let Some(comp) = component {
                    self.tensor(*tensor).read_component(&idxs, *comp)
                } else {
                    self.tensor(*tensor).read(&idxs)
                };
                self.vals.insert(*dst, eval_cast(*dtype, v));
            }
            StmtV2::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                let idxs: Vec<i64> = indices.iter().map(|e| self.eval_index(e)).collect();
                let v = self.eval_pure(value);
                self.tensor_mut(*tensor).write(&idxs, v);
            }
            StmtV2::Repack {
                op,
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                self.exec_repack(
                    *op,
                    *src,
                    *dst,
                    src_batch_indices,
                    src_byte_offset.as_ref(),
                    dst_batch_indices,
                    row_unit.as_ref(),
                    k_unit,
                );
            }
            StmtV2::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let take_then = self.eval_pure(cond).bits() != 0;
                if take_then {
                    if let Some(ret) = self.exec_block(then_block) {
                        return Some(ret);
                    }
                    for (param, then_yield, _) in joins {
                        self.bind_region_param_from_value(param, then_yield);
                    }
                } else {
                    if let Some(ret) = self.exec_block(else_block) {
                        return Some(ret);
                    }
                    for (param, _, else_yield) in joins {
                        self.bind_region_param_from_value(param, else_yield);
                    }
                }
            }
            StmtV2::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                for (cid, dtype, init, _) in carries {
                    let v = eval_cast(*dtype, self.eval_pure(init));
                    self.vals.insert(*cid, v);
                }
                loop {
                    if let Some(ret) = self.exec_block(cond_block) {
                        return Some(ret);
                    }
                    if self.eval_pure(cond).bits() == 0 {
                        break;
                    }
                    if let Some(ret) = self.exec_block(body) {
                        return Some(ret);
                    }
                    let next_vals: Vec<(ValId, ReferenceScalar)> = carries
                        .iter()
                        .map(|(cid, dtype, _, next)| (*cid, eval_cast(*dtype, self.eval_pure(next))))
                        .collect();
                    for (cid, v) in next_vals {
                        self.vals.insert(cid, v);
                    }
                }
            }
            StmtV2::Check { cond, code } => {
                assert!(
                    self.eval_pure(cond).bits() != 0,
                    "StmtV2::Check failed with code {code}"
                );
            }
            StmtV2::Return { value } => {
                return Some(self.eval_region_value(value));
            }
            StmtV2::ParFor { axes, body, .. } | StmtV2::SeqFor { axes, body, .. } => {
                if let Some(ret) = self.exec_nested_loops(axes, body) {
                    return Some(ret);
                }
            }
            StmtV2::ReduceByIndex {
                iter_domain,
                op,
                dst,
                dtype,
                body,
                ..
            } => {
                self.exec_reduce_by_index(iter_domain, *op, *dst, *dtype, body);
            }
            StmtV2::Contract(spec) => {
                self.exec_contract(spec);
            }
            StmtV2::Reduce {
                iter_domain,
                law,
                pre_prune_body,
                prune,
                element_body,
                outputs,
                ..
            } => {
                self.exec_reduce(
                    iter_domain,
                    law,
                    pre_prune_body.as_ref(),
                    prune.as_ref(),
                    element_body,
                    outputs,
                );
            }
            StmtV2::Scan {
                iter_domain,
                law,
                segment_reset,
                state_in,
                state_out,
                tape_outputs,
                checkpoints,
                ..
            } => {
                self.exec_scan(
                    iter_domain,
                    law,
                    segment_reset.as_ref(),
                    state_in,
                    state_out,
                    tape_outputs,
                    checkpoints,
                );
            }
            StmtV2::Publish {
                tensors,
                publish_scope,
                ..
            } => {
                // In sequential reference execution, all prior writes to `tensors`
                // are already committed; record the publication event for auditing.
                self.published_events
                    .push((tensors.clone(), *publish_scope));
            }
            StmtV2::Collective {
                op,
                src,
                dst,
                elem_count,
                memory_scope,
                peer_rank,
                exact_floor,
                ..
            } => {
                let count = self.eval_sym(elem_count) as usize;
                let peer_val = peer_rank.as_ref().map(|p| self.eval_pure(p).bits());
                // Single-rank reference identity: copy `count` elements from `src` to `dst`
                // (for P=1, AllReduce/AllGather/ReduceScatter/SendRecv reduce to exact identity copy).
                let src_data: Vec<ReferenceScalar> = self
                    .tensors
                    .get(src)
                    .map(|t| t.data.iter().take(count).copied().collect())
                    .unwrap_or_default();
                if let Some(dst_tensor) = self.tensors.get_mut(dst) {
                    let n = src_data.len().min(dst_tensor.data.len());
                    dst_tensor.data[..n].copy_from_slice(&src_data[..n]);
                }
                self.collective_events.push(CollectiveEvent {
                    op: *op,
                    src: *src,
                    dst: *dst,
                    elem_count: count,
                    memory_scope: *memory_scope,
                    peer_rank: peer_val,
                    exact_floor: *exact_floor,
                });
            }
            StmtV2::RingSignal {
                ring,
                record,
                lane,
                epoch,
                lease_out,
                ..
            } => {
                let rec = self.eval_index(record) as u32;
                let _lane_idx = self.eval_index(lane);
                let ep = self.eval_pure(epoch).bits();
                let key = MockRingKey {
                    ring: *ring,
                    record: rec,
                    epoch: ep,
                };
                self.rings.signalled.push(key);
                self.leases.insert(
                    *lease_out,
                    LiveLease {
                        key,
                        consumed: false,
                    },
                );
            }
            StmtV2::RingAwait {
                ring,
                lease_in,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                let key = self.consume_live_lease(*ring, *lease_in);
                let outcome = self
                    .rings
                    .outcomes
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| {
                        panic!("MockRingState missing scripted outcome for RingAwait key {key:?}")
                    });
                return self.exec_ring_branch(
                    key,
                    outcome,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    joins,
                );
            }
            StmtV2::RingStream {
                ring,
                lease_in,
                item_axis,
                item_views,
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                let key = self.consume_live_lease(*ring, *lease_in);
                let outcome = self
                    .rings
                    .outcomes
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| {
                        panic!("MockRingState missing scripted outcome for RingStream key {key:?}")
                    });
                let streamed_items: Vec<Vec<InterpTensor>> = match &outcome {
                    MockRingOutcome::Ready { items, .. } => items.clone(),
                    MockRingOutcome::TimedOut {
                        items_before_timeout,
                    } => items_before_timeout.clone(),
                    MockRingOutcome::Cancelled {
                        items_before_cancel,
                    } => items_before_cancel.clone(),
                    MockRingOutcome::Pending => Vec::new(),
                };
                let prev_ax = self.axes.get(item_axis).copied();
                for (item_idx, tensors_for_item) in streamed_items.iter().enumerate() {
                    self.axes.insert(*item_axis, item_idx as i64);
                    assert_eq!(
                        item_views.len(),
                        tensors_for_item.len(),
                        "RingStream item_views count mismatch"
                    );
                    for (&tid, t) in item_views.iter().zip(tensors_for_item.iter()) {
                        self.tensors.insert(tid, t.clone());
                    }
                    let early_ret = self.exec_block(item_body);
                    // Strictly remove `item_views` after `item_body` exits!
                    for &tid in item_views {
                        self.tensors.remove(&tid);
                    }
                    if let Some(ret) = early_ret {
                        restore_axis(&mut self.axes, *item_axis, prev_ax);
                        return Some(ret);
                    }
                }
                restore_axis(&mut self.axes, *item_axis, prev_ax);
                return self.exec_ring_branch(
                    key,
                    outcome,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    joins,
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
                let rec = self.eval_index(record) as u32;
                let _lane_idx = self.eval_index(lane);
                let ep = self.eval_pure(epoch).bits();
                let key = MockRingKey {
                    ring: *ring,
                    record: rec,
                    epoch: ep,
                };
                let status = self.rings.peek(key);
                self.vals
                    .insert(*status_out, ReferenceScalar::U64(encode_peek_status(status)));
            }
            StmtV2::RingRetire { ring, lease_in, .. } => {
                let key = self.consume_live_lease(*ring, *lease_in);
                self.rings.retired.push(key);
            }
            StmtV2::RingDrain { ring, lease_in, .. } => {
                let key = self.consume_live_lease(*ring, *lease_in);
                self.rings.drained.push(key);
            }
        }
        None
    }

    fn consume_live_lease(&mut self, ring: RingId, lease: LeaseValId) -> MockRingKey {
        let entry = self
            .leases
            .get_mut(&lease)
            .unwrap_or_else(|| panic!("unbound LeaseValId({lease:?})"));
        assert!(
            !entry.consumed,
            "linear LeaseValId({lease:?}) already consumed"
        );
        assert_eq!(
            entry.key.ring, ring,
            "LeaseValId({lease:?}) belongs to {:?}, not {:?}",
            entry.key.ring, ring
        );
        entry.consumed = true;
        entry.key
    }

    fn exec_ring_branch(
        &mut self,
        key: MockRingKey,
        outcome: MockRingOutcome,
        ready_arm: &RingReadyArm,
        timed_out_arm: &RingDrainingArm,
        cancelled_arm: &RingDrainingArm,
        joins: &[(RegionParam, RegionValue, RegionValue, RegionValue)],
    ) -> Option<InterpValue> {
        match outcome {
            MockRingOutcome::Ready { ready_views, .. } => {
                assert_eq!(
                    ready_arm.ready_views.len(),
                    ready_views.len(),
                    "RingReadyArm ready_views count mismatch"
                );
                self.leases.insert(
                    ready_arm.lease_out,
                    LiveLease {
                        key,
                        consumed: false,
                    },
                );
                for (&tid, t) in ready_arm.ready_views.iter().zip(ready_views.into_iter()) {
                    self.tensors.insert(tid, t);
                }
                let ret = self.exec_block(&ready_arm.body);
                // Strictly remove `ready_views` when leaving `Ready` arm!
                for &tid in &ready_arm.ready_views {
                    self.tensors.remove(&tid);
                }
                if let Some(r) = ret {
                    return Some(r);
                }
                for (param, r_val, _, _) in joins {
                    self.bind_region_param_from_value(param, r_val);
                }
            }
            MockRingOutcome::TimedOut { .. } | MockRingOutcome::Pending => {
                self.leases.insert(
                    timed_out_arm.lease_out,
                    LiveLease {
                        key,
                        consumed: false,
                    },
                );
                if let Some(r) = self.exec_block(&timed_out_arm.body) {
                    return Some(r);
                }
                for (param, _, t_val, _) in joins {
                    self.bind_region_param_from_value(param, t_val);
                }
            }
            MockRingOutcome::Cancelled { .. } => {
                self.leases.insert(
                    cancelled_arm.lease_out,
                    LiveLease {
                        key,
                        consumed: false,
                    },
                );
                if let Some(r) = self.exec_block(&cancelled_arm.body) {
                    return Some(r);
                }
                for (param, _, _, c_val) in joins {
                    self.bind_region_param_from_value(param, c_val);
                }
            }
        }
        None
    }

    fn exec_nested_loops(&mut self, axes: &[IterationDomain], body: &BlockV2) -> Option<InterpValue> {
        if let Some((first, rest)) = axes.split_first() {
            let pts = self.enumerate_domain(first);
            for (ax_binds, val_binds) in pts {
                let saved_axes: Vec<(AxisId, Option<i64>)> = ax_binds
                    .iter()
                    .map(|&(a, _)| (a, self.axes.get(&a).copied()))
                    .collect();
                let saved_vals: Vec<(ValId, Option<ReferenceScalar>)> = val_binds
                    .iter()
                    .map(|&(v, _)| (v, self.vals.get(&v).copied()))
                    .collect();
                for (a, val) in ax_binds {
                    self.axes.insert(a, val);
                }
                for (v, val) in val_binds {
                    self.vals.insert(v, val);
                }
                let res = self.exec_nested_loops(rest, body);
                for (a, prev) in saved_axes {
                    restore_axis(&mut self.axes, a, prev);
                }
                for (v, prev) in saved_vals {
                    restore_val(&mut self.vals, v, prev);
                }
                if let Some(ret) = res {
                    return Some(ret);
                }
            }
            None
        } else {
            self.exec_block(body)
        }
    }

    fn exec_reduce_by_index(
        &mut self,
        iter_domain: &IterationDomain,
        op: ScatterMonoidOp,
        dst: TensorId,
        dtype: DType,
        body: &BlockV2,
    ) {
        let dst_rank = self.tensor(dst).shape.len();
        let pts = self.enumerate_domain(iter_domain);
        for (ax_binds, val_binds) in pts {
            let saved_axes: Vec<(AxisId, Option<i64>)> = ax_binds
                .iter()
                .map(|&(a, _)| (a, self.axes.get(&a).copied()))
                .collect();
            let saved_vals: Vec<(ValId, Option<ReferenceScalar>)> = val_binds
                .iter()
                .map(|&(v, _)| (v, self.vals.get(&v).copied()))
                .collect();
            for (a, val) in ax_binds {
                self.axes.insert(a, val);
            }
            for (v, val) in val_binds {
                self.vals.insert(v, val);
            }

            self.exec_block(body);
            // Yield convention:
            // - `[guard_bool, idx0, ..., idx_{r-1}, contrib]` (len == dst_rank + 2)
            // - `[idx0, ..., idx_{r-1}, contrib]` (len == dst_rank + 1)
            let yields = &body.yields;
            if yields.len() == dst_rank + 2 || yields.len() == dst_rank + 1 {
                let (active, idx_start) = if yields.len() == dst_rank + 2 {
                    let g = self.eval_yield_scalar(&yields[0]);
                    (g.bits() != 0, 1)
                } else {
                    (true, 0)
                };
                if active {
                    let mut idxs = Vec::with_capacity(dst_rank);
                    for y in &yields[idx_start..idx_start + dst_rank] {
                        idxs.push(scalar_to_i64(self.eval_yield_scalar(y)));
                    }
                    let contrib = eval_cast(dtype, self.eval_yield_scalar(&yields[idx_start + dst_rank]));
                    let cur = eval_cast(dtype, self.tensor(dst).read(&idxs));
                    let combined = apply_scatter_op(op, cur, contrib, dtype);
                    self.tensor_mut(dst).write(&idxs, combined);
                }
            }

            for (a, prev) in saved_axes {
                restore_axis(&mut self.axes, a, prev);
            }
            for (v, prev) in saved_vals {
                restore_val(&mut self.vals, v, prev);
            }
        }
    }

    fn exec_contract(&mut self, spec: &ContractSpec) {
        let outer_axes: Vec<(AxisId, i64)> = spec
            .batch_axes
            .iter()
            .chain(&spec.m_axes)
            .chain(&spec.n_axes)
            .filter(|ca| !self.axes.contains_key(&ca.axis))
            .map(|ca| (ca.axis, self.eval_sym(&ca.extent)))
            .collect();
        let k_axes: Vec<(AxisId, i64)> = spec
            .k_axes
            .iter()
            .map(|ca| (ca.axis, self.eval_sym(&ca.extent)))
            .collect();

        self.exec_contract_outer(&outer_axes, &k_axes, spec);
    }

    fn exec_contract_outer(
        &mut self,
        outer_axes: &[(AxisId, i64)],
        k_axes: &[(AxisId, i64)],
        spec: &ContractSpec,
    ) {
        if let Some((&(axis, extent), rest)) = outer_axes.split_first() {
            let prev = self.axes.get(&axis).copied();
            for i in 0..extent {
                self.axes.insert(axis, i);
                self.exec_contract_outer(rest, k_axes, spec);
            }
            restore_axis(&mut self.axes, axis, prev);
        } else {
            let mut acc = reference_math::integer_literal(spec.accum_dtype, 0);
            self.exec_contract_k(k_axes, spec, &mut acc);

            // Bind first-class outputs independent of epilogue.
            if let Some(ep) = &spec.epilogue {
                self.vals.insert(ep.accum_val, acc);
                self.exec_block(&ep.body);
                if ep.body.yields.len() == spec.outputs.len() {
                    for ((dst, dtype), y) in spec.outputs.iter().zip(ep.body.yields.iter()) {
                        let v = eval_cast(*dtype, self.eval_yield_scalar(y));
                        self.vals.insert(*dst, v);
                    }
                } else {
                    for &(dst, dtype) in &spec.outputs {
                        self.vals.insert(dst, eval_cast(dtype, acc));
                    }
                }
            } else {
                for &(dst, dtype) in &spec.outputs {
                    self.vals.insert(dst, eval_cast(dtype, acc));
                }
            }
        }
    }

    fn exec_contract_k(
        &mut self,
        k_axes: &[(AxisId, i64)],
        spec: &ContractSpec,
        acc: &mut ReferenceScalar,
    ) {
        if let Some((&(axis, extent), rest)) = k_axes.split_first() {
            let prev = self.axes.get(&axis).copied();
            for i in 0..extent {
                self.axes.insert(axis, i);
                self.exec_contract_k(rest, spec, acc);
            }
            restore_axis(&mut self.axes, axis, prev);
        } else {
            let lhs_idxs: Vec<i64> = spec
                .lhs
                .access_map
                .iter()
                .map(|e| self.eval_index(e))
                .collect();
            let rhs_idxs: Vec<i64> = spec
                .rhs
                .access_map
                .iter()
                .map(|e| self.eval_index(e))
                .collect();
            let a = self.read_contract_operand(&spec.lhs, &lhs_idxs, spec.accum_dtype);
            let b = self.read_contract_operand(&spec.rhs, &rhs_idxs, spec.accum_dtype);
            let prod = eval_binary(BinaryOp::Mul, a, b, spec.accum_dtype);
            *acc = eval_binary(BinaryOp::Add, *acc, prod, spec.accum_dtype);
        }
    }

    fn read_contract_operand(
        &self,
        op: &super::ContractOperand,
        idxs: &[i64],
        accum_dtype: DType,
    ) -> ReferenceScalar {
        let raw = self.tensor(op.tensor).read(idxs);
        let repr_dtype = registry::representation_info(op.use_repr).decoded;
        let mut val = eval_cast(accum_dtype, eval_cast(repr_dtype, raw));
        // Honor multi-plane auxiliary scale plane if present (`aux_planes[0]`).
        if let Some(&scale_tid) = op.aux_planes.first() {
            let scale_t = self.tensor(scale_tid);
            let scale_idxs: Vec<i64> = idxs
                .iter()
                .zip(scale_t.shape.iter())
                .map(|(&idx, &dim)| {
                    if dim == 0 {
                        0
                    } else if (idx as usize) < dim {
                        idx
                    } else {
                        let full_dim = self
                            .tensor(op.tensor)
                            .shape
                            .get(idxs.len().saturating_sub(1))
                            .copied()
                            .unwrap_or(dim);
                        let group = (full_dim / dim).max(1) as i64;
                        (idx / group).min((dim - 1) as i64)
                    }
                })
                .collect();
            let scale = eval_cast(accum_dtype, scale_t.read(&scale_idxs));
            val = eval_binary(BinaryOp::Mul, val, scale, accum_dtype);
        }
        val
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_repack(
        &mut self,
        op: crate::RepackOp,
        src: TensorId,
        dst: TensorId,
        src_batch_indices: &[PureExpr],
        src_byte_offset: Option<&PureExpr>,
        dst_batch_indices: &[PureExpr],
        row_unit: Option<&PureExpr>,
        k_unit: &PureExpr,
    ) {
        let src_batch: Vec<i64> = src_batch_indices
            .iter()
            .map(|e| self.eval_index(e))
            .collect();
        let dst_batch: Vec<i64> = dst_batch_indices
            .iter()
            .map(|e| self.eval_index(e))
            .collect();
        let src_byte_off: usize = match src_byte_offset {
            Some(off_expr) => {
                let v = self.eval_index(off_expr);
                assert!(v >= 0, "negative StmtV2::Repack src_byte_offset: {v}");
                v as usize
            }
            None => 0,
        };
        let ku = self.eval_index(k_unit) as u64;
        let src_t = self.tensor(src).clone();
        let dst_t = self.tensor(dst).clone();
        let src_extents = src_t.shape.clone();
        let dst_extents = dst_t.shape.clone();
        let src_rank = src_extents.len();
        let dst_rank = dst_extents.len();
        let dst_dtype = dst_t.dtype;
        let dst_repr = dst_t.repr;
        let src_repr = src_t.repr;
        let k_len = dst_extents[dst_rank - 1] as u64;
        let (rows_per_unit, k_start, k_end) = match op {
            crate::RepackOp::Convert(conversion) => {
                let geom = crate::repack_unit_geometry(conversion);
                let ks = ku * geom.k_unit_packets * geom.group;
                let ke = ((ku + 1) * geom.k_unit_packets * geom.group).min(k_len);
                (geom.rows_per_unit, ks, ke)
            }
            crate::RepackOp::Identity(_) => {
                if ku == 0 {
                    (1, 0, k_len)
                } else {
                    (1, 0, 0)
                }
            }
        };

        let decode_f64 = |v: f64, dtype: DType| -> ReferenceScalar {
            eval_cast(dtype, ReferenceScalar::F32((v as f32).to_bits()))
        };

        let repacked_matrix: Option<Vec<f64>> = if let Some(raw) = &src_t.encoded_bytes {
            let slice_shape = if row_unit.is_some() {
                vec![dst_extents[dst_rank - 2], dst_extents[dst_rank - 1]]
            } else {
                vec![dst_extents[dst_rank - 1]]
            };
            let slice_bytes =
                seismic_lang::interp::TensorData::encoded_byte_len(src_repr, &slice_shape)
                    .expect("valid encoded slice byte length");
            let mut batch_lin = 0usize;
            for (b_i, &b_idx) in src_batch.iter().enumerate() {
                let stride: usize = src_extents[b_i + 1..src_rank - slice_shape.len()]
                    .iter()
                    .product();
                batch_lin += (b_idx as usize) * stride;
            }
            let start = src_byte_off + batch_lin * slice_bytes;
            let end = start + slice_bytes;
            let td = match op {
                crate::RepackOp::Convert(conversion) => {
                    let dst_bytes =
                        seismic_lang::interp::repack(conversion, &slice_shape, &raw[start..end])
                            .expect("valid repack conversion");
                    seismic_lang::interp::TensorData::encoded(dst_repr, slice_shape, dst_bytes)
                        .expect("valid repacked destination")
                }
                crate::RepackOp::Identity(_) => seismic_lang::interp::TensorData::encoded(
                    src_repr,
                    slice_shape,
                    raw[start..end].to_vec(),
                )
                .expect("valid identity encoded slice"),
            };
            Some(td.values().expect("decode repack values"))
        } else {
            None
        };

        if let Some(ru_expr) = row_unit {
            let ru = self.eval_index(ru_expr) as u64;
            let n_len = dst_extents[dst_rank - 2] as u64;
            let r_start = ru * rows_per_unit;
            let r_end = (r_start + rows_per_unit).min(n_len);
            let mut src_idxs = src_batch;
            src_idxs.push(0);
            src_idxs.push(0);
            let mut dst_idxs = dst_batch;
            dst_idxs.push(0);
            dst_idxs.push(0);
            for r in r_start..r_end {
                src_idxs[src_rank - 2] = r as i64;
                dst_idxs[dst_rank - 2] = r as i64;
                for k in k_start..k_end {
                    src_idxs[src_rank - 1] = k as i64;
                    dst_idxs[dst_rank - 1] = k as i64;
                    let val = if let Some(ref mat) = repacked_matrix {
                        decode_f64(mat[(r as usize) * (k_len as usize) + (k as usize)], dst_dtype)
                    } else {
                        eval_cast(dst_dtype, src_t.read(&src_idxs))
                    };
                    self.tensor_mut(dst).write(&dst_idxs, val);
                }
            }
        } else {
            let mut src_idxs = src_batch;
            src_idxs.push(0);
            let mut dst_idxs = dst_batch;
            dst_idxs.push(0);
            for k in k_start..k_end {
                src_idxs[src_rank - 1] = k as i64;
                dst_idxs[dst_rank - 1] = k as i64;
                let val = if let Some(ref mat) = repacked_matrix {
                    decode_f64(mat[k as usize], dst_dtype)
                } else {
                    eval_cast(dst_dtype, src_t.read(&src_idxs))
                };
                self.tensor_mut(dst).write(&dst_idxs, val);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_reduce(
        &mut self,
        iter_domain: &IterationDomain,
        law: &CertifiedLaw,
        pre_prune_body: Option<&BlockV2>,
        prune: Option<&PruneCert>,
        element_body: &BlockV2,
        outputs: &[ReduceOutput],
    ) {
        let pts = self.enumerate_domain(iter_domain);

        match law {
            CertifiedLaw::ProductMonoid { components } => {
                let mut states: Vec<ReduceAcc> = components
                    .iter()
                    .map(|c| self.init_reduce_acc(c))
                    .collect();

                for (ax_binds, val_binds) in pts {
                    let saved_axes: Vec<(AxisId, Option<i64>)> = ax_binds
                        .iter()
                        .map(|&(a, _)| (a, self.axes.get(&a).copied()))
                        .collect();
                    let saved_vals: Vec<(ValId, Option<ReferenceScalar>)> = val_binds
                        .iter()
                        .map(|&(v, _)| (v, self.vals.get(&v).copied()))
                        .collect();
                    for (a, val) in ax_binds {
                        self.axes.insert(a, val);
                    }
                    for (v, val) in val_binds {
                        self.vals.insert(v, val);
                    }

                    // 1. Always execute `pre_prune_body` unconditionally.
                    if let Some(pre) = pre_prune_body {
                        self.prune_stats.pre_prune_runs += 1;
                        self.exec_block(pre);
                        if let Some(cert) = prune {
                            // Fold pre_prune_components from `pre.yields`.
                            for (yi, &comp_idx) in cert.pre_prune_components.iter().enumerate() {
                                if let Some(y) = pre.yields.get(yi) {
                                    let val = self.eval_yield_scalar(y);
                                    fold_scalar_component(
                                        &components[comp_idx],
                                        &mut states[comp_idx],
                                        &[val],
                                    );
                                }
                            }
                        }
                    }

                    // 2. Check prune gate.
                    let should_prune = if let Some(cert) = prune {
                        self.check_prune_gate(cert, &states)
                    } else {
                        false
                    };

                    if should_prune {
                        self.prune_stats.pruned += 1;
                    } else {
                        self.prune_stats.evaluated += 1;
                        self.exec_block(element_body);
                        let target_indices: Vec<usize> = if let Some(cert) = prune {
                            cert.identity_pruned_components.clone()
                        } else {
                            (0..components.len()).collect()
                        };
                        let mut y_cursor = 0usize;
                        for (pos, &comp_idx) in target_indices.iter().enumerate() {
                            let min_rest: usize = target_indices[pos + 1..]
                                .iter()
                                .map(|&ci| component_min_yield_arity(&components[ci]))
                                .sum();
                            let arity = component_yield_arity_exact(
                                &components[comp_idx],
                                &element_body.yields[y_cursor..],
                                min_rest,
                            );
                            let slice: Vec<ReferenceScalar> = element_body.yields
                                [y_cursor..y_cursor + arity]
                                .iter()
                                .map(|y| self.eval_yield_scalar(y))
                                .collect();
                            y_cursor += arity;
                            fold_scalar_component(
                                &components[comp_idx],
                                &mut states[comp_idx],
                                &slice,
                            );
                        }
                        assert_eq!(
                            y_cursor,
                            element_body.yields.len(),
                            "ProductMonoid element_body yielded {} values, expected {y_cursor}",
                            element_body.yields.len()
                        );
                    }

                    for (a, prev) in saved_axes {
                        restore_axis(&mut self.axes, a, prev);
                    }
                    for (v, prev) in saved_vals {
                        restore_val(&mut self.vals, v, prev);
                    }
                }

                // Write out all product monoid component results to `outputs` in order.
                let mut out_cursor = 0usize;
                for (comp, acc) in components.iter().zip(states.into_iter()) {
                    out_cursor += self.write_reduce_outputs(comp, acc, &outputs[out_cursor..]);
                }
            }
            _ => {
                let mut acc = self.init_reduce_acc(law);
                for (ax_binds, val_binds) in pts {
                    let saved_axes: Vec<(AxisId, Option<i64>)> = ax_binds
                        .iter()
                        .map(|&(a, _)| (a, self.axes.get(&a).copied()))
                        .collect();
                    let saved_vals: Vec<(ValId, Option<ReferenceScalar>)> = val_binds
                        .iter()
                        .map(|&(v, _)| (v, self.vals.get(&v).copied()))
                        .collect();
                    for (a, val) in ax_binds {
                        self.axes.insert(a, val);
                    }
                    for (v, val) in val_binds {
                        self.vals.insert(v, val);
                    }

                    if let Some(pre) = pre_prune_body {
                        self.prune_stats.pre_prune_runs += 1;
                        self.exec_block(pre);
                    }

                    self.prune_stats.evaluated += 1;
                    self.exec_block(element_body);
                    self.fold_single_law(law, &mut acc, element_body);

                    for (a, prev) in saved_axes {
                        restore_axis(&mut self.axes, a, prev);
                    }
                    for (v, prev) in saved_vals {
                        restore_val(&mut self.vals, v, prev);
                    }
                }

                // Apply optional attention sink after loop for OnlineSoftmaxMerge.
                if let CertifiedLaw::OnlineSoftmaxMerge {
                    homomorphism,
                    sink: Some(sink_expr),
                    ..
                } = law
                {
                    let sink_val = scalar_to_f32(self.eval_pure(sink_expr));
                    if let ReduceAcc::OnlineSoftmax {
                        ref mut m,
                        ref mut l,
                        ref mut vec,
                        ok,
                    } = acc
                    {
                        if ok {
                            if sink_val.is_nan() || m.is_nan() {
                                *m = f32::NAN;
                                *l = f32::NAN;
                                vec.fill(f32::NAN);
                            } else if sink_val > *m {
                                let diff = if *m == sink_val { 0.0 } else { *m - sink_val };
                                let scale = apply_homomorphism(*homomorphism, diff);
                                for v in vec.iter_mut() {
                                    *v *= scale;
                                }
                                *l = *l * scale + 1.0;
                                *m = sink_val;
                            } else {
                                let diff = if sink_val == *m { 0.0 } else { sink_val - *m };
                                *l += apply_homomorphism(*homomorphism, diff);
                            }
                        }
                    }
                }

                self.write_reduce_outputs(law, acc, outputs);
            }
        }
    }

    fn check_prune_gate(&self, cert: &PruneCert, states: &[ReduceAcc]) -> bool {
        match cert.rule {
            LangPruneRule::GumbelPhiloxUpperBound {
                max_noise_bits,
                incumbent_component,
                base_value,
                ..
            } => {
                let max_noise = f32::from_bits(max_noise_bits);
                let Some(&base_scalar) = self.vals.get(&base_value) else {
                    return false;
                };
                let base_f32 = scalar_to_f32(base_scalar);
                if !base_f32.is_finite() {
                    return false;
                }
                let incumbent_score = match &states[incumbent_component] {
                    ReduceAcc::ArgExtreme {
                        best_val,
                        has_winner,
                        ..
                    } => {
                        if !*has_winner {
                            return false;
                        }
                        scalar_to_f32(*best_val)
                    }
                    ReduceAcc::Scalar(s) => scalar_to_f32(*s),
                    _ => return false,
                };
                incumbent_score.is_finite() && (base_f32 + max_noise < incumbent_score)
            }
        }
    }

    fn init_reduce_acc(&self, law: &CertifiedLaw) -> ReduceAcc {
        match law {
            CertifiedLaw::Sum { dtype }
            | CertifiedLaw::BitOr { dtype }
            | CertifiedLaw::BitXor { dtype } => {
                ReduceAcc::Scalar(reference_math::integer_literal(*dtype, 0))
            }
            CertifiedLaw::Prod { dtype } => {
                ReduceAcc::Scalar(reference_math::integer_literal(*dtype, 1))
            }
            CertifiedLaw::BitAnd { dtype } => {
                let all_ones = match dtype {
                    DType::Bool => ReferenceScalar::Bool(true),
                    DType::I32 => ReferenceScalar::I32(-1),
                    DType::U32 => ReferenceScalar::U32(u32::MAX),
                    DType::U64 => ReferenceScalar::U64(u64::MAX),
                    _ => ReferenceScalar::from_bits(*dtype, u64::MAX),
                };
                ReduceAcc::Scalar(all_ones)
            }
            CertifiedLaw::Max { dtype, .. } => ReduceAcc::Scalar(neg_inf_or_min(*dtype)),
            CertifiedLaw::Min { dtype, .. } => ReduceAcc::Scalar(pos_inf_or_max(*dtype)),
            CertifiedLaw::ArgMax {
                val_dtype,
                idx_dtype,
                ..
            } => ReduceAcc::ArgExtreme {
                best_val: neg_inf_or_min(*val_dtype),
                best_idx: absent_index_sentinel(*idx_dtype),
                has_winner: false,
            },
            CertifiedLaw::ArgMin {
                val_dtype,
                idx_dtype,
                ..
            } => ReduceAcc::ArgExtreme {
                best_val: pos_inf_or_max(*val_dtype),
                best_idx: absent_index_sentinel(*idx_dtype),
                has_winner: false,
            },
            CertifiedLaw::FirstMatch { idx_dtype } => ReduceAcc::FirstMatch {
                matched_idx: absent_index_sentinel(*idx_dtype),
                found: false,
            },
            CertifiedLaw::TopK { k, .. } => ReduceAcc::TopK {
                k: *k as usize,
                entries: Vec::new(),
            },
            CertifiedLaw::OnlineSoftmaxMerge { value_extents, .. } => {
                let width: usize = value_extents
                    .iter()
                    .map(|e| self.eval_sym(e) as usize)
                    .product::<usize>()
                    .max(1);
                ReduceAcc::OnlineSoftmax {
                    m: f32::NEG_INFINITY,
                    l: 0.0,
                    vec: vec![0.0; width],
                    ok: false,
                }
            }
            CertifiedLaw::ScatterReduce { .. } => ReduceAcc::Unit,
            CertifiedLaw::ProductMonoid { .. } => {
                unreachable!("ProductMonoid handled at top level")
            }
        }
    }

    fn fold_single_law(&mut self, law: &CertifiedLaw, acc: &mut ReduceAcc, body: &BlockV2) {
        match law {
            CertifiedLaw::OnlineSoftmaxMerge {
                homomorphism,
                pv_value_map,
                nan,
                ..
            } => {
                let ReduceAcc::OnlineSoftmax { m, l, vec, ok } = acc else {
                    unreachable!();
                };
                let width = vec.len();
                let logit = scalar_to_f32(self.eval_yield_scalar(&body.yields[0]));
                let (active, v_vals): (bool, Vec<f32>) = if let Some(pv) = pv_value_map {
                    let active = if body.yields.len() >= 2 {
                        self.eval_yield_scalar(&body.yields[1]).bits() != 0
                    } else {
                        true
                    };
                    if !active {
                        (false, Vec::new())
                    } else {
                        let base_idxs: Vec<i64> = pv
                            .value_access_map
                            .iter()
                            .map(|e| self.eval_index(e))
                            .collect();
                        let v_tensor = self.tensor(pv.value_tensor);
                        let mut vals = Vec::with_capacity(width);
                        for c in 0..width {
                            let mut idxs = base_idxs.clone();
                            if idxs.len() < v_tensor.shape.len() {
                                idxs.push(c as i64);
                            }
                            vals.push(scalar_to_f32(v_tensor.read(&idxs)));
                        }
                        (true, vals)
                    }
                } else if body.yields.len() == 2 {
                    // `[logit, Tensor(v_vec)]` or `[logit, Scalar(v0)]`
                    let vals = match &body.yields[1] {
                        RegionValue::Tensor(tid) => self
                            .tensor(*tid)
                            .data
                            .iter()
                            .map(|&s| scalar_to_f32(s))
                            .collect(),
                        RegionValue::Scalar(e, _) => vec![scalar_to_f32(self.eval_pure(e))],
                        RegionValue::Tuple(items) => items
                            .iter()
                            .map(|i| scalar_to_f32(self.eval_yield_scalar(i)))
                            .collect(),
                    };
                    (true, vals)
                } else if body.yields.len() >= 3 {
                    // `[logit, active_bool, Tensor(v_vec) | Scalar(v0), ...]`
                    let active = self.eval_yield_scalar(&body.yields[1]).bits() != 0;
                    if !active {
                        (false, Vec::new())
                    } else {
                        let vals = if body.yields.len() == 3 {
                            match &body.yields[2] {
                                RegionValue::Tensor(tid) => self
                                    .tensor(*tid)
                                    .data
                                    .iter()
                                    .map(|&s| scalar_to_f32(s))
                                    .collect(),
                                RegionValue::Scalar(e, _) => {
                                    vec![scalar_to_f32(self.eval_pure(e))]
                                }
                                RegionValue::Tuple(items) => items
                                    .iter()
                                    .map(|i| scalar_to_f32(self.eval_yield_scalar(i)))
                                    .collect(),
                            }
                        } else {
                            body.yields[2..]
                                .iter()
                                .map(|y| scalar_to_f32(self.eval_yield_scalar(y)))
                                .collect()
                        };
                        (true, vals)
                    }
                } else {
                    (true, vec![1.0; width])
                };

                if !active {
                    return;
                }
                if logit.is_nan() {
                    match nan {
                        NanPolicy::Ignore => return,
                        NanPolicy::Propagate => {
                            *m = f32::NAN;
                            *l = f32::NAN;
                            vec.fill(f32::NAN);
                            *ok = true;
                            return;
                        }
                    }
                }
                if m.is_nan() {
                    return;
                }
                if !*ok {
                    *m = logit;
                    *l = 1.0;
                    for (dst_c, &src_c) in vec.iter_mut().zip(v_vals.iter()) {
                        *dst_c = src_c;
                    }
                    *ok = true;
                } else {
                    let new_m = m.max(logit);
                    // Guard `(-inf) - (-inf)` (and equal infinities) so two `-inf` scores never yield NaN.
                    let diff_old = if *m == new_m { 0.0 } else { *m - new_m };
                    let diff_new = if logit == new_m { 0.0 } else { logit - new_m };
                    let scale_old = apply_homomorphism(*homomorphism, diff_old);
                    let scale_new = apply_homomorphism(*homomorphism, diff_new);
                    *l = *l * scale_old + scale_new;
                    for (dst_c, &src_c) in vec.iter_mut().zip(v_vals.iter()) {
                        *dst_c = *dst_c * scale_old + src_c * scale_new;
                    }
                    *m = new_m;
                }
            }
            CertifiedLaw::ScatterReduce {
                op,
                dst,
                indices,
                dtype,
                ..
            } => {
                let idxs: Vec<i64> = indices.iter().map(|e| self.eval_index(e)).collect();
                let contrib = eval_cast(*dtype, self.eval_yield_scalar(&body.yields[0]));
                let cur = eval_cast(*dtype, self.tensor(*dst).read(&idxs));
                let next = apply_scatter_op(*op, cur, contrib, *dtype);
                self.tensor_mut(*dst).write(&idxs, next);
            }
            _ => {
                let vals: Vec<ReferenceScalar> = body
                    .yields
                    .iter()
                    .map(|y| self.eval_yield_scalar(y))
                    .collect();
                fold_scalar_component(law, acc, &vals);
            }
        }
    }

    /// Writes the reduced accumulator into `outputs` and returns how many output slots were consumed.
    fn write_reduce_outputs(
        &mut self,
        law: &CertifiedLaw,
        acc: ReduceAcc,
        outputs: &[ReduceOutput],
    ) -> usize {
        match (law, acc) {
            (
                CertifiedLaw::Sum { .. }
                | CertifiedLaw::Prod { .. }
                | CertifiedLaw::Max { .. }
                | CertifiedLaw::Min { .. }
                | CertifiedLaw::BitAnd { .. }
                | CertifiedLaw::BitOr { .. }
                | CertifiedLaw::BitXor { .. },
                ReduceAcc::Scalar(v),
            ) => {
                if let Some(ReduceOutput::Scalar { dst, dtype }) = outputs.first() {
                    self.vals.insert(*dst, eval_cast(*dtype, v));
                    1
                } else {
                    0
                }
            }
            (
                CertifiedLaw::ArgMax { .. } | CertifiedLaw::ArgMin { .. },
                ReduceAcc::ArgExtreme {
                    best_val,
                    best_idx,
                    has_winner,
                },
            ) => {
                let mut used = 0;
                if let Some(ReduceOutput::Scalar { dst, dtype }) = outputs.first() {
                    self.vals.insert(*dst, eval_cast(*dtype, best_val));
                    used += 1;
                }
                if let Some(ReduceOutput::Scalar { dst, dtype }) = outputs.get(1) {
                    self.vals.insert(*dst, eval_cast(*dtype, best_idx));
                    used += 1;
                }
                if let Some(ReduceOutput::Scalar { dst, dtype }) = outputs.get(2) {
                    if *dtype == DType::Bool {
                        self.vals.insert(*dst, ReferenceScalar::Bool(has_winner));
                        used += 1;
                    }
                }
                used
            }
            (
                CertifiedLaw::FirstMatch { .. },
                ReduceAcc::FirstMatch { matched_idx, found },
            ) => {
                let mut used = 0;
                if let Some(ReduceOutput::Scalar { dst, dtype }) = outputs.first() {
                    self.vals.insert(*dst, eval_cast(*dtype, matched_idx));
                    used += 1;
                }
                if let Some(ReduceOutput::Scalar { dst, dtype }) = outputs.get(1) {
                    if *dtype == DType::Bool {
                        self.vals.insert(*dst, ReferenceScalar::Bool(found));
                        used += 1;
                    }
                }
                used
            }
            (
                CertifiedLaw::TopK {
                    k,
                    val_dtype,
                    idx_dtype,
                    ..
                },
                ReduceAcc::TopK { entries, .. },
            ) => {
                let k = *k as usize;
                let mut vals_data = Vec::with_capacity(k);
                let mut idxs_data = Vec::with_capacity(k);
                for rank in 0..k {
                    if let Some(&(v, idx)) = entries.get(rank) {
                        vals_data.push(eval_cast(*val_dtype, v));
                        idxs_data.push(eval_cast(*idx_dtype, idx));
                    } else {
                        vals_data.push(neg_inf_or_min(*val_dtype));
                        idxs_data.push(absent_index_sentinel(*idx_dtype));
                    }
                }
                let val_tensor = InterpTensor::from_scalars(
                    registry::dense(*val_dtype),
                    vec![k],
                    vals_data,
                );
                let idx_tensor = InterpTensor::from_scalars(
                    registry::dense(*idx_dtype),
                    vec![k],
                    idxs_data,
                );

                // Match outputs by dtype: supports `[values, indices]` or `[indices, values]`.
                if outputs.len() >= 2 {
                    if let (
                        ReduceOutput::Tensor { dst: d0, .. },
                        ReduceOutput::Tensor { dst: d1, .. },
                    ) = (&outputs[0], &outputs[1])
                    {
                        let d0_is_int = self
                            .tensors
                            .get(d0)
                            .map(|t| t.dtype.is_int())
                            .unwrap_or(false);
                        if d0_is_int && !val_dtype.is_int() {
                            self.tensors.insert(*d0, idx_tensor);
                            self.tensors.insert(*d1, val_tensor);
                        } else {
                            self.tensors.insert(*d0, val_tensor);
                            self.tensors.insert(*d1, idx_tensor);
                        }
                        return 2;
                    }
                }
                if let Some(ReduceOutput::Tensor { dst, .. }) = outputs.first() {
                    self.tensors.insert(*dst, val_tensor);
                    return 1;
                }
                0
            }
            (
                CertifiedLaw::OnlineSoftmaxMerge {
                    accum_dtype,
                    summary_maps,
                    ..
                },
                ReduceAcc::OnlineSoftmax { m, l, vec, ok },
            ) => {
                let mut summary_idx = 0usize;
                for out in outputs {
                    match out {
                        ReduceOutput::Tensor { dst, .. } => {
                            let data: Vec<ReferenceScalar> = vec
                                .iter()
                                .map(|&x| {
                                    eval_cast(*accum_dtype, ReferenceScalar::F32(x.to_bits()))
                                })
                                .collect();
                            let t = InterpTensor::from_scalars(
                                registry::dense(*accum_dtype),
                                vec![vec.len()],
                                data,
                            );
                            self.tensors.insert(*dst, t);
                        }
                        ReduceOutput::Scalar { dst, dtype } => {
                            let kind = summary_maps
                                .get(summary_idx)
                                .copied()
                                .unwrap_or(SoftmaxSummaryKind::MaxScore);
                            summary_idx += 1;
                            let val = match kind {
                                SoftmaxSummaryKind::MaxScore => {
                                    eval_cast(*dtype, ReferenceScalar::F32(m.to_bits()))
                                }
                                SoftmaxSummaryKind::SumExp => {
                                    eval_cast(*dtype, ReferenceScalar::F32(l.to_bits()))
                                }
                                SoftmaxSummaryKind::ValidBit => ReferenceScalar::Bool(ok),
                            };
                            self.vals.insert(*dst, val);
                        }
                    }
                }
                outputs.len()
            }
            (_, ReduceAcc::Unit) => 0,
            (law, acc) => panic!("mismatched Reduce law {law:?} and accumulator {acc:?}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_scan(
        &mut self,
        iter_domain: &IterationDomain,
        law: &RecurrenceLaw,
        segment_reset: Option<&PureExpr>,
        state_in: &[RegionValue],
        state_out: &[RegionParam],
        tape_outputs: &[super::TapeOutputDesc],
        checkpoints: &[super::CheckpointDesc],
    ) {
        let pts = self.enumerate_domain(iter_domain);
        match law {
            RecurrenceLaw::Rank1Affine {
                key_dim,
                value_dim,
                state_dtype,
                per_channel_decay,
                q,
                k,
                v,
                decay,
                beta,
            } => {
                let kd = self.eval_sym(key_dim) as usize;
                let vd = self.eval_sym(value_dim) as usize;
                let init_state = self.extract_state_matrix(state_in, vd, kd);
                let mut state = init_state.clone();

                for (step_ord, (ax_binds, val_binds)) in pts.into_iter().enumerate() {
                    let saved_axes: Vec<(AxisId, Option<i64>)> = ax_binds
                        .iter()
                        .map(|&(a, _)| (a, self.axes.get(&a).copied()))
                        .collect();
                    let saved_vals: Vec<(ValId, Option<ReferenceScalar>)> = val_binds
                        .iter()
                        .map(|&(vid, _)| (vid, self.vals.get(&vid).copied()))
                        .collect();
                    let step_t = ax_binds.last().map(|&(_, val)| val).unwrap_or(step_ord as i64);
                    for (a, val) in ax_binds {
                        self.axes.insert(a, val);
                    }
                    for (vid, val) in val_binds {
                        self.vals.insert(vid, val);
                    }

                    if let Some(reset) = segment_reset {
                        if self.eval_pure(reset).bits() != 0 {
                            state = init_state.clone();
                        }
                    }

                    let q_vec: Vec<f32> = (0..kd)
                        .map(|ki| scalar_to_f32(self.tensor(*q).read(&[step_t, ki as i64])))
                        .collect();
                    let k_vec: Vec<f32> = (0..kd)
                        .map(|ki| scalar_to_f32(self.tensor(*k).read(&[step_t, ki as i64])))
                        .collect();
                    let v_vec: Vec<f32> = (0..vd)
                        .map(|vi| scalar_to_f32(self.tensor(*v).read(&[step_t, vi as i64])))
                        .collect();
                    let d_vec: Vec<f32> = if *per_channel_decay {
                        (0..kd)
                            .map(|ki| scalar_to_f32(self.tensor(*decay).read(&[step_t, ki as i64])))
                            .collect()
                    } else {
                        let g_t = scalar_to_f32(self.tensor(*decay).read(&[step_t]));
                        vec![g_t; kd]
                    };
                    let b_t = scalar_to_f32(self.tensor(*beta).read(&[step_t]));

                    // Exact Rank-1 Affine recurrence step:
                    // S' = D_t * S + u * k^T, where u = b_t * (v - (D_t * S) * k), y = S' * q
                    let mut u_vec = vec![0.0f32; vd];
                    let mut y_vec = vec![0.0f32; vd];
                    for vi in 0..vd {
                        let mut sk = 0.0f32;
                        for ki in 0..kd {
                            sk += (d_vec[ki] * state[vi * kd + ki]) * k_vec[ki];
                        }
                        let u = b_t * (v_vec[vi] - sk);
                        u_vec[vi] = u;
                        let mut y = 0.0f32;
                        for ki in 0..kd {
                            let s_next = d_vec[ki] * state[vi * kd + ki] + u * k_vec[ki];
                            state[vi * kd + ki] = s_next;
                            y += s_next * q_vec[ki];
                        }
                        y_vec[vi] = y;
                    }

                    // Write tape outputs: first tape gets per-step output `y`, second (if present) gets innovation `u`.
                    for (tape_idx, tape) in tape_outputs.iter().enumerate() {
                        let src_vec = if tape_idx == 0 { &y_vec } else { &u_vec };
                        let base_idxs: Vec<i64> =
                            tape.indices.iter().map(|e| self.eval_index(e)).collect();
                        let t_rank = self.tensor(tape.tensor).shape.len();
                        for (vi, &val) in src_vec.iter().enumerate() {
                            let mut idxs = base_idxs.clone();
                            if idxs.len() < t_rank {
                                idxs.push(vi as i64);
                            }
                            let sc = eval_cast(tape.dtype, ReferenceScalar::F32(val.to_bits()));
                            self.tensor_mut(tape.tensor).write(&idxs, sc);
                        }
                    }

                    // Periodic checkpoints (unified for both scalar and per-channel decay).
                    for cp in checkpoints {
                        if let Some(stride_expr) = &cp.stride_steps {
                            let stride = self.eval_sym(stride_expr) as usize;
                            if stride > 0 && (step_ord + 1) % stride == 0 {
                                self.write_state_matrix(cp.tensor, &state, vd, kd, *state_dtype);
                            }
                        }
                    }

                    for (a, prev) in saved_axes {
                        restore_axis(&mut self.axes, a, prev);
                    }
                    for (vid, prev) in saved_vals {
                        restore_val(&mut self.vals, vid, prev);
                    }
                }

                // Boundary checkpoints (`stride_steps == None`).
                for cp in checkpoints {
                    if cp.stride_steps.is_none() {
                        self.write_state_matrix(cp.tensor, &state, vd, kd, *state_dtype);
                    }
                }

                // Write final recurrent state to `state_out[0]`.
                if let Some(RegionParam::Tensor(dst)) = state_out.first() {
                    self.write_state_matrix(*dst, &state, vd, kd, *state_dtype);
                }
            }
            RecurrenceLaw::DiagonalAffine {
                state_dim,
                channel_dim,
                state_dtype,
                decay,
                input_proj,
                output_proj,
                input,
            } => {
                let sd = self.eval_sym(state_dim) as usize;
                let hd = self.eval_sym(channel_dim) as usize;
                let init_state = self.extract_state_matrix(state_in, hd, sd);
                let mut state = init_state.clone();

                for (step_ord, (ax_binds, val_binds)) in pts.into_iter().enumerate() {
                    let saved_axes: Vec<(AxisId, Option<i64>)> = ax_binds
                        .iter()
                        .map(|&(a, _)| (a, self.axes.get(&a).copied()))
                        .collect();
                    let saved_vals: Vec<(ValId, Option<ReferenceScalar>)> = val_binds
                        .iter()
                        .map(|&(vid, _)| (vid, self.vals.get(&vid).copied()))
                        .collect();
                    let step_t = ax_binds.last().map(|&(_, val)| val).unwrap_or(step_ord as i64);
                    for (a, val) in ax_binds {
                        self.axes.insert(a, val);
                    }
                    for (vid, val) in val_binds {
                        self.vals.insert(vid, val);
                    }

                    if let Some(reset) = segment_reset {
                        if self.eval_pure(reset).bits() != 0 {
                            state = init_state.clone();
                        }
                    }

                    let mut y_vec = vec![0.0f32; hd];
                    for hi in 0..hd {
                        let a_t = scalar_to_f32(self.tensor(*decay).read(&[step_t, hi as i64]));
                        let x_t = scalar_to_f32(self.tensor(*input).read(&[step_t, hi as i64]));
                        let mut y = 0.0f32;
                        for si in 0..sd {
                            let b_t =
                                scalar_to_f32(self.tensor(*input_proj).read(&[step_t, si as i64]));
                            let c_t =
                                scalar_to_f32(self.tensor(*output_proj).read(&[step_t, si as i64]));
                            let s_next = a_t * state[hi * sd + si] + b_t * x_t;
                            state[hi * sd + si] = s_next;
                            y += c_t * s_next;
                        }
                        y_vec[hi] = y;
                    }

                    for tape in tape_outputs {
                        let base_idxs: Vec<i64> =
                            tape.indices.iter().map(|e| self.eval_index(e)).collect();
                        let t_rank = self.tensor(tape.tensor).shape.len();
                        for (hi, &val) in y_vec.iter().enumerate() {
                            let mut idxs = base_idxs.clone();
                            if idxs.len() < t_rank {
                                idxs.push(hi as i64);
                            }
                            let sc = eval_cast(tape.dtype, ReferenceScalar::F32(val.to_bits()));
                            self.tensor_mut(tape.tensor).write(&idxs, sc);
                        }
                    }

                    for cp in checkpoints {
                        if let Some(stride_expr) = &cp.stride_steps {
                            let stride = self.eval_sym(stride_expr) as usize;
                            if stride > 0 && (step_ord + 1) % stride == 0 {
                                self.write_state_matrix(cp.tensor, &state, hd, sd, *state_dtype);
                            }
                        }
                    }

                    for (a, prev) in saved_axes {
                        restore_axis(&mut self.axes, a, prev);
                    }
                    for (vid, prev) in saved_vals {
                        restore_val(&mut self.vals, vid, prev);
                    }
                }

                for cp in checkpoints {
                    if cp.stride_steps.is_none() {
                        self.write_state_matrix(cp.tensor, &state, hd, sd, *state_dtype);
                    }
                }
                if let Some(RegionParam::Tensor(dst)) = state_out.first() {
                    self.write_state_matrix(*dst, &state, hd, sd, *state_dtype);
                }
            }
            RecurrenceLaw::OrderedStep {
                state_dtypes,
                step_body,
            } => {
                let init_vals: Vec<ReferenceScalar> = state_in
                    .iter()
                    .zip(state_dtypes.iter())
                    .map(|(rv, dt)| eval_cast(*dt, self.eval_yield_scalar(rv)))
                    .collect();
                let mut cur_vals = init_vals.clone();

                for (step_ord, (ax_binds, val_binds)) in pts.into_iter().enumerate() {
                    let saved_axes: Vec<(AxisId, Option<i64>)> = ax_binds
                        .iter()
                        .map(|&(a, _)| (a, self.axes.get(&a).copied()))
                        .collect();
                    let saved_vals: Vec<(ValId, Option<ReferenceScalar>)> = val_binds
                        .iter()
                        .map(|&(vid, _)| (vid, self.vals.get(&vid).copied()))
                        .collect();
                    for (a, val) in ax_binds {
                        self.axes.insert(a, val);
                    }
                    for (vid, val) in val_binds {
                        self.vals.insert(vid, val);
                    }

                    if let Some(reset) = segment_reset {
                        if self.eval_pure(reset).bits() != 0 {
                            cur_vals = init_vals.clone();
                        }
                    }

                    for (param, &v) in step_body.params.iter().zip(cur_vals.iter()) {
                        if let RegionParam::Scalar(vid, dt) = param {
                            self.vals.insert(*vid, eval_cast(*dt, v));
                        }
                    }

                    self.exec_block(step_body);

                    cur_vals = step_body
                        .yields
                        .iter()
                        .zip(state_dtypes.iter())
                        .map(|(y, dt)| eval_cast(*dt, self.eval_yield_scalar(y)))
                        .collect();

                    for (tape_idx, tape) in tape_outputs.iter().enumerate() {
                        if let Some(&v) = cur_vals.get(tape_idx) {
                            let idxs: Vec<i64> =
                                tape.indices.iter().map(|e| self.eval_index(e)).collect();
                            self.tensor_mut(tape.tensor)
                                .write(&idxs, eval_cast(tape.dtype, v));
                        }
                    }

                    // Periodic checkpoints for OrderedStep.
                    for cp in checkpoints {
                        if let Some(stride_expr) = &cp.stride_steps {
                            let stride = self.eval_sym(stride_expr) as usize;
                            if stride > 0 && (step_ord + 1) % stride == 0 {
                                let cp_t = InterpTensor::from_scalars(
                                    registry::dense(state_dtypes.first().copied().unwrap_or(DType::F32)),
                                    vec![cur_vals.len().max(1)],
                                    cur_vals.clone(),
                                );
                                self.tensors.insert(cp.tensor, cp_t);
                            }
                        }
                    }

                    for (a, prev) in saved_axes {
                        restore_axis(&mut self.axes, a, prev);
                    }
                    for (vid, prev) in saved_vals {
                        restore_val(&mut self.vals, vid, prev);
                    }
                }

                // Boundary checkpoints for OrderedStep.
                for cp in checkpoints {
                    if cp.stride_steps.is_none() {
                        let cp_t = InterpTensor::from_scalars(
                            registry::dense(state_dtypes.first().copied().unwrap_or(DType::F32)),
                            vec![cur_vals.len().max(1)],
                            cur_vals.clone(),
                        );
                        self.tensors.insert(cp.tensor, cp_t);
                    }
                }

                for (out_p, &v) in state_out.iter().zip(cur_vals.iter()) {
                    if let RegionParam::Scalar(vid, dt) = out_p {
                        self.vals.insert(*vid, eval_cast(*dt, v));
                    }
                }
            }
        }
    }

    fn extract_state_matrix(&self, state_in: &[RegionValue], rows: usize, cols: usize) -> Vec<f32> {
        if let Some(RegionValue::Tensor(tid)) = state_in.first() {
            let t = self.tensor(*tid);
            assert_eq!(
                t.data.len(),
                rows * cols,
                "Scan state_in tensor len {} != {}x{}",
                t.data.len(),
                rows,
                cols
            );
            t.data.iter().map(|&s| scalar_to_f32(s)).collect()
        } else {
            vec![0.0f32; rows * cols]
        }
    }

    fn write_state_matrix(
        &mut self,
        dst: TensorId,
        state: &[f32],
        rows: usize,
        cols: usize,
        dtype: DType,
    ) {
        let data: Vec<ReferenceScalar> = state
            .iter()
            .map(|&v| eval_cast(dtype, ReferenceScalar::F32(v.to_bits())))
            .collect();
        let t = InterpTensor::from_scalars(registry::dense(dtype), vec![rows, cols], data);
        self.tensors.insert(dst, t);
    }

    fn eval_yield_scalar(&self, rv: &RegionValue) -> ReferenceScalar {
        match rv {
            RegionValue::Scalar(expr, dtype) => eval_cast(*dtype, self.eval_pure(expr)),
            other => panic!("expected scalar RegionValue yield, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Reduction Accumulators & Certified Algebraic Laws
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum ReduceAcc {
    Scalar(ReferenceScalar),
    ArgExtreme {
        best_val: ReferenceScalar,
        best_idx: ReferenceScalar,
        has_winner: bool,
    },
    FirstMatch {
        matched_idx: ReferenceScalar,
        found: bool,
    },
    TopK {
        k: usize,
        entries: Vec<(ReferenceScalar, ReferenceScalar)>,
    },
    OnlineSoftmax {
        m: f32,
        l: f32,
        vec: Vec<f32>,
        ok: bool,
    },
    Unit,
}

fn component_min_yield_arity(law: &CertifiedLaw) -> usize {
    match law {
        CertifiedLaw::ArgMax { .. }
        | CertifiedLaw::ArgMin { .. }
        | CertifiedLaw::FirstMatch { .. }
        | CertifiedLaw::TopK { .. } => 2,
        _ => 1,
    }
}

fn component_yield_arity_exact(
    law: &CertifiedLaw,
    remaining_yields: &[RegionValue],
    min_rest: usize,
) -> usize {
    let base = component_min_yield_arity(law);
    match law {
        CertifiedLaw::ArgMax { .. } | CertifiedLaw::ArgMin { .. } | CertifiedLaw::TopK { .. } => {
            let can_take_pred = remaining_yields.len() >= 3 + min_rest
                && matches!(remaining_yields.get(2), Some(RegionValue::Scalar(_, DType::Bool)));
            if can_take_pred {
                3
            } else {
                base
            }
        }
        _ => base,
    }
}

fn fold_scalar_component(law: &CertifiedLaw, acc: &mut ReduceAcc, yields: &[ReferenceScalar]) {
    match (law, acc) {
        (CertifiedLaw::Sum { dtype }, ReduceAcc::Scalar(cur)) => {
            let v = eval_cast(*dtype, yields[0]);
            *cur = eval_binary(BinaryOp::Add, *cur, v, *dtype);
        }
        (CertifiedLaw::Prod { dtype }, ReduceAcc::Scalar(cur)) => {
            let v = eval_cast(*dtype, yields[0]);
            *cur = eval_binary(BinaryOp::Mul, *cur, v, *dtype);
        }
        (CertifiedLaw::BitAnd { dtype }, ReduceAcc::Scalar(cur)) => {
            let v = eval_cast(*dtype, yields[0]);
            *cur = if *dtype == DType::Bool {
                ReferenceScalar::Bool(cur.bits() != 0 && v.bits() != 0)
            } else {
                eval_binary(BinaryOp::BitAnd, *cur, v, *dtype)
            };
        }
        (CertifiedLaw::BitOr { dtype }, ReduceAcc::Scalar(cur)) => {
            let v = eval_cast(*dtype, yields[0]);
            *cur = if *dtype == DType::Bool {
                ReferenceScalar::Bool(cur.bits() != 0 || v.bits() != 0)
            } else {
                eval_binary(BinaryOp::BitOr, *cur, v, *dtype)
            };
        }
        (CertifiedLaw::BitXor { dtype }, ReduceAcc::Scalar(cur)) => {
            let v = eval_cast(*dtype, yields[0]);
            *cur = if *dtype == DType::Bool {
                ReferenceScalar::Bool((cur.bits() != 0) ^ (v.bits() != 0))
            } else {
                eval_binary(BinaryOp::BitXor, *cur, v, *dtype)
            };
        }
        (CertifiedLaw::Max { dtype, nan }, ReduceAcc::Scalar(cur)) => {
            let v = eval_cast(*dtype, yields[0]);
            *cur = fold_minmax(*cur, v, *dtype, *nan, true);
        }
        (CertifiedLaw::Min { dtype, nan }, ReduceAcc::Scalar(cur)) => {
            let v = eval_cast(*dtype, yields[0]);
            *cur = fold_minmax(*cur, v, *dtype, *nan, false);
        }
        (
            CertifiedLaw::ArgMax {
                val_dtype,
                idx_dtype,
                tie,
                nan,
            },
            ReduceAcc::ArgExtreme {
                best_val,
                best_idx,
                has_winner,
            },
        ) => {
            if yields.len() >= 3 && yields[2].bits() == 0 {
                return;
            }
            let val = eval_cast(*val_dtype, yields[0]);
            let idx = eval_cast(*idx_dtype, yields[1]);
            fold_arg_extreme(val, idx, *val_dtype, *tie, *nan, true, best_val, best_idx, has_winner);
        }
        (
            CertifiedLaw::ArgMin {
                val_dtype,
                idx_dtype,
                tie,
                nan,
            },
            ReduceAcc::ArgExtreme {
                best_val,
                best_idx,
                has_winner,
            },
        ) => {
            if yields.len() >= 3 && yields[2].bits() == 0 {
                return;
            }
            let val = eval_cast(*val_dtype, yields[0]);
            let idx = eval_cast(*idx_dtype, yields[1]);
            fold_arg_extreme(val, idx, *val_dtype, *tie, *nan, false, best_val, best_idx, has_winner);
        }
        (
            CertifiedLaw::FirstMatch { idx_dtype },
            ReduceAcc::FirstMatch { matched_idx, found },
        ) => {
            let matched = yields[0].bits() != 0;
            let idx = eval_cast(*idx_dtype, yields[1]);
            if matched && !*found {
                *matched_idx = idx;
                *found = true;
            }
        }
        (
            CertifiedLaw::TopK {
                val_dtype,
                idx_dtype,
                tie,
                nan,
                ..
            },
            ReduceAcc::TopK { k, entries },
        ) => {
            if yields.len() >= 3 && yields[2].bits() == 0 {
                return;
            }
            let raw_val = eval_cast(*val_dtype, yields[0]);
            let idx = eval_cast(*idx_dtype, yields[1]);
            // Canonicalize -0.0 -> +0.0!
            let val = canonicalize_neg_zero(raw_val);
            if is_scalar_nan(val) && *nan == NanPolicy::Ignore {
                return;
            }
            entries.push((val, idx));
            entries.sort_by(|a, b| cmp_topk_entry(a, b, *tie, *nan));
            if entries.len() > *k {
                entries.truncate(*k);
            }
        }
        (law, acc) => panic!("unsupported scalar fold for law {law:?} / acc {acc:?}"),
    }
}

fn fold_minmax(
    a: ReferenceScalar,
    b: ReferenceScalar,
    dtype: DType,
    nan: NanPolicy,
    is_max: bool,
) -> ReferenceScalar {
    if dtype.is_float() {
        let fa = scalar_to_f32(a);
        let fb = scalar_to_f32(b);
        match (fa.is_nan(), fb.is_nan()) {
            (true, true) => return a,
            (true, false) => {
                return match nan {
                    NanPolicy::Propagate => a,
                    NanPolicy::Ignore => b,
                };
            }
            (false, true) => {
                return match nan {
                    NanPolicy::Propagate => b,
                    NanPolicy::Ignore => a,
                };
            }
            (false, false) => {
                let take_b = if is_max { fb > fa } else { fb < fa };
                return if take_b { b } else { a };
            }
        }
    }
    let op = if is_max {
        PureMathOp::Max
    } else {
        PureMathOp::Min
    };
    eval_math(op, &[a, b], dtype)
}

#[allow(clippy::too_many_arguments)]
fn fold_arg_extreme(
    val: ReferenceScalar,
    idx: ReferenceScalar,
    val_dtype: DType,
    tie: TieBreakLaw,
    nan: NanPolicy,
    is_max: bool,
    best_val: &mut ReferenceScalar,
    best_idx: &mut ReferenceScalar,
    has_winner: &mut bool,
) {
    if val_dtype.is_float() {
        let fv = scalar_to_f32(val);
        if fv.is_nan() {
            match nan {
                NanPolicy::Ignore => return,
                NanPolicy::Propagate => {
                    if !*has_winner || !scalar_to_f32(*best_val).is_nan() {
                        *best_val = val;
                        *best_idx = idx;
                        *has_winner = true;
                    }
                    return;
                }
            }
        }
        if !*has_winner {
            *best_val = canonicalize_neg_zero(val);
            *best_idx = idx;
            *has_winner = true;
            return;
        }
        let fb = scalar_to_f32(*best_val);
        if fb.is_nan() {
            return;
        }
        let strictly_better = if is_max { fv > fb } else { fv < fb };
        let tied = fv == fb; // -0.0 == +0.0 is a tie
        if strictly_better || (tied && idx_wins_tie(idx, *best_idx, tie)) {
            *best_val = canonicalize_neg_zero(val);
            *best_idx = idx;
        }
    } else {
        if !*has_winner {
            *best_val = val;
            *best_idx = idx;
            *has_winner = true;
            return;
        }
        let iv = scalar_to_i64(val);
        let ib = scalar_to_i64(*best_val);
        let strictly_better = if is_max { iv > ib } else { iv < ib };
        let tied = iv == ib;
        if strictly_better || (tied && idx_wins_tie(idx, *best_idx, tie)) {
            *best_val = val;
            *best_idx = idx;
        }
    }
}

fn idx_wins_tie(candidate: ReferenceScalar, incumbent: ReferenceScalar, tie: TieBreakLaw) -> bool {
    let c = scalar_to_i64(candidate);
    let i = scalar_to_i64(incumbent);
    match tie {
        TieBreakLaw::LowestIndex | TieBreakLaw::AnyTyingIndex => c < i,
        TieBreakLaw::HighestIndex => c > i,
    }
}

/// Descending sort order for TopK entries: higher value first; ties broken strictly by `tie`.
fn cmp_topk_entry(
    a: &(ReferenceScalar, ReferenceScalar),
    b: &(ReferenceScalar, ReferenceScalar),
    tie: TieBreakLaw,
    nan: NanPolicy,
) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let fa = scalar_to_f32(a.0);
    let fb = scalar_to_f32(b.0);
    let val_ord = match (fa.is_nan(), fb.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => match nan {
            NanPolicy::Propagate => Ordering::Less,
            NanPolicy::Ignore => Ordering::Greater,
        },
        (false, true) => match nan {
            NanPolicy::Propagate => Ordering::Greater,
            NanPolicy::Ignore => Ordering::Less,
        },
        (false, false) => {
            if fa > fb {
                Ordering::Less
            } else if fa < fb {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    };
    if val_ord != Ordering::Equal {
        return val_ord;
    }
    let ia = scalar_to_i64(a.1);
    let ib = scalar_to_i64(b.1);
    match tie {
        TieBreakLaw::LowestIndex | TieBreakLaw::AnyTyingIndex => ia.cmp(&ib),
        TieBreakLaw::HighestIndex => ib.cmp(&ia),
    }
}

fn canonicalize_neg_zero(s: ReferenceScalar) -> ReferenceScalar {
    match s {
        ReferenceScalar::F32(bits) if bits == (-0.0f32).to_bits() => {
            ReferenceScalar::F32(0.0f32.to_bits())
        }
        ReferenceScalar::F16(bits) if bits == 0x8000 => ReferenceScalar::F16(0x0000),
        ReferenceScalar::BF16(bits) if bits == 0x8000 => ReferenceScalar::BF16(0x0000),
        other => other,
    }
}

fn is_scalar_nan(s: ReferenceScalar) -> bool {
    if s.dtype().is_float() {
        scalar_to_f32(s).is_nan()
    } else {
        false
    }
}

fn neg_inf_or_min(dtype: DType) -> ReferenceScalar {
    match dtype {
        DType::F32 => ReferenceScalar::F32(f32::NEG_INFINITY.to_bits()),
        DType::F16 | DType::BF16 => {
            eval_cast(dtype, ReferenceScalar::F32(f32::NEG_INFINITY.to_bits()))
        }
        DType::I32 => ReferenceScalar::I32(i32::MIN),
        DType::U32 => ReferenceScalar::U32(0),
        DType::U64 => ReferenceScalar::U64(0),
        DType::Bool => ReferenceScalar::Bool(false),
    }
}

fn pos_inf_or_max(dtype: DType) -> ReferenceScalar {
    match dtype {
        DType::F32 => ReferenceScalar::F32(f32::INFINITY.to_bits()),
        DType::F16 | DType::BF16 => eval_cast(dtype, ReferenceScalar::F32(f32::INFINITY.to_bits())),
        DType::I32 => ReferenceScalar::I32(i32::MAX),
        DType::U32 => ReferenceScalar::U32(u32::MAX),
        DType::U64 => ReferenceScalar::U64(u64::MAX),
        DType::Bool => ReferenceScalar::Bool(true),
    }
}

fn absent_index_sentinel(dtype: DType) -> ReferenceScalar {
    match dtype {
        DType::I32 => ReferenceScalar::I32(-1),
        DType::U32 => ReferenceScalar::U32(u32::MAX),
        DType::U64 => ReferenceScalar::U64(u64::MAX),
        other => reference_math::integer_literal(other, 0),
    }
}

fn apply_homomorphism(h: SoftmaxHomomorphism, x: f32) -> f32 {
    let s = ReferenceScalar::F32(x.to_bits());
    let op = match h {
        SoftmaxHomomorphism::Exp => PureMathOp::Exp,
        SoftmaxHomomorphism::Exp2 => PureMathOp::Exp2,
    };
    scalar_to_f32(eval_math(op, &[s], DType::F32))
}

fn apply_scatter_op(
    op: ScatterMonoidOp,
    cur: ReferenceScalar,
    contrib: ReferenceScalar,
    dtype: DType,
) -> ReferenceScalar {
    match op {
        ScatterMonoidOp::Add => eval_binary(BinaryOp::Add, cur, contrib, dtype),
        ScatterMonoidOp::Max => eval_math(PureMathOp::Max, &[cur, contrib], dtype),
        ScatterMonoidOp::Min => eval_math(PureMathOp::Min, &[cur, contrib], dtype),
        ScatterMonoidOp::BitOr => eval_binary(BinaryOp::BitOr, cur, contrib, dtype),
        ScatterMonoidOp::BitAnd => eval_binary(BinaryOp::BitAnd, cur, contrib, dtype),
        ScatterMonoidOp::BitXor => eval_binary(BinaryOp::BitXor, cur, contrib, dtype),
    }
}

// ---------------------------------------------------------------------------
// Scalar Reference Math Helpers (routed through `seismic_lang::reference_math`)
// ---------------------------------------------------------------------------

fn restore_axis(axes: &mut HashMap<AxisId, i64>, axis: AxisId, prev: Option<i64>) {
    if let Some(v) = prev {
        axes.insert(axis, v);
    } else {
        axes.remove(&axis);
    }
}

fn restore_val(vals: &mut HashMap<ValId, ReferenceScalar>, val: ValId, prev: Option<ReferenceScalar>) {
    if let Some(v) = prev {
        vals.insert(val, v);
    } else {
        vals.remove(&val);
    }
}

fn scalar_to_i64(s: ReferenceScalar) -> i64 {
    match s {
        ReferenceScalar::I32(v) => v as i64,
        ReferenceScalar::U32(v) => v as i64,
        ReferenceScalar::U64(v) => v as i64,
        ReferenceScalar::Bool(b) => i64::from(b),
        other => panic!("expected integer scalar for index/sym, got {other:?}"),
    }
}

fn scalar_to_f32(s: ReferenceScalar) -> f32 {
    let f = eval_cast(DType::F32, s);
    match f {
        ReferenceScalar::F32(bits) => f32::from_bits(bits),
        other => panic!("expected F32 after cast, got {other:?}"),
    }
}

fn eval_cast(to: DType, val: ReferenceScalar) -> ReferenceScalar {
    if val.dtype() == to {
        return val;
    }
    let recipe = reference_math::scalar_recipe(ScalarOp::Cast(to), &[val.dtype()]);
    reference_math::evaluate(&recipe, &[val]).expect("cast failed")
}

fn eval_unary(op: UnaryOp, val: ReferenceScalar) -> ReferenceScalar {
    let recipe = reference_math::scalar_recipe(ScalarOp::Unary(op), &[val.dtype()]);
    reference_math::evaluate(&recipe, &[val]).expect("unary op failed")
}

fn eval_binary(
    op: BinaryOp,
    a: ReferenceScalar,
    b: ReferenceScalar,
    _hint: DType,
) -> ReferenceScalar {
    let (a, b) = if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
        (a, b)
    } else {
        let dtype = DType::promote(a.dtype(), b.dtype()).unwrap_or_else(|| {
            panic!(
                "impossible DType::promote mismatch in binary op {op:?}: {:?} vs {:?}",
                a.dtype(),
                b.dtype()
            )
        });
        (eval_cast(dtype, a), eval_cast(dtype, b))
    };
    let recipe = reference_math::scalar_recipe(ScalarOp::Binary(op), &[a.dtype(), b.dtype()]);
    reference_math::evaluate(&recipe, &[a, b])
        .unwrap_or_else(|e| panic!("binary op {op:?} failed: {e:?}"))
}

fn eval_pure_binary(
    op: PureBinaryOp,
    a: ReferenceScalar,
    b: ReferenceScalar,
    dtype: DType,
) -> ReferenceScalar {
    match op {
        PureBinaryOp::Min => eval_math(PureMathOp::Min, &[a, b], dtype),
        PureBinaryOp::Max => eval_math(PureMathOp::Max, &[a, b], dtype),
        _ => {
            let lang_op = match op {
                PureBinaryOp::Add => BinaryOp::Add,
                PureBinaryOp::Sub => BinaryOp::Sub,
                PureBinaryOp::Mul => BinaryOp::Mul,
                PureBinaryOp::BitAnd => BinaryOp::BitAnd,
                PureBinaryOp::BitOr => BinaryOp::BitOr,
                PureBinaryOp::BitXor => BinaryOp::BitXor,
                PureBinaryOp::Shl => BinaryOp::Shl,
                PureBinaryOp::Shr => BinaryOp::Shr,
                PureBinaryOp::Eq => BinaryOp::Eq,
                PureBinaryOp::Ne => BinaryOp::Ne,
                PureBinaryOp::Lt => BinaryOp::Lt,
                PureBinaryOp::Le => BinaryOp::Le,
                PureBinaryOp::Gt => BinaryOp::Gt,
                PureBinaryOp::Ge => BinaryOp::Ge,
                PureBinaryOp::LogicalAnd => BinaryOp::And,
                PureBinaryOp::LogicalOr => BinaryOp::Or,
                PureBinaryOp::Min | PureBinaryOp::Max => unreachable!(),
            };
            eval_binary(lang_op, a, b, dtype)
        }
    }
}

fn eval_math(op: PureMathOp, args: &[ReferenceScalar], dtype: DType) -> ReferenceScalar {
    if op == PureMathOp::Tanh {
        let x = eval_cast(DType::F32, args[0]);
        let sign_bit = (x.bits() as u32) & 0x8000_0000;
        let abs_x = eval_math(PureMathOp::Abs, &[x], DType::F32);
        let neg2 = ReferenceScalar::F32((-2.0f32).to_bits());
        let neg2_abs = eval_binary(BinaryOp::Mul, abs_x, neg2, DType::F32);
        let e = eval_math(PureMathOp::Exp, &[neg2_abs], DType::F32);
        let one = ReferenceScalar::F32(1.0f32.to_bits());
        let num = eval_binary(BinaryOp::Sub, one, e, DType::F32);
        let den = eval_binary(BinaryOp::Add, one, e, DType::F32);
        let mag = eval_binary(BinaryOp::Div, num, den, DType::F32);
        let res = if ((mag.bits() as u32) & 0x7FFF_FFFF) > 0x7F80_0000 {
            mag
        } else {
            ReferenceScalar::F32((mag.bits() as u32) | sign_bit)
        };
        return eval_cast(dtype, res);
    }
    let lang_op = match op {
        PureMathOp::Abs => MathOp::Abs,
        PureMathOp::Min => MathOp::Min,
        PureMathOp::Max => MathOp::Max,
        PureMathOp::Sqrt => MathOp::Sqrt,
        PureMathOp::Rsqrt => MathOp::Rsqrt,
        PureMathOp::Exp => MathOp::Exp,
        PureMathOp::Exp2 => MathOp::Exp2,
        PureMathOp::Log => MathOp::Log,
        PureMathOp::Sin => MathOp::Sin,
        PureMathOp::Cos => MathOp::Cos,
        PureMathOp::Rint => MathOp::Rint,
        PureMathOp::Tanh => unreachable!(),
    };
    let promoted = args
        .iter()
        .skip(1)
        .fold(args[0].dtype(), |acc, a| {
            DType::promote(acc, a.dtype()).unwrap_or_else(|| {
                panic!(
                    "impossible DType::promote mismatch in math op {op:?}: {acc:?} vs {:?}",
                    a.dtype()
                )
            })
        });
    let cast_args: Vec<ReferenceScalar> = args.iter().map(|&a| eval_cast(promoted, a)).collect();
    let types: Vec<DType> = cast_args.iter().map(|a| a.dtype()).collect();
    let recipe = reference_math::scalar_recipe(ScalarOp::Math(lang_op), &types);
    reference_math::evaluate(&recipe, &cast_args)
        .unwrap_or_else(|e| panic!("math op {op:?} failed: {e:?}"))
}
