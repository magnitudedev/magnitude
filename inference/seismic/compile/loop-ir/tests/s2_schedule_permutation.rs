//! S2 Schedule-Permutation & Failure/Conflict Oracle + S1 Loop-IR Parity.
//!
//! Compares concrete effect traces (written bytes + read/write/write-write
//! granule conflicts + first failing `(coord, site, reason)` + early-exit
//! lane cancellation) across parallel schedule permutations for:
//! - overlapping views,
//! - strided views (power-of-two AND non-power-of-two residues),
//! - packed-scale views (`AffineK8` / `Q4_0` / multi-element packets),
//! - aliased and disjoint views (including `DivModHalf` / `Scaled` audits),
//! - tied `Stmt::Check` sites where `StmtId` diverges from source order.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, CheckError, ConstValue, StagedBindings,
};
use seismic_lang::reference_math::{self, ReferenceScalar, ScalarOp};
use seismic_lang::registry::{self, RepresentationKind};
use seismic_lang::syntax::ast::BinaryOp;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::interp::eval_computation;
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{
    check_failure_message, check_failure_site, eval_program, AxisId, Block,
    CheckLayout, CheckReason, ControlScopeId, InterpArg, InterpTensor, LoopProgram, PhysicalView,
    PureBinaryOp, PureExpr, RegionParam, RegionValue, Stmt, StmtId, StorageAccess, StorageId,
    SymExpr, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId,
};

/// Generates all `n!` permutations of `0..n` in exact lexicographic order.
fn all_permutations(n: usize) -> Vec<Vec<usize>> {
    let mut cur: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    loop {
        out.push(cur.clone());
        let Some(i) = (0..cur.len().saturating_sub(1)).rfind(|&i| cur[i] < cur[i + 1]) else {
            break;
        };
        let j = (i + 1..cur.len()).rfind(|&j| cur[j] > cur[i]).unwrap();
        cur.swap(i, j);
        cur[i + 1..].reverse();
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Schedule {
    Forward,
    Reverse,
    /// Exact per-parallel-loop iteration permutations (indexed by parallel loop encounter order).
    Explicit(Vec<Vec<usize>>),
}

impl Schedule {
    fn permute(&self, par_loop_idx: usize, len: usize) -> Vec<usize> {
        if len == 0 {
            return Vec::new();
        }
        match self {
            Self::Forward => (0..len).collect(),
            Self::Reverse => (0..len).rev().collect(),
            Self::Explicit(perms) => {
                let perm = &perms[par_loop_idx];
                assert_eq!(
                    perm.len(),
                    len,
                    "explicit permutation length {} does not match parallel loop {par_loop_idx} length {len}",
                    perm.len()
                );
                perm.clone()
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Conflict {
    storage: StorageId,
    granule: usize,
    kind: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FailureRecord {
    coord: Vec<u32>,
    code: u32,
    site: StmtId,
    reason: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TraceOutcome {
    /// Concrete written bytes per backing `StorageId` (keyed by `StorageId.0`).
    storage_bytes: BTreeMap<u32, Vec<u8>>,
    /// Any cross-iteration read-write or write-write granule conflicts observed.
    conflicts: Vec<Conflict>,
    /// All retired-lane check failures in arrival order.
    failures: Vec<FailureRecord>,
    /// Reduced first failure via `CheckLayout::from_program` (compact & wide must agree).
    first_failure: Option<FailureRecord>,
}

/// Backing storage buffer for the schedule-permutation oracle.
#[derive(Clone)]
struct BackingBuf {
    bytes: Vec<u8>,
    elem_bytes: usize,
    /// Granule size in elements along the innermost axis (e.g. `1` for dense,
    /// `packet.group` for packed representations).
    granule_elems: usize,
}

struct OracleState<'a> {
    program: &'a LoopProgram,
    storages: BTreeMap<u32, BackingBuf>,
    tensor_shapes: HashMap<TensorId, Vec<usize>>,
    tensor_storage: HashMap<TensorId, StorageId>,
    tensor_dtype: HashMap<TensorId, DType>,
    vals: HashMap<ValId, ReferenceScalar>,
    axes: HashMap<AxisId, i64>,
    par_coord: Vec<u32>,
    par_loop_counter: usize,
    schedule: Schedule,
    conflicts: Vec<Conflict>,
    failures: Vec<FailureRecord>,
    /// Per-parallel-loop-body tracking of `(storage_id, granule)` reads & writes by iteration.
    par_reads: Vec<BTreeMap<(u32, usize), BTreeSet<Vec<u32>>>>,
    par_writes: Vec<BTreeMap<(u32, usize), BTreeSet<Vec<u32>>>>,
}

fn scalar_to_le_bytes(v: ReferenceScalar) -> Vec<u8> {
    match v {
        ReferenceScalar::Bool(b) => vec![u8::from(b)],
        ReferenceScalar::F16(bits) | ReferenceScalar::BF16(bits) => bits.to_le_bytes().to_vec(),
        ReferenceScalar::F32(bits) => bits.to_le_bytes().to_vec(),
        ReferenceScalar::I32(n) => n.to_le_bytes().to_vec(),
        ReferenceScalar::U32(n) => n.to_le_bytes().to_vec(),
        ReferenceScalar::U64(n) => n.to_le_bytes().to_vec(),
    }
}

fn scalar_from_le_bytes(dt: DType, bytes: &[u8]) -> ReferenceScalar {
    match dt {
        DType::Bool => ReferenceScalar::Bool(bytes[0] != 0),
        DType::F16 => ReferenceScalar::F16(u16::from_le_bytes(bytes.try_into().unwrap())),
        DType::BF16 => ReferenceScalar::BF16(u16::from_le_bytes(bytes.try_into().unwrap())),
        DType::F32 => ReferenceScalar::F32(u32::from_le_bytes(bytes.try_into().unwrap())),
        DType::I32 => ReferenceScalar::I32(i32::from_le_bytes(bytes.try_into().unwrap())),
        DType::U32 => ReferenceScalar::U32(u32::from_le_bytes(bytes.try_into().unwrap())),
        DType::U64 => ReferenceScalar::U64(u64::from_le_bytes(bytes.try_into().unwrap())),
    }
}

fn eval_cast_scalar(to: DType, v: ReferenceScalar) -> ReferenceScalar {
    let recipe = reference_math::scalar_recipe(ScalarOp::Cast(to), &[v.dtype()]);
    reference_math::evaluate(&recipe, &[v]).expect("cast failed")
}

fn eval_unary_scalar(op: seismic_lang::syntax::ast::UnaryOp, v: ReferenceScalar) -> ReferenceScalar {
    let recipe = reference_math::scalar_recipe(ScalarOp::Unary(op), &[v.dtype()]);
    reference_math::evaluate(&recipe, &[v]).expect("unary failed")
}

fn eval_binary_scalar(op: BinaryOp, lhs: ReferenceScalar, rhs: ReferenceScalar) -> ReferenceScalar {
    let recipe = reference_math::scalar_recipe(ScalarOp::Binary(op), &[lhs.dtype(), rhs.dtype()]);
    reference_math::evaluate(&recipe, &[lhs, rhs]).expect("binary failed")
}

fn eval_pure_binary(op: PureBinaryOp, lhs: ReferenceScalar, rhs: ReferenceScalar, _dt: DType) -> ReferenceScalar {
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
        PureBinaryOp::Min => {
            let recipe = reference_math::scalar_recipe(
                ScalarOp::Math(seismic_lang::intrinsics::MathOp::Min),
                &[lhs.dtype(), rhs.dtype()],
            );
            return reference_math::evaluate(&recipe, &[lhs, rhs]).unwrap();
        }
        PureBinaryOp::Max => {
            let recipe = reference_math::scalar_recipe(
                ScalarOp::Math(seismic_lang::intrinsics::MathOp::Max),
                &[lhs.dtype(), rhs.dtype()],
            );
            return reference_math::evaluate(&recipe, &[lhs, rhs]).unwrap();
        }
    };
    eval_binary_scalar(lang_op, lhs, rhs)
}

impl<'a> OracleState<'a> {
    fn new(
        program: &'a LoopProgram,
        args: &[InterpArg],
        schedule: Schedule,
        granule_overrides: &HashMap<StorageId, usize>,
    ) -> Self {
        let mut storages: BTreeMap<u32, BackingBuf> = BTreeMap::new();
        let mut tensor_shapes = HashMap::new();
        let mut tensor_storage = HashMap::new();
        let mut tensor_dtype = HashMap::new();
        let mut vals = HashMap::new();

        for decl in &program.tensors {
            let info = registry::representation_info(decl.view.repr);
            tensor_storage.insert(decl.id, decl.view.storage);
            tensor_dtype.insert(decl.id, info.decoded);
        }

        for (param, arg) in program.params.iter().zip(args) {
            match (param, arg) {
                (RegionParam::Scalar(vid, _), InterpArg::Scalar(s)) => {
                    vals.insert(*vid, *s);
                }
                (RegionParam::Tensor(tid), InterpArg::Tensor(t)) => {
                    tensor_shapes.insert(*tid, t.shape.clone());
                    let sid = tensor_storage[tid];
                    let elem_bytes = t.dtype.bytes() as usize;
                    let mut bytes = Vec::with_capacity(t.data.len() * elem_bytes);
                    for &s in &t.data {
                        bytes.extend_from_slice(&scalar_to_le_bytes(s));
                    }
                    let granule_elems = granule_overrides.get(&sid).copied().unwrap_or_else(|| {
                        match &registry::representation_info(t.repr).kind {
                            RepresentationKind::Dense(_) => 1,
                            RepresentationKind::Packed(p) => p.group.max(1) as usize,
                            RepresentationKind::PackedRows(r) => r.packet.group.max(1) as usize,
                            RepresentationKind::External(_) => 1,
                        }
                    });
                    storages.entry(sid.0).or_insert(BackingBuf {
                        bytes,
                        elem_bytes,
                        granule_elems,
                    });
                }
                _ => panic!("param/arg mismatch in oracle"),
            }
        }

        // Allocate any non-param tensors (e.g., scratches).
        for decl in &program.tensors {
            if !tensor_shapes.contains_key(&decl.id) {
                let shape: Vec<usize> = decl
                    .view
                    .extents
                    .iter()
                    .map(|e| Self::eval_sym_static(e, &vals, &tensor_shapes) as usize)
                    .collect();
                let count: usize = shape.iter().product();
                let dt = tensor_dtype[&decl.id];
                let elem_bytes = dt.bytes() as usize;
                let sid = decl.view.storage;
                tensor_shapes.insert(decl.id, shape);
                storages.entry(sid.0).or_insert(BackingBuf {
                    bytes: vec![0u8; count * elem_bytes],
                    elem_bytes,
                    granule_elems: granule_overrides.get(&sid).copied().unwrap_or(1),
                });
            }
        }

        Self {
            program,
            storages,
            tensor_shapes,
            tensor_storage,
            tensor_dtype,
            vals,
            axes: HashMap::new(),
            par_coord: Vec::new(),
            par_loop_counter: 0,
            schedule,
            conflicts: Vec::new(),
            failures: Vec::new(),
            par_reads: Vec::new(),
            par_writes: Vec::new(),
        }
    }

    fn eval_sym_static(
        sym: &SymExpr,
        vals: &HashMap<ValId, ReferenceScalar>,
        shapes: &HashMap<TensorId, Vec<usize>>,
    ) -> i64 {
        match sym {
            SymExpr::Const(n) => *n,
            SymExpr::Param(vid) => vals[vid].bits() as i32 as i64,
            SymExpr::Extent { tensor, axis } => shapes[tensor][*axis] as i64,
            SymExpr::Add(a, b) => {
                Self::eval_sym_static(a, vals, shapes) + Self::eval_sym_static(b, vals, shapes)
            }
            SymExpr::Sub(a, b) => {
                Self::eval_sym_static(a, vals, shapes) - Self::eval_sym_static(b, vals, shapes)
            }
            SymExpr::Mul(a, b) => {
                Self::eval_sym_static(a, vals, shapes) * Self::eval_sym_static(b, vals, shapes)
            }
            SymExpr::FloorDiv(a, b) => {
                Self::eval_sym_static(a, vals, shapes) / Self::eval_sym_static(b, vals, shapes)
            }
            SymExpr::CeilDiv(a, b) => {
                let x = Self::eval_sym_static(a, vals, shapes);
                let y = Self::eval_sym_static(b, vals, shapes);
                (x + y - 1) / y
            }
            SymExpr::Max(a, b) => Self::eval_sym_static(a, vals, shapes)
                .max(Self::eval_sym_static(b, vals, shapes)),
            SymExpr::Min(a, b) => Self::eval_sym_static(a, vals, shapes)
                .min(Self::eval_sym_static(b, vals, shapes)),
            other => panic!("unsupported SymExpr in oracle: {other:?}"),
        }
    }

    fn eval_sym(&self, sym: &SymExpr) -> i64 {
        Self::eval_sym_static(sym, &self.vals, &self.tensor_shapes)
    }

    fn eval_pure(&self, expr: &PureExpr) -> ReferenceScalar {
        match expr {
            PureExpr::Const(c) => *c,
            PureExpr::Val(vid) => self.vals[vid],
            PureExpr::Axis(aid) => ReferenceScalar::I32(self.axes[aid] as i32),
            PureExpr::Extent { tensor, axis } => {
                ReferenceScalar::I32(self.tensor_shapes[tensor][*axis] as i32)
            }
            PureExpr::Unary { op, arg, .. } => {
                let v = self.eval_pure(arg);
                eval_unary_scalar(*op, v)
            }
            PureExpr::Binary { op, lhs, rhs, dtype } => {
                let l = self.eval_pure(lhs);
                let r = self.eval_pure(rhs);
                eval_pure_binary(*op, l, r, *dtype)
            }
            PureExpr::Cast { arg, to, .. } => {
                let v = self.eval_pure(arg);
                eval_cast_scalar(*to, v)
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                if self.eval_pure(cond).bits() != 0 {
                    self.eval_pure(then_val)
                } else {
                    self.eval_pure(else_val)
                }
            }
            other => panic!("unsupported PureExpr in schedule oracle: {other:?}"),
        }
    }

    fn flat_index(&self, tid: TensorId, indices: &[PureExpr]) -> usize {
        let shape = &self.tensor_shapes[&tid];
        let mut flat = 0usize;
        for (idx_expr, &dim) in indices.iter().zip(shape) {
            let idx = self.eval_pure(idx_expr).bits() as i32 as usize;
            assert!(idx < dim, "index {idx} out of bounds for dim {dim}");
            flat = flat * dim + idx;
        }
        flat
    }

    fn record_access(&mut self, sid: StorageId, flat: usize, write: bool) {
        let granule = flat / self.storages[&sid.0].granule_elems;
        if let (Some(reads), Some(writes)) = (self.par_reads.last_mut(), self.par_writes.last_mut())
        {
            let coord = self.par_coord.clone();
            if write {
                let wset = writes.entry((sid.0, granule)).or_default();
                if wset.iter().any(|other| other != &coord) {
                    self.conflicts.push(Conflict {
                        storage: sid,
                        granule,
                        kind: "write-write",
                    });
                }
                if let Some(rset) = reads.get(&(sid.0, granule)) {
                    if rset.iter().any(|other| other != &coord) {
                        self.conflicts.push(Conflict {
                            storage: sid,
                            granule,
                            kind: "read-write",
                        });
                    }
                }
                wset.insert(coord);
            } else {
                if let Some(wset) = writes.get(&(sid.0, granule)) {
                    if wset.iter().any(|other| other != &coord) {
                        self.conflicts.push(Conflict {
                            storage: sid,
                            granule,
                            kind: "write-read",
                        });
                    }
                }
                reads.entry((sid.0, granule)).or_default().insert(coord);
            }
        }
    }

    /// Returns `true` if this lane retired early on a failed `Stmt::Check`
    /// (early-exit cancellation: no subsequent statements in this lane execute).
    fn exec_block(&mut self, block: &Block) -> bool {
        for (_, stmt) in &block.stmts {
            if self.exec_stmt(stmt) {
                return true;
            }
        }
        false
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> bool {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                let v = self.eval_pure(expr);
                self.vals.insert(*dst, v);
                false
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                ..
            } => {
                let l = self.eval_pure(lhs);
                let r = self.eval_pure(rhs);
                let op = if *is_rem {
                    BinaryOp::Rem
                } else {
                    BinaryOp::Div
                };
                let v = eval_binary_scalar(op, l, r);
                self.vals.insert(*dst, v);
                false
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                dtype,
                ..
            } => {
                let flat = self.flat_index(*tensor, indices);
                let sid = self.tensor_storage[tensor];
                self.record_access(sid, flat, false);
                let buf = &self.storages[&sid.0];
                let start = flat * buf.elem_bytes;
                let v = scalar_from_le_bytes(*dtype, &buf.bytes[start..start + buf.elem_bytes]);
                self.vals.insert(*dst, v);
                false
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                let flat = self.flat_index(*tensor, indices);
                let sid = self.tensor_storage[tensor];
                let v = self.eval_pure(value);
                let dt = self.tensor_dtype[tensor];
                let casted = eval_cast_scalar(dt, v);
                self.record_access(sid, flat, true);
                let buf = self.storages.get_mut(&sid.0).unwrap();
                let start = flat * buf.elem_bytes;
                let encoded = scalar_to_le_bytes(casted);
                buf.bytes[start..start + buf.elem_bytes].copy_from_slice(&encoded);
                false
            }
            Stmt::Check { cond, code } => {
                let ok = self.eval_pure(cond).bits() != 0;
                if !ok {
                    self.failures.push(FailureRecord {
                        coord: self.par_coord.clone(),
                        code: *code,
                        site: check_failure_site(*code),
                        reason: check_failure_message(*code),
                    });
                    // Early-exit cancellation: retire this lane immediately!
                    return true;
                }
                false
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let take_then = self.eval_pure(cond).bits() != 0;
                let retired = if take_then {
                    self.exec_block(then_block)
                } else {
                    self.exec_block(else_block)
                };
                if retired {
                    return true;
                }
                for (param, then_y, else_y) in joins {
                    let chosen = if take_then { then_y } else { else_y };
                    if let (RegionParam::Scalar(vid, dt), RegionValue::Scalar(e, _)) = (param, chosen)
                    {
                        let v = self.eval_pure(e);
                        let c = eval_cast_scalar(*dt, v);
                        self.vals.insert(*vid, c);
                    }
                }
                false
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                parallel,
                carries,
                body,
                ..
            } => {
                let lo = self.eval_sym(start);
                let hi = self.eval_sym(end);
                let st = self.eval_sym(step);
                assert!(st > 0);
                let iters: Vec<i64> = (lo..hi).step_by(st as usize).collect();

                if *parallel {
                    assert!(carries.is_empty(), "par loop cannot have carries");
                    let loop_idx = self.par_loop_counter;
                    self.par_loop_counter += 1;
                    self.par_reads.push(BTreeMap::new());
                    self.par_writes.push(BTreeMap::new());
                    let order = self.schedule.permute(loop_idx, iters.len());
                    for idx in order {
                        let iv = iters[idx];
                        self.axes.insert(*axis, iv);
                        self.par_coord.push(iv as u32);
                        // A failing lane retires ONLY itself; peer lanes still run.
                        let _lane_retired = self.exec_block(body);
                        self.par_coord.pop();
                    }
                    self.par_reads.pop();
                    self.par_writes.pop();
                    false
                } else {
                    for (cid, dt, init, _) in carries {
                        let v = self.eval_pure(init);
                        let c = eval_cast_scalar(*dt, v);
                        self.vals.insert(*cid, c);
                    }
                    for iv in iters {
                        self.axes.insert(*axis, iv);
                        if self.exec_block(body) {
                            return true;
                        }
                        let next_vals: Vec<_> = carries
                            .iter()
                            .map(|(cid, dt, _, next)| {
                                let v = self.eval_pure(next);
                                (*cid, eval_cast_scalar(*dt, v))
                            })
                            .collect();
                        for (cid, v) in next_vals {
                            self.vals.insert(cid, v);
                        }
                    }
                    false
                }
            }
            Stmt::Return { .. } => false,
            other => panic!("unsupported stmt in schedule oracle: {other:?}"),
        }
    }

    fn finish(self) -> TraceOutcome {
        let layout = CheckLayout::from_program(self.program);
        let first_failure = if self.failures.is_empty() {
            None
        } else if layout.stride() == 0 {
            let mut header = vec![0u32; layout.header_words()];
            for f in &self.failures {
                let (slot_idx, axes) = layout.site(f.code);
                let mut rank = 0u32;
                for (&c, &(_, radix)) in f.coord.iter().zip(axes) {
                    rank = rank * radix + c;
                }
                let slot = &mut header[slot_idx as usize];
                *slot = (*slot).max(!rank);
            }
            layout.first(&header, &[]).map(|(code, coord)| FailureRecord {
                coord,
                code,
                site: check_failure_site(code),
                reason: check_failure_message(code),
            })
        } else {
            let stride = layout.stride() as usize;
            let mut reports = Vec::with_capacity(self.failures.len() * stride);
            for f in &self.failures {
                reports.push(f.code);
                reports.extend_from_slice(&f.coord);
                reports.resize(reports.len() + (stride - 1 - f.coord.len()), 0);
            }
            layout
                .first(&[self.failures.len() as u32], &reports)
                .map(|(code, coord)| FailureRecord {
                    coord,
                    code,
                    site: check_failure_site(code),
                    reason: check_failure_message(code),
                })
        };

        TraceOutcome {
            storage_bytes: self
                .storages
                .into_iter()
                .map(|(sid, buf)| (sid, buf.bytes))
                .collect(),
            conflicts: self.conflicts,
            failures: self.failures,
            first_failure,
        }
    }
}

fn run_oracle(
    program: &LoopProgram,
    args: &[InterpArg],
    schedule: Schedule,
    granule_overrides: &HashMap<StorageId, usize>,
) -> TraceOutcome {
    let mut state = OracleState::new(program, args, schedule, granule_overrides);
    let _ = state.exec_block(&program.body);
    state.finish()
}

fn compile_to_loop_ir(source: &str, entry: &str, bindings: StagedBindings) -> LoopProgram {
    let ast = parse_module(source).expect("parse");
    let checked = check_module(source, &ast).expect("check");
    let mono = monomorphize_entry(&checked, entry, bindings, PrecisionContract::Exact)
        .expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify");
    lower_computation_to_loop_ir(&lifted.program).expect("lower to loop-ir")
}

/// Exhaustively verifies schedule invariance across EVERY permutation in the
/// Cartesian product of `loop_lens.iter().map(|&n| all_permutations(n))`.
fn assert_schedule_invariant_exhaustive(
    source: &str,
    entry: &str,
    bindings: StagedBindings,
    args: Vec<InterpArg>,
    loop_lens: &[usize],
) {
    let program = compile_to_loop_ir(source, entry, bindings);
    let baseline = run_oracle(&program, &args, Schedule::Forward, &HashMap::new());
    assert!(
        baseline.conflicts.is_empty(),
        "unexpected conflicts in `{entry}`: {:?}",
        baseline.conflicts
    );
    assert!(
        baseline.first_failure.is_none(),
        "unexpected failure in `{entry}`: {:?}",
        baseline.first_failure
    );

    let mut schedules: Vec<Vec<Vec<usize>>> = vec![vec![]];
    let mut expected_count = 1usize;
    for &n in loop_lens {
        let perms = all_permutations(n);
        let fact: usize = (1..=n).product();
        assert_eq!(perms.len(), fact, "exact n! permutation count");
        expected_count *= fact;
        let mut next = Vec::with_capacity(schedules.len() * perms.len());
        for prefix in &schedules {
            for p in &perms {
                let mut combined = prefix.clone();
                combined.push(p.clone());
                next.push(combined);
            }
        }
        schedules = next;
    }
    assert_eq!(schedules.len(), expected_count);

    for perms in schedules {
        let sched = Schedule::Explicit(perms);
        let trace = run_oracle(&program, &args, sched.clone(), &HashMap::new());
        assert!(
            trace.conflicts.is_empty(),
            "conflicts under {sched:?} in `{entry}`: {:?}",
            trace.conflicts
        );
        assert_eq!(
            trace.storage_bytes, baseline.storage_bytes,
            "written bytes diverged under {sched:?} in `{entry}`"
        );
    }

    // Also verify parity with `eval_program`.
    let ref_outcome = eval_program(&program, &args);
    for param in &program.params {
        if let RegionParam::Tensor(tid) = param {
            let tensor = &ref_outcome.tensors[tid.0 as usize];
            let sid = program.tensors[tid.0 as usize].view.storage;
            let mut expected = Vec::new();
            for &s in &tensor.data {
                expected.extend_from_slice(&scalar_to_le_bytes(s));
            }
            assert_eq!(baseline.storage_bytes[&sid.0], expected);
        }
    }
}

#[test]
fn s2_strided_pow2_and_non_pow2_schedule_invariance() {
    // Power-of-two stride: 2*i vs 2*i + 1 across all 4! = 24 permutations.
    let pow2_src = r#"
        fn stride2<dim N>(src: &[N] u32, out: &mut [2 * N] u32) {
            par for i in 0..N {
                out[2 * i] = src[i] + 1u32;
                out[2 * i + 1] = src[i] + 2u32;
            }
        }
    "#;
    let mut b2 = StagedBindings::default();
    b2.known_dims.insert("N".into(), 4);
    assert_schedule_invariant_exhaustive(
        pow2_src,
        "stride2",
        b2,
        vec![
            InterpArg::Scalar(ReferenceScalar::I32(4)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![4], &[10, 20, 30, 40])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![8], &[0; 8])),
        ],
        &[4],
    );

    // Non-power-of-two stride: 3*i vs 3*i + 1 vs 3*i + 2 across all 5! = 120 permutations.
    let stride3_src = r#"
        fn stride3<dim N>(src: &[N] u32, out: &mut [3 * N] u32) {
            par for i in 0..N {
                out[3 * i] = src[i];
                out[3 * i + 1] = src[i] + 100u32;
                out[3 * i + 2] = src[i] + 200u32;
            }
        }
    "#;
    let mut b3 = StagedBindings::default();
    b3.known_dims.insert("N".into(), 5);
    assert_schedule_invariant_exhaustive(
        stride3_src,
        "stride3",
        b3,
        vec![
            InterpArg::Scalar(ReferenceScalar::I32(5)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![5], &[1, 2, 3, 4, 5])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![15], &[0; 15])),
        ],
        &[5],
    );

    // Non-power-of-two mixed strides with distinct residues mod gcd(6, 3) = 3:
    // `6 * i + 1` (≡ 1 mod 3) vs `3 * i + 2` (≡ 2 mod 3) across all 4! = 24 permutations.
    let mixed_stride_src = r#"
        fn stride_mixed<dim N>(src: &[N] u32, out: &mut [6 * N] u32) {
            par for i in 0..N {
                out[6 * i + 1] = src[i] + 10u32;
                out[3 * i + 2] = src[i] + 20u32;
            }
        }
    "#;
    let mut bm = StagedBindings::default();
    bm.known_dims.insert("N".into(), 4);
    assert_schedule_invariant_exhaustive(
        mixed_stride_src,
        "stride_mixed",
        bm,
        vec![
            InterpArg::Scalar(ReferenceScalar::I32(4)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![4], &[7, 8, 9, 10])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![24], &[0; 24])),
        ],
        &[4],
    );

    // Colliding non-pow2 strides (same residue mod 3: `3 * i` vs `3 * i + 3`, and `3 * i + 1` vs `3 * i + 4`)
    // and overlapping sites (`out[i]` vs `out[i + 1]`) MUST be rejected by `check_module`.
    for bad in [
        r#"fn bad1<dim N>(out: &mut [3 * N + 3] u32) {
            par for i in 0..N { out[3 * i] = i; out[3 * i + 3] = i; }
        }"#,
        r#"fn bad2<dim N>(out: &mut [3 * N + 4] u32) {
            par for i in 0..N { out[3 * i + 1] = i; out[3 * i + 4] = i; }
        }"#,
        r#"fn bad3<dim N>(out: &mut [N + 1] u32) {
            par for i in 0..N { out[i] = i; out[i + 1] = i; }
        }"#,
    ] {
        let ast = parse_module(bad).expect("parse bad strided");
        let err = check_module(bad, &ast).expect_err("colliding writes must be rejected");
        assert!(
            matches!(err, CheckError::NonInjectiveParWrite { .. }),
            "expected NonInjectiveParWrite, got {err:?}"
        );
    }
}

fn dense_u32_view(storage: StorageId, len: i64) -> PhysicalView {
    PhysicalView {
        storage,
        repr: registry::dense(DType::U32),
        decoded_dtype: DType::U32,
        extents: vec![SymExpr::Const(len)],
        strides: vec![SymExpr::Const(1)],
        byte_offset: SymExpr::Const(0),
        generation: 0,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    }
}

#[test]
fn s2_overlapping_aliased_and_divmod_scaled_audit() {
    // Valid DivModHalf across two axes (same coordinates at both sites -> injective).
    let divmod_ok = r#"
        fn divmod_ok<dim M, dim N>(src: &[M * N] u32, out: &mut [M, N] u32) where N > 0 {
            par for p in 0..(M * N) {
                out[p / N, p % N] = src[p] + 1u32;
                out[p / N, p % N] = out[p / N, p % N] + 2u32;
            }
        }
    "#;
    let mut bd = StagedBindings::default();
    bd.known_dims.insert("M".into(), 2);
    bd.known_dims.insert("N".into(), 2);
    assert_schedule_invariant_exhaustive(
        divmod_ok,
        "divmod_ok",
        bd,
        vec![
            InterpArg::Scalar(ReferenceScalar::I32(2)),
            InterpArg::Scalar(ReferenceScalar::I32(2)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![4], &[10, 20, 30, 40])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![2, 2], &[0; 4])),
        ],
        &[4],
    );

    // Invalid mixed DivModHalf / Scaled cross-site forms MUST be rejected.
    for bad in [
        // Swapped DivModHalf axes across sites: (p/N, p%N) vs (p%N, p/N) can collide!
        r#"fn bad_swap<dim N>(out: &mut [N, N] u32) where N > 0 {
            par for p in 0..(N * N) {
                out[p / N, p % N] = p;
                out[p % N, p / N] = p;
            }
        }"#,
        // Lone DivModHalf at second site without its complementary half.
        r#"fn bad_half<dim M, dim N>(out: &mut [M, N] u32) where N > 0 {
            par for p in 0..(M * N) {
                out[p / N, p % N] = p;
                out[p / N, 0] = p;
            }
        }"#,
        // Scaled with different strides and overlapping residue 0: 2*p vs 3*p.
        r#"fn bad_scaled<dim N>(out: &mut [3 * N] u32) {
            par for p in 0..N {
                out[2 * p] = p;
                out[3 * p] = p;
            }
        }"#,
    ] {
        let ast = parse_module(bad).expect("parse bad divmod/scaled");
        let err = check_module(bad, &ast).expect_err("invalid divmod/scaled must be rejected");
        assert!(
            matches!(err, CheckError::NonInjectiveParWrite { .. }),
            "expected NonInjectiveParWrite, got {err:?}"
        );
    }

    // Synthetic aliased-storage LoopProgram: two distinct TensorIds sharing StorageId(0)
    // writing overlapping elements -> oracle MUST detect write-write conflict across schedules!
    let aliased_conflict_prog = LoopProgram {
        source_hash: 0,
        params: vec![
            RegionParam::Tensor(TensorId(0)),
            RegionParam::Tensor(TensorId(1)),
        ],
        tensors: vec![
            TensorDecl {
                id: TensorId(0),
                view: dense_u32_view(StorageId(0), 8),
                role: TensorRole::InOut,
            },
            TensorDecl {
                id: TensorId(1),
                view: dense_u32_view(StorageId(0), 8), // Aliases TensorId(0)!
                role: TensorRole::InOut,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(7),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(1),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(0),
                                    indices: vec![PureExpr::Axis(AxisId(0))],
                                    value: PureExpr::Axis(AxisId(0)),
                                },
                            ),
                            (
                                StmtId(2),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(1),
                                    indices: vec![PureExpr::Binary {
                                        op: PureBinaryOp::Add,
                                        lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                        dtype: DType::I32,
                                    }],
                                    value: PureExpr::Const(ReferenceScalar::U32(99)),
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        },
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::Exact,
        work_domains: vec![],
    };

    let args = vec![
        InterpArg::Tensor(InterpTensor::from_u32(vec![8], &[0; 8])),
        InterpArg::Tensor(InterpTensor::from_u32(vec![8], &[0; 8])),
    ];
    let fwd = run_oracle(&aliased_conflict_prog, &args, Schedule::Forward, &HashMap::new());
    let rev = run_oracle(&aliased_conflict_prog, &args, Schedule::Reverse, &HashMap::new());
    assert!(
        !fwd.conflicts.is_empty(),
        "overlapping aliased views must report write-write conflicts"
    );
    assert_ne!(
        fwd.storage_bytes, rev.storage_bytes,
        "conflicting aliased schedule permutations should diverge in concrete bytes"
    );
}

#[test]
fn s2_packed_scale_granule_conflict_and_alignment() {
    // Check packed-scale representations (`AffineK8` / `Q4_0` or any registered packed repr
    // with `scale_block_elems > 1`) in `check_module` + oracle granule conflict detection.
    let repr_candidates = ["AffineK8", "Q4_0", "Q4_K", "Q8_0"];
    let mut tested_packed = false;
    for rname in repr_candidates {
        let Some(rid) = registry::representation(rname) else {
            continue;
        };
        let info = registry::representation_info(rid);
        let RepresentationKind::Packed(ref p) = info.kind else {
            continue;
        };
        let granule = p.group.max(1);
        if granule <= 1 {
            continue;
        }
        tested_packed = true;

        // Unaligned write `out[i]` inside `par for i` MUST be rejected for packed repr.
        let unaligned_src = format!(
            r#"fn bad_packed<dim N>(out: &mut [N] {rname}) {{
                par for i in 0..N {{ out[i] = 0.0; }}
            }}"#
        );
        let ast = parse_module(&unaligned_src).expect("parse unaligned packed");
        assert!(
            check_module(&unaligned_src, &ast).is_err(),
            "unaligned parallel write to packed `{rname}` (granule={granule}) must be rejected"
        );

        // Granule-aligned multi-site write `out[p * granule + 0]` and `out[p * granule + 1]`
        // lands in the same owned packet for iteration `p` -> accepted by checker!
        let aligned_src = format!(
            r#"fn ok_packed<dim P>(out: &mut [P * {granule}] {rname}) {{
                par for p in 0..P {{
                    out[p * {granule}] = 1.0;
                    out[p * {granule} + 1] = 2.0;
                }}
            }}"#
        );
        let ast_ok = parse_module(&aligned_src).expect("parse aligned packed");
        check_module(&aligned_src, &ast_ok).unwrap_or_else(|e| {
            panic!("granule-aligned write to `{rname}` (granule={granule}) should pass: {e:?}")
        });
    }
    assert!(
        tested_packed,
        "at least one packed representation (e.g. AffineK8/Q4_0/Q8_0) must be registered"
    );

    // Oracle test at scale-block granule = 32 (AffineK8/Q4 block size):
    // 1. Aligned stride 32 (`p * 32` and `p * 32 + 1`): zero conflicts & schedule-invariant.
    // 2. Unaligned stride 8 (`p * 8`): cross-iteration scale-block conflict detected!
    let make_packed_prog = |stride: i64, iters: i64| LoopProgram {
        source_hash: 0,
        params: vec![RegionParam::Tensor(TensorId(0))],
        tensors: vec![TensorDecl {
            id: TensorId(0),
            view: dense_u32_view(StorageId(0), 128),
            role: TensorRole::InOut,
        }],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(iters),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(1),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(0),
                                    indices: vec![PureExpr::Binary {
                                        op: PureBinaryOp::Mul,
                                        lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                                            stride as i32,
                                        ))),
                                        dtype: DType::I32,
                                    }],
                                    value: PureExpr::Axis(AxisId(0)),
                                },
                            ),
                            (
                                StmtId(2),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(0),
                                    indices: vec![PureExpr::Binary {
                                        op: PureBinaryOp::Add,
                                        lhs: Box::new(PureExpr::Binary {
                                            op: PureBinaryOp::Mul,
                                            lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                                                stride as i32,
                                            ))),
                                            dtype: DType::I32,
                                        }),
                                        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                        dtype: DType::I32,
                                    }],
                                    value: PureExpr::Const(ReferenceScalar::U32(7)),
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        },
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::Exact,
        work_domains: vec![],
    };

    let granule_32 = HashMap::from([(StorageId(0), 32usize)]);
    let args = vec![InterpArg::Tensor(InterpTensor::from_u32(
        vec![128],
        &[0; 128],
    ))];

    let aligned_prog = make_packed_prog(32, 4);
    let base = run_oracle(&aligned_prog, &args, Schedule::Forward, &granule_32);
    assert!(base.conflicts.is_empty());
    let perms_4 = all_permutations(4);
    assert_eq!(perms_4.len(), 24);
    for perm in perms_4 {
        let trace = run_oracle(&aligned_prog, &args, Schedule::Explicit(vec![perm]), &granule_32);
        assert!(trace.conflicts.is_empty());
        assert_eq!(trace.storage_bytes, base.storage_bytes);
    }

    let unaligned_prog = make_packed_prog(8, 8);
    let unaligned_trace = run_oracle(&unaligned_prog, &args, Schedule::Forward, &granule_32);
    assert!(
        !unaligned_trace.conflicts.is_empty(),
        "stride-8 writes into 32-element scale block must report granule conflict"
    );
}

#[test]
fn s2_check_failure_early_exit_cancellation_and_source_order_tiebreak() {
    // Construct a parallel LoopProgram where:
    // - Lane i writes prefix `out[i] = 11` BEFORE any check.
    // - Site A (code with HIGH StmtId=20, Index) executes FIRST in source order and fails for i in {1, 3}.
    // - Site B (code with LOW StmtId=5, Range) executes SECOND in source order and fails for i in {1, 2}.
    // - Post-check store `out[i] = 99` MUST be cancelled for every failed lane (1, 2, 3),
    //   while healthy lane 0 completes and writes `out[0] = 99`.
    // Notice: at coordinate [1], Site A (StmtId=20) executes BEFORE Site B (StmtId=5),
    // so early-exit cancels Site B for lane 1 AND `CheckLayout::from_program` breaks
    // any tie at identical coordinates by source execution order, NOT StmtId order!
    let code_first_in_source = (20u32 << 8) | (CheckReason::Index as u32);
    let code_second_in_source = (5u32 << 8) | (CheckReason::Range as u32);

    let prog = LoopProgram {
        source_hash: 0,
        params: vec![RegionParam::Tensor(TensorId(0))],
        tensors: vec![TensorDecl {
            id: TensorId(0),
            view: dense_u32_view(StorageId(0), 4),
            role: TensorRole::InOut,
        }],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(4),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![
                            // Prefix store (executes for all lanes).
                            (
                                StmtId(1),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(0),
                                    indices: vec![PureExpr::Axis(AxisId(0))],
                                    value: PureExpr::Const(ReferenceScalar::U32(11)),
                                },
                            ),
                            // First check in source order (StmtId=20 > StmtId=5): fails on i == 1 || i == 3.
                            (
                                StmtId(20),
                                Stmt::Check {
                                    cond: PureExpr::Binary {
                                        op: PureBinaryOp::LogicalAnd,
                                        lhs: Box::new(PureExpr::Binary {
                                            op: PureBinaryOp::Ne,
                                            lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                            dtype: DType::Bool,
                                        }),
                                        rhs: Box::new(PureExpr::Binary {
                                            op: PureBinaryOp::Ne,
                                            lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(3))),
                                            dtype: DType::Bool,
                                        }),
                                        dtype: DType::Bool,
                                    },
                                    code: code_first_in_source,
                                },
                            ),
                            // Second check in source order (StmtId=5): fails on i == 1 || i == 2.
                            (
                                StmtId(5),
                                Stmt::Check {
                                    cond: PureExpr::Binary {
                                        op: PureBinaryOp::LogicalAnd,
                                        lhs: Box::new(PureExpr::Binary {
                                            op: PureBinaryOp::Ne,
                                            lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                            dtype: DType::Bool,
                                        }),
                                        rhs: Box::new(PureExpr::Binary {
                                            op: PureBinaryOp::Ne,
                                            lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(2))),
                                            dtype: DType::Bool,
                                        }),
                                        dtype: DType::Bool,
                                    },
                                    code: code_second_in_source,
                                },
                            ),
                            // Post-check store (MUST be cancelled on lanes 1, 2, 3!).
                            (
                                StmtId(30),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(0),
                                    indices: vec![PureExpr::Axis(AxisId(0))],
                                    value: PureExpr::Const(ReferenceScalar::U32(99)),
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        },
        result: RegionValue::Tuple(vec![]),
        use_edges: vec![],
        precision: PrecisionContract::Exact,
        work_domains: vec![],
    };

    let args = vec![InterpArg::Tensor(InterpTensor::from_u32(
        vec![4],
        &[0; 4],
    ))];
    let expected_first = Some(FailureRecord {
        coord: vec![1],
        code: code_first_in_source,
        site: StmtId(20),
        reason: "index out of bounds",
    });
    let expected_bytes: Vec<u8> = [99u32, 11, 11, 11]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    // Exhaustively enumerate ALL 4! = 24 execution orders of the 4 parallel lanes.
    let all_24 = all_permutations(4);
    assert_eq!(all_24.len(), 24);
    let unique_24: BTreeSet<_> = all_24.iter().cloned().collect();
    assert_eq!(unique_24.len(), 24);
    for perm in all_24 {
        let sched = Schedule::Explicit(vec![perm.clone()]);
        let trace = run_oracle(&prog, &args, sched, &HashMap::new());
        assert!(trace.conflicts.is_empty(), "no conflicts under {perm:?}");
        assert_eq!(
            trace.first_failure, expected_first,
            "first failure diverged under {perm:?}"
        );
        assert_eq!(
            trace.storage_bytes[&0], expected_bytes,
            "early-exit cancellation bytes diverged under {perm:?}"
        );
    }

    // Directly test `CheckLayout::from_program` tie-breaking when BOTH sites report
    // the exact same coordinate `[1]` in both arrival orders (compact AND wide modes).
    let layout = CheckLayout::from_program(&prog);
    let mut header = vec![0u32; layout.header_words()];
    let (s_first, _) = layout.site(code_first_in_source);
    let (s_second, _) = layout.site(code_second_in_source);
    header[s_first as usize] = !1u32;
    header[s_second as usize] = !1u32;
    assert_eq!(
        layout.first(&header, &[]),
        Some((code_first_in_source, vec![1])),
        "compact CheckLayout::from_program must break ties by source order, not StmtId"
    );

    // Wide mode requires product of axis radices to exceed u32::MAX (e.g., two unbounded axes).
    let wide = CheckLayout::from_source_order(
        [code_first_in_source, code_second_in_source]
            .into_iter()
            .map(|c| (c, vec![(0, None), (1, None)])),
    );
    assert_eq!(wide.stride(), 3);
    for reports in [
        [code_second_in_source, 1, 2, code_first_in_source, 1, 2],
        [code_first_in_source, 1, 2, code_second_in_source, 1, 2],
    ] {
        assert_eq!(
            wide.first(&[2], &reports),
            Some((code_first_in_source, vec![1, 2])),
            "wide CheckLayout::from_source_order must break ties by source order in every arrival order"
        );
    }
}

#[test]
fn s1_end_to_end_loop_ir_interpreter_parity() {
    // Runs key S1 scenarios (3-level nested helpers, shadowed dim names,
    // zero-length views, inactive optional view with K=33, refined Index/Range returns)
    // all the way through Computation IR AND Loop-IR interpreters.
    let source = r#"
        fn leaf<dim K>(x: &[K] u32, p: Option<&[K] u32>, out: &mut [K] u32)
            where p.is_none() || K % 32 == 0
        {
            par for i in 0..K {
                let extra = if let Some(pv) = p { pv[i] } else { 1u32 };
                out[i] = x[i] + extra;
            }
        }
        fn mid<dim K>(x: &[K] u32, p: Option<&[K] u32>, out: &mut [K] u32) {
            leaf(x, p, out);
        }
        fn outer<dim A, dim P>(x: &[A] u32, p: Option<&[P] u32>, out: &mut [A] u32) {
            mid(x, p, out);
        }
    "#;

    let ast = parse_module(source).expect("parse");
    let checked = check_module(source, &ast).expect("check");

    // Case 1: absent(p) with K = 33 -> must succeed and execute identically in Compute & Loop IR.
    // Case 2: zero-length view K = 0 with absent(p) -> must succeed.
    for k in [0usize, 33] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("A".into(), k as u32);
        bindings.optional_ports.insert("p".into(), false);
        let mono =
            monomorphize_entry(&checked, "outer", bindings, PrecisionContract::Exact).unwrap();
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        verify_computation(&lifted.program).expect("verify");
        let lowered = lower_computation_to_loop_ir(&lifted.program).expect("lower");

        let x_vals: Vec<u32> = (0..k as u32).map(|i| i * 3 + 2).collect();
        let expected: Vec<u32> = x_vals.iter().map(|&v| v + 1).collect();
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::I32(k as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(0)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![k], &x_vals)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![k], &vec![0; k])),
        ];
        let comp_out = eval_computation(&lifted.program, &args);
        let loop_out = eval_program(&lowered, &args);
        let out_tid = match lowered.params.last().unwrap() {
            RegionParam::Tensor(tid) => *tid,
            _ => panic!("expected output tensor param"),
        };
        assert_eq!(
            comp_out.tensors[&out_tid],
            InterpTensor::from_u32(vec![k], &expected)
        );
        assert_eq!(
            loop_out.tensors[out_tid.0 as usize],
            InterpTensor::from_u32(vec![k], &expected)
        );
    }

    // Shadowed caller/callee dim names + refined Range return through Loop-IR.
    let shadowed_src = r#"
        fn swap_leaf<dim N, dim M>(a: &[N] u32, b: &[M] u32, out_a: &mut [N] u32, out_b: &mut [M] u32) {
            par for i in 0..N { out_a[i] = a[i] + M; }
            par for j in 0..M { out_b[j] = b[j] + N; }
        }
        fn swap_mid<dim N, dim M>(x: &[N] u32, y: &[M] u32, ox: &mut [N] u32, oy: &mut [M] u32) {
            swap_leaf(y, x, oy, ox);
        }
        fn swap_outer<dim N, dim M>(p: &[N] u32, q: &[M] u32, op: &mut [N] u32, oq: &mut [M] u32) {
            swap_mid(q, p, oq, op);
        }
    "#;
    let mut sb = StagedBindings::default();
    sb.known_dims.insert("N".into(), 2);
    sb.known_dims.insert("M".into(), 4);
    assert_schedule_invariant_exhaustive(
        shadowed_src,
        "swap_outer",
        sb,
        vec![
            InterpArg::Scalar(ReferenceScalar::I32(2)),
            InterpArg::Scalar(ReferenceScalar::I32(4)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![2], &[10, 11])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![4], &[100, 101, 102, 103])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![2], &[0, 0])),
            InterpArg::Tensor(InterpTensor::from_u32(vec![4], &[0, 0, 0, 0])),
        ],
        &[2, 4],
    );

    // Silence unused import warning if ConstValue isn't needed elsewhere.
    let _ = ConstValue::Bool(true);
}
