//! Single-owner immutable `LoopIR` analysis: aliasing, effects, memory accesses,
//! lexical scratch lifetimes, and shared IR traversal.
//!
//! [`ProgramAnalysis`] borrows `&LoopProgram` immutably so Rust's borrow checker
//! forbids holding a stale analysis across any IR mutation by construction.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::QuantizedComponent;
use seismic_lang::types::DType;

use crate::{
    AxisId, Block, ControlScopeId, LoopProgram, MemoryOrdering, PureBinaryOp, PureExpr,
    RegionParam, RegionValue, ScopeTree, Stmt, StmtId, StorageAccess, StorageId, SymExpr,
    SyncScope, TensorDecl, TensorId, ValId,
};

// ============================================================================
// EffectMask
// ============================================================================

/// Bitmask of observable effects that a [`Stmt`] or [`Block`] may perform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EffectMask(u32);

impl EffectMask {
    pub const NONE: Self = Self(0);
    /// Reads tensor storage (`Load`, `Repack` source, or atomic read/RMW).
    pub const READ: Self = Self(1 << 0);
    /// Writes tensor storage (`Store`, `Repack` destination, or atomic write/RMW).
    pub const WRITE: Self = Self(1 << 1);
    /// Atomic acquire synchronization (`Acquire` / `AcqRel` / `LoadAcquireU64`).
    pub const ATOMIC_ACQ: Self = Self(1 << 2);
    /// Atomic release synchronization (`Release` / `AcqRel` / `StoreReleaseU64`).
    pub const ATOMIC_REL: Self = Self(1 << 3);
    /// Any atomic memory operation (including `Relaxed` atomics).
    pub const ATOMIC: Self = Self(1 << 4);
    /// Operation that may trap or fail at runtime (`Stmt::Check`, potentially
    /// trapping integer `Stmt::DivRem`).
    pub const MAY_FAIL: Self = Self(1 << 5);
    /// Early or terminal function return (`Stmt::Return`).
    pub const CONTROL_RETURN: Self = Self(1 << 6);
    /// Byte-level representation transfer (`Stmt::Repack`).
    pub const REPACK: Self = Self(1 << 7);
    /// Condition-checked loop (`Stmt::While`, potentially unbounded).
    pub const WHILE_LOOP: Self = Self(1 << 8);

    pub const fn empty() -> Self {
        Self::NONE
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub const fn bits(self) -> u32 {
        self.0
    }
}

impl BitOr for EffectMask {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for EffectMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for EffectMask {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for EffectMask {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Returns `true` iff `Stmt::DivRem` with divisor `rhs` and type `dtype` may
/// trap at runtime (division/remainder by zero, or signed `MIN / -1`).
///
/// IEEE-754 floating-point division never traps; integer division with a
/// statically proven non-zero (and for signed types, non-`-1`) constant divisor
/// never traps.
pub fn divrem_may_fail(rhs: &PureExpr, dtype: DType) -> bool {
    if matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
        return false;
    }
    let PureExpr::Const(scalar) = rhs else {
        return true;
    };
    let is_unsigned = matches!(dtype, DType::U32 | DType::U64);
    match scalar {
        ReferenceScalar::U32(c) => *c == 0,
        ReferenceScalar::U64(c) => *c == 0,
        ReferenceScalar::I32(c) => {
            *c == 0 || (!is_unsigned && *c == -1) || (is_unsigned && *c < 0)
        }
        _ => true,
    }
}

/// Returns `true` iff a checked integer shift (`Shl`/`Shr`) by `rhs` on `dtype`
/// may trap at runtime (shift count not statically proven in `0..bit_width`).
pub fn shift_may_fail(rhs: &PureExpr, dtype: DType) -> bool {
    let bit_width: u64 = match dtype {
        DType::I32 | DType::U32 => 32,
        DType::U64 => 64,
        _ => return true,
    };
    let PureExpr::Const(scalar) = rhs else {
        return true;
    };
    match scalar {
        ReferenceScalar::I32(c) => *c < 0 || (*c as u64) >= bit_width,
        ReferenceScalar::U32(c) => u64::from(*c) >= bit_width,
        ReferenceScalar::U64(c) => *c >= bit_width,
        _ => true,
    }
}

/// Returns `true` iff a symbolic integer division (`FloorDiv`/`CeilDiv`) by
/// `denom` may trap at runtime (divisor not statically proven non-zero and
/// non-`-1`).
pub fn sym_divisor_may_fail(denom: &SymExpr) -> bool {
    !matches!(denom.simplify(), SymExpr::Const(c) if c != 0 && c != -1)
}

/// Compute the [`EffectMask`] of an atomic operation from both its `op` and
/// `ordering`.
pub fn atomic_effect_mask(op: AtomicOp, ordering: MemoryOrdering) -> EffectMask {
    let mut mask = EffectMask::ATOMIC;
    match op {
        AtomicOp::LoadAcquireU64 => {
            mask |= EffectMask::READ | EffectMask::ATOMIC_ACQ;
        }
        AtomicOp::StoreReleaseU64 => {
            mask |= EffectMask::WRITE | EffectMask::ATOMIC_REL;
        }
        AtomicOp::AwaitSlot => {
            mask |= EffectMask::READ | EffectMask::WRITE | EffectMask::ATOMIC_ACQ | EffectMask::ATOMIC_REL;
        }
        AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
            mask |= EffectMask::READ | EffectMask::WRITE;
        }
    }
    match ordering {
        MemoryOrdering::Relaxed => {}
        MemoryOrdering::Acquire => mask |= EffectMask::ATOMIC_ACQ,
        MemoryOrdering::Release => mask |= EffectMask::ATOMIC_REL,
        MemoryOrdering::AcqRel => mask |= EffectMask::ATOMIC_ACQ | EffectMask::ATOMIC_REL,
    }
    mask
}

// ============================================================================
// AliasTable
// ============================================================================

/// Physical storage alias table mapping [`TensorId`] <-> [`StorageId`].
///
/// Queries are conservative in two cases:
/// - **Unknown tensors**: [`AliasTable::may_alias`] returns `true` if either
///   tensor's storage is unknown.
/// - **Slab-indexed tensors**: a tensor backed by a slab page table
///   (`view.slab.is_some()` or `StorageAccess::Slab { .. }`) resolves elements
///   through an indirect page table into a shared slab pool, so distinct
///   `view.storage` / `table_storage` handles do NOT prove payload disjointness.
///   Two slab-indexed tensors therefore conservatively `may_alias`, and a
///   slab-indexed tensor also aliases any tensor whose `view.storage` matches
///   its `table_storage`. Compiler-owned `TensorRole::Scratch` tensors with
///   distinct storage never alias slab-indexed tensors.
#[derive(Clone, Debug, Default)]
pub struct AliasTable {
    tensor_to_storage: HashMap<TensorId, StorageId>,
    storage_to_tensors: HashMap<StorageId, Vec<TensorId>>,
    slab_tensors: HashSet<TensorId>,
    tensor_to_slab_table: HashMap<TensorId, StorageId>,
    slab_table_to_tensors: HashMap<StorageId, Vec<TensorId>>,
    /// Distinct entry parameter tensors (`LoopProgram::params`) that are
    /// mutually disjoint whenever either side is writable (`TensorRole::InOut`
    /// or `TensorRole::Output`), per Seismic's `AliasRule::Disjoint` contract.
    param_tensors: HashSet<TensorId>,
    writable_tensors: HashSet<TensorId>,
}

impl AliasTable {
    pub fn from_tensors(tensors: &[TensorDecl]) -> Self {
        Self::build(tensors, &[])
    }

    pub fn from_program(program: &LoopProgram) -> Self {
        Self::build(&program.tensors, &program.params)
    }

    fn build(tensors: &[TensorDecl], params: &[RegionParam]) -> Self {
        let mut tensor_to_storage = HashMap::with_capacity(tensors.len());
        let mut storage_to_tensors: HashMap<StorageId, Vec<TensorId>> = HashMap::new();
        let mut slab_tensors = HashSet::new();
        let mut tensor_to_slab_table = HashMap::new();
        let mut slab_table_to_tensors: HashMap<StorageId, Vec<TensorId>> = HashMap::new();
        let mut writable_tensors = HashSet::new();
        for decl in tensors {
            tensor_to_storage.insert(decl.id, decl.view.storage);
            storage_to_tensors
                .entry(decl.view.storage)
                .or_default()
                .push(decl.id);
            if matches!(decl.role, crate::TensorRole::InOut | crate::TensorRole::Output) {
                writable_tensors.insert(decl.id);
            }
            let is_slab = decl.view.slab.is_some()
                || matches!(decl.view.access, StorageAccess::Slab { .. });
            if is_slab {
                slab_tensors.insert(decl.id);
            }
            if let Some(ref slab) = decl.view.slab {
                tensor_to_slab_table.insert(decl.id, slab.table_storage);
                slab_table_to_tensors
                    .entry(slab.table_storage)
                    .or_default()
                    .push(decl.id);
            }
        }
        let mut param_tensors = HashSet::new();
        for p in params {
            if let RegionParam::Tensor(tid) = p {
                param_tensors.insert(*tid);
            }
        }
        for tids in storage_to_tensors.values_mut() {
            tids.sort_unstable();
            tids.dedup();
        }
        for tids in slab_table_to_tensors.values_mut() {
            tids.sort_unstable();
            tids.dedup();
        }
        Self {
            tensor_to_storage,
            storage_to_tensors,
            slab_tensors,
            tensor_to_slab_table,
            slab_table_to_tensors,
            param_tensors,
            writable_tensors,
        }
    }

    /// Backing [`StorageId`] of `tensor`, if declared.
    pub fn storage_of(&self, tensor: TensorId) -> Option<StorageId> {
        self.tensor_to_storage.get(&tensor).copied()
    }

    /// Returns `true` if `tensor` is backed by a slab page table.
    pub fn is_slab(&self, tensor: TensorId) -> bool {
        self.slab_tensors.contains(&tensor)
    }

    /// All backing [`StorageId`]s associated with `tensor` (empty if unknown).
    pub fn storages_for_tensor(&self, tensor: TensorId) -> Vec<StorageId> {
        let mut out: Vec<StorageId> = self.storage_of(tensor).into_iter().collect();
        if let Some(&table_s) = self.tensor_to_slab_table.get(&tensor) {
            if !out.contains(&table_s) {
                out.push(table_s);
            }
        }
        out
    }

    /// All [`TensorId`]s backed by `storage` (sorted by `TensorId`).
    pub fn tensors_for_storage(&self, storage: StorageId) -> &[TensorId] {
        self.storage_to_tensors
            .get(&storage)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Returns `true` if `t1` and `t2` may refer to overlapping physical storage.
    ///
    /// Conservative when either tensor is unknown (`None` storage -> `true`) or
    /// when both tensors are slab-indexed (distinct `view.storage` does not prove
    /// slab payload disjointness).
    pub fn may_alias(&self, t1: TensorId, t2: TensorId) -> bool {
        if t1 == t2 {
            return true;
        }
        let (Some(s1), Some(s2)) = (self.storage_of(t1), self.storage_of(t2)) else {
            return true;
        };
        if s1 == s2 {
            return true;
        }
        if self.tensor_to_slab_table.get(&t1).copied() == Some(s2)
            || self.tensor_to_slab_table.get(&t2).copied() == Some(s1)
        {
            return true;
        }
        if self.slab_tensors.contains(&t1) && self.slab_tensors.contains(&t2) {
            if let (Some(&ts1), Some(&ts2)) = (
                self.tensor_to_slab_table.get(&t1),
                self.tensor_to_slab_table.get(&t2),
            ) {
                if ts1 == ts2 {
                    return true;
                }
            }
            // Distinct entry parameters where at least one is writable are
            // guaranteed disjoint by Seismic's `AliasRule::Disjoint` contract.
            let disjoint_params = self.param_tensors.contains(&t1)
                && self.param_tensors.contains(&t2)
                && (self.writable_tensors.contains(&t1) || self.writable_tensors.contains(&t2));
            if !disjoint_params {
                return true;
            }
        }
        false
    }

    /// Returns `true` if `tensor` may alias any tensor in `others`.
    pub fn any_may_alias(&self, tensor: TensorId, others: &HashSet<TensorId>) -> bool {
        others.iter().any(|&other| self.may_alias(tensor, other))
    }

    /// Returns `true` if `tensor` shares its physical storage (or slab pool /
    /// page-table storage) with at least one other declared [`TensorId`], or if
    /// its storage is unknown.
    pub fn has_distinct_alias(&self, tensor: TensorId) -> bool {
        let Some(storage) = self.storage_of(tensor) else {
            return true;
        };
        if self.tensors_for_storage(storage).len() > 1 {
            return true;
        }
        if self.slab_tensors.contains(&tensor) {
            if self
                .slab_tensors
                .iter()
                .any(|&other| other != tensor && self.may_alias(tensor, other))
            {
                return true;
            }
            if let Some(&table_s) = self.tensor_to_slab_table.get(&tensor) {
                if self
                    .tensors_for_storage(table_s)
                    .iter()
                    .any(|&other| other != tensor)
                {
                    return true;
                }
            }
        }
        if let Some(slab_users) = self.slab_table_to_tensors.get(&storage) {
            if slab_users.iter().any(|&other| other != tensor) {
                return true;
            }
        }
        false
    }
}

// ============================================================================
// TensorAccess & AccessSummary
// ============================================================================

/// Kind of memory access performed on a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessKind {
    Read,
    Write,
    AtomicRead,
    AtomicWrite,
    AtomicRmw,
}

impl AccessKind {
    pub const fn is_read(self) -> bool {
        matches!(self, Self::Read | Self::AtomicRead | Self::AtomicRmw)
    }

    pub const fn is_write(self) -> bool {
        matches!(self, Self::Write | Self::AtomicWrite | Self::AtomicRmw)
    }

    pub const fn is_atomic(self) -> bool {
        matches!(self, Self::AtomicRead | Self::AtomicWrite | Self::AtomicRmw)
    }
}

/// A single tensor memory access site collected from `LoopIR`.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorAccess {
    pub stmt_id: StmtId,
    pub scope: ControlScopeId,
    pub tensor: TensorId,
    pub component: Option<QuantizedComponent>,
    pub indices: Vec<PureExpr>,
    /// Optional dynamic source byte offset for [`Stmt::Repack`] source reads.
    pub src_byte_offset: Option<PureExpr>,
    pub kind: AccessKind,
    pub ordering: Option<MemoryOrdering>,
    /// Synchronization scope for [`Stmt::Atomic`] accesses.
    pub sync_scope: Option<SyncScope>,
}

/// Aggregated memory accesses and effect mask for a [`Stmt`] or [`Block`].
///
/// Stores [`TensorId`]s rather than detached cached [`StorageId`] sets so alias
/// queries always resolve against a live [`ProgramAnalysis`], eliminating
/// cross-revision alias table mixing by construction.
#[derive(Clone, Debug, Default)]
pub struct AccessSummary {
    pub accesses: Vec<TensorAccess>,
    pub read_tensors: HashSet<TensorId>,
    pub write_tensors: HashSet<TensorId>,
    pub effects: EffectMask,
}

impl AccessSummary {
    pub fn has_read(&self) -> bool {
        self.effects.contains(EffectMask::READ)
    }

    pub fn has_write(&self) -> bool {
        self.effects.contains(EffectMask::WRITE)
    }

    pub fn has_any_effect(&self, mask: EffectMask) -> bool {
        self.effects.intersects(mask)
    }

    /// Returns `true` if any read in this summary may alias `tensor` under `analysis`.
    pub fn reads_may_alias(&self, tensor: TensorId, analysis: &ProgramAnalysis<'_>) -> bool {
        self.read_tensors
            .iter()
            .any(|&rt| analysis.may_alias(rt, tensor))
    }

    /// Returns `true` if any write in this summary may alias `tensor` under `analysis`.
    pub fn writes_may_alias(&self, tensor: TensorId, analysis: &ProgramAnalysis<'_>) -> bool {
        self.write_tensors
            .iter()
            .any(|&wt| analysis.may_alias(wt, tensor))
    }

    /// Returns `true` if any read or write in this summary may alias `tensor` under `analysis`.
    pub fn touches_may_alias(&self, tensor: TensorId, analysis: &ProgramAnalysis<'_>) -> bool {
        self.reads_may_alias(tensor, analysis) || self.writes_may_alias(tensor, analysis)
    }
}

// ============================================================================
// Shared IrVisitor & Traversal Helpers
// ============================================================================

/// Shared immutable visitor over structured `LoopIR`.
///
/// Default implementations descend recursively through [`walk_block`],
/// [`walk_stmt`], [`walk_pure_expr`], [`walk_sym_expr`], and
/// [`walk_region_value`]. Passes override only the hooks they care about.
pub trait IrVisitor {
    fn visit_block(&mut self, block: &Block) {
        walk_block(self, block);
    }

    fn visit_stmt(&mut self, id: StmtId, stmt: &Stmt) {
        walk_stmt(self, id, stmt);
    }

    fn visit_pure_expr(&mut self, expr: &PureExpr) {
        walk_pure_expr(self, expr);
    }

    fn visit_sym_expr(&mut self, expr: &SymExpr) {
        walk_sym_expr(self, expr);
    }

    fn visit_region_value(&mut self, rv: &RegionValue) {
        walk_region_value(self, rv);
    }
}

/// Walk all statements and yields in `block`.
pub fn walk_block<V: IrVisitor + ?Sized>(visitor: &mut V, block: &Block) {
    for &(id, ref stmt) in &block.stmts {
        visitor.visit_stmt(id, stmt);
    }
    for rv in &block.yields {
        visitor.visit_region_value(rv);
    }
}

/// Exhaustively walk all child expressions and blocks of `stmt`.
pub fn walk_stmt<V: IrVisitor + ?Sized>(visitor: &mut V, _id: StmtId, stmt: &Stmt) {
    match stmt {
        Stmt::Let { expr, .. } => {
            visitor.visit_pure_expr(expr);
        }
        Stmt::DivRem { lhs, rhs, .. } => {
            visitor.visit_pure_expr(lhs);
            visitor.visit_pure_expr(rhs);
        }
        Stmt::Load { indices, .. } => {
            for ix in indices {
                visitor.visit_pure_expr(ix);
            }
        }
        Stmt::Store { indices, value, .. } => {
            for ix in indices {
                visitor.visit_pure_expr(ix);
            }
            visitor.visit_pure_expr(value);
        }
        Stmt::Repack {
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            for ix in src_batch_indices {
                visitor.visit_pure_expr(ix);
            }
            if let Some(off) = src_byte_offset {
                visitor.visit_pure_expr(off);
            }
            for ix in dst_batch_indices {
                visitor.visit_pure_expr(ix);
            }
            if let Some(ru) = row_unit {
                visitor.visit_pure_expr(ru);
            }
            visitor.visit_pure_expr(k_unit);
        }
        Stmt::Atomic {
            indices,
            args,
            slot_view,
            ..
        } => {
            for ix in indices {
                visitor.visit_pure_expr(ix);
            }
            for arg in args {
                visitor.visit_pure_expr(arg);
            }
            if let Some(crate::SlotViewBound::Contiguous {
                last_extent,
                last_index,
                ..
            }) = slot_view
            {
                visitor.visit_sym_expr(last_extent);
                visitor.visit_pure_expr(last_index);
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            visitor.visit_pure_expr(cond);
            visitor.visit_block(then_block);
            visitor.visit_block(else_block);
            for (_, tv, ev) in joins {
                visitor.visit_region_value(tv);
                visitor.visit_region_value(ev);
            }
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            visitor.visit_sym_expr(start);
            visitor.visit_sym_expr(end);
            visitor.visit_sym_expr(step);
            for (_, _, init, next) in carries {
                visitor.visit_pure_expr(init);
                visitor.visit_pure_expr(next);
            }
            visitor.visit_block(body);
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            for (_, _, init, next) in carries {
                visitor.visit_pure_expr(init);
                visitor.visit_pure_expr(next);
            }
            visitor.visit_block(cond_block);
            visitor.visit_pure_expr(cond);
            visitor.visit_block(body);
        }
        Stmt::Check { cond, .. } => {
            visitor.visit_pure_expr(cond);
        }
        Stmt::Return { value } => {
            visitor.visit_region_value(value);
        }
    }
}

/// Exhaustively walk child sub-expressions of `expr`.
pub fn walk_pure_expr<V: IrVisitor + ?Sized>(visitor: &mut V, expr: &PureExpr) {
    match expr {
        PureExpr::Const(_)
        | PureExpr::Val(_)
        | PureExpr::Axis(_)
        | PureExpr::Extent { .. } => {}
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            visitor.visit_pure_expr(arg);
        }
        PureExpr::Math { args, .. } => {
            for arg in args {
                visitor.visit_pure_expr(arg);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            visitor.visit_pure_expr(lhs);
            visitor.visit_pure_expr(rhs);
        }
        PureExpr::Fma { a, b, c, .. } => {
            visitor.visit_pure_expr(a);
            visitor.visit_pure_expr(b);
            visitor.visit_pure_expr(c);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            visitor.visit_pure_expr(cond);
            visitor.visit_pure_expr(then_val);
            visitor.visit_pure_expr(else_val);
        }
    }
}

/// Exhaustively walk child sub-expressions of `expr`.
pub fn walk_sym_expr<V: IrVisitor + ?Sized>(visitor: &mut V, expr: &SymExpr) {
    match expr {
        SymExpr::Const(_)
        | SymExpr::Param(_)
        | SymExpr::Axis(_)
        | SymExpr::Extent { .. } => {}
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            visitor.visit_sym_expr(a);
            visitor.visit_sym_expr(b);
        }
    }
}

/// Exhaustively walk child values of `rv`.
pub fn walk_region_value<V: IrVisitor + ?Sized>(visitor: &mut V, rv: &RegionValue) {
    match rv {
        RegionValue::Scalar(expr, _) => visitor.visit_pure_expr(expr),
        RegionValue::Tensor(_) => {}
        RegionValue::Tuple(items) => {
            for item in items {
                visitor.visit_region_value(item);
            }
        }
    }
}

/// Single-authority collector of all SSA [`ValId`]s referenced anywhere inside
/// a [`Stmt`], [`PureExpr`], [`SymExpr`], or [`RegionValue`] (including `For`
/// symbolic bounds and `Repack` operands) via [`IrVisitor`].
struct UsedValCollector<'a> {
    out: &'a mut HashSet<ValId>,
}

impl IrVisitor for UsedValCollector<'_> {
    fn visit_pure_expr(&mut self, expr: &PureExpr) {
        if let PureExpr::Val(v) = expr {
            self.out.insert(*v);
        }
        walk_pure_expr(self, expr);
    }

    fn visit_sym_expr(&mut self, expr: &SymExpr) {
        if let SymExpr::Param(v) = expr {
            self.out.insert(*v);
        }
        walk_sym_expr(self, expr);
    }
}

/// Collect all [`ValId`]s referenced in `stmt` (including `For` symbolic
/// bounds, `If` joins, and `Repack` operands) using the shared [`IrVisitor`].
pub fn collect_used_vals_in_stmt(stmt: &Stmt, out: &mut HashSet<ValId>) {
    let mut collector = UsedValCollector { out };
    walk_stmt(&mut collector, StmtId(0), stmt);
}

/// Collect all [`ValId`]s referenced in `expr` using the shared [`IrVisitor`].
pub fn collect_used_vals_in_expr(expr: &PureExpr, out: &mut HashSet<ValId>) {
    let mut collector = UsedValCollector { out };
    collector.visit_pure_expr(expr);
}

/// Collect all [`ValId`]s referenced in `rv` using the shared [`IrVisitor`].
pub fn collect_used_vals_in_region_value(rv: &RegionValue, out: &mut HashSet<ValId>) {
    let mut collector = UsedValCollector { out };
    collector.visit_region_value(rv);
}

// ============================================================================
// Unified Effect & Access Collector (Single Traversal)
// ============================================================================

fn collect_region_value_tensors(rv: &RegionValue, out: &mut Vec<TensorId>) {
    match rv {
        RegionValue::Scalar(_, _) => {}
        RegionValue::Tensor(tid) => out.push(*tid),
        RegionValue::Tuple(items) => {
            for item in items {
                collect_region_value_tensors(item, out);
            }
        }
    }
}

/// Sound closed integer interval `[lo, hi]` for static range analysis of
/// shifts and divisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntRange {
    pub lo: i128,
    pub hi: i128,
}

impl IntRange {
    pub const fn exact(v: i128) -> Self {
        Self { lo: v, hi: v }
    }

    pub const fn new(lo: i128, hi: i128) -> Option<Self> {
        if lo <= hi {
            Some(Self { lo, hi })
        } else {
            None
        }
    }

    /// Closed interval under exact integer arithmetic. A divisor interval
    /// must exclude zero so division extrema occur at its four corners.
    pub(crate) fn combine_sym(self, op: &SymExpr, rhs: Self) -> Option<Self> {
        let corners = |calc: fn(i128, i128) -> Option<i128>| {
            let ll = calc(self.lo, rhs.lo)?;
            let lh = calc(self.lo, rhs.hi)?;
            let hl = calc(self.hi, rhs.lo)?;
            let hh = calc(self.hi, rhs.hi)?;
            Self::new(ll.min(lh).min(hl).min(hh), ll.max(lh).max(hl).max(hh))
        };
        match op {
            SymExpr::Add(..) => Self::new(self.lo.checked_add(rhs.lo)?, self.hi.checked_add(rhs.hi)?),
            SymExpr::Sub(..) => Self::new(self.lo.checked_sub(rhs.hi)?, self.hi.checked_sub(rhs.lo)?),
            SymExpr::Mul(..) => corners(i128::checked_mul),
            SymExpr::Min(..) => Self::new(self.lo.min(rhs.lo), self.hi.min(rhs.hi)),
            SymExpr::Max(..) => Self::new(self.lo.max(rhs.lo), self.hi.max(rhs.hi)),
            SymExpr::FloorDiv(..) if rhs.lo > 0 || rhs.hi < 0 => corners(i128::checked_div_euclid),
            SymExpr::CeilDiv(..) if rhs.lo > 0 => corners(|a, b| {
                a.div_euclid(b).checked_add(i128::from(a.rem_euclid(b) != 0))
            }),
            _ => None,
        }
    }

    /// Closed interval under exact integer arithmetic for a pure binary operator.
    pub fn combine_pure_binary(self, op: PureBinaryOp, rhs: Self) -> Option<Self> {
        let corners = |calc: fn(i128, i128) -> Option<i128>| {
            let ll = calc(self.lo, rhs.lo)?;
            let lh = calc(self.lo, rhs.hi)?;
            let hl = calc(self.hi, rhs.lo)?;
            let hh = calc(self.hi, rhs.hi)?;
            Self::new(ll.min(lh).min(hl).min(hh), ll.max(lh).max(hl).max(hh))
        };
        match op {
            PureBinaryOp::Add => {
                Self::new(self.lo.checked_add(rhs.lo)?, self.hi.checked_add(rhs.hi)?)
            }
            PureBinaryOp::Sub => {
                Self::new(self.lo.checked_sub(rhs.hi)?, self.hi.checked_sub(rhs.lo)?)
            }
            PureBinaryOp::Mul => corners(i128::checked_mul),
            PureBinaryOp::Min => Self::new(self.lo.min(rhs.lo), self.hi.min(rhs.hi)),
            PureBinaryOp::Max => Self::new(self.lo.max(rhs.lo), self.hi.max(rhs.hi)),
            _ => None,
        }
    }

    pub fn fits_dtype(self, dtype: DType) -> bool {
        match dtype {
            DType::I32 => self.lo >= i128::from(i32::MIN) && self.hi <= i128::from(i32::MAX),
            DType::U32 => self.lo >= 0 && self.hi <= i128::from(u32::MAX),
            DType::U64 => self.lo >= 0 && self.hi <= i128::from(u64::MAX),
            _ => false,
        }
    }
}

/// Returns `true` iff `sym` is a shallow additive/unit-scaled tree whose
/// constants all fit in `i32`, guaranteeing `SymExpr::simplify()` cannot
/// saturate `i64` arithmetic during symbolic cancellation.
fn sym_safe_for_additive_simplify(sym: &SymExpr, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match sym {
        SymExpr::Const(c) => i32::try_from(*c).is_ok(),
        SymExpr::Axis(_) | SymExpr::Extent { .. } | SymExpr::Param(_) => true,
        SymExpr::Add(a, b) | SymExpr::Sub(a, b) => {
            sym_safe_for_additive_simplify(a, depth + 1)
                && sym_safe_for_additive_simplify(b, depth + 1)
        }
        SymExpr::Mul(a, b) => match (a.as_ref(), b.as_ref()) {
            (SymExpr::Const(c), other) | (other, SymExpr::Const(c)) if *c == -1 || *c == 1 => {
                sym_safe_for_additive_simplify(other, depth + 1)
            }
            _ => false,
        },
        _ => false,
    }
}

/// Optional `(min, max)` inclusive bounds for a symbolic expression.
pub type SymBoundsMap = BTreeMap<SymExpr, (Option<i64>, Option<i64>)>;

/// Convert `expr` to a `SymExpr` ONLY when its type is `I32`/`U32` (never `U64`)
/// and every subexpression and result is statically proven by `eval_sym_range` to
/// fit in `DType::I32` (and its own integer `DType`), guaranteeing `SymExpr`'s
/// `i64` arithmetic can never overflow or diverge from `PureExpr`'s `dtype` semantics.
pub fn pure_to_sym_checked<V, F>(
    expr: &PureExpr,
    val_to_sym: &V,
    eval_sym_range: &F,
) -> Option<SymExpr>
where
    V: Fn(ValId) -> Option<SymExpr>,
    F: Fn(&SymExpr) -> Option<(i128, i128)>,
{
    let fits = |sym: &SymExpr, dtype: DType| -> bool {
        eval_sym_range(sym)
            .and_then(|(lo, hi)| IntRange::new(lo, hi))
            .is_some_and(|r| r.fits_dtype(dtype) && r.fits_dtype(DType::I32))
    };
    match expr {
        PureExpr::Const(ReferenceScalar::I32(c)) => Some(SymExpr::Const(i64::from(*c))),
        PureExpr::Const(ReferenceScalar::U32(c)) => {
            i32::try_from(*c).ok().map(|v| SymExpr::Const(i64::from(v)))
        }
        PureExpr::Const(ReferenceScalar::U64(_)) => None,
        PureExpr::Axis(ax) => {
            let sym = SymExpr::Axis(*ax);
            fits(&sym, DType::I32).then_some(sym)
        }
        PureExpr::Extent { tensor, axis } => {
            let sym = SymExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            };
            fits(&sym, DType::I32).then_some(sym)
        }
        PureExpr::Val(v) => {
            let sym = val_to_sym(*v)?;
            fits(&sym, DType::I32).then_some(sym)
        }
        PureExpr::Cast { arg, to, .. } if matches!(to, DType::I32 | DType::U32) => {
            let inner = pure_to_sym_checked(arg, val_to_sym, eval_sym_range)?;
            fits(&inner, *to).then_some(inner)
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } if matches!(dtype, DType::I32 | DType::U32) => {
            let l = pure_to_sym_checked(lhs, val_to_sym, eval_sym_range)?;
            let r = pure_to_sym_checked(rhs, val_to_sym, eval_sym_range)?;
            let sym = match op {
                PureBinaryOp::Add => SymExpr::Add(Box::new(l), Box::new(r)),
                PureBinaryOp::Sub => SymExpr::Sub(Box::new(l), Box::new(r)),
                PureBinaryOp::Mul => SymExpr::Mul(Box::new(l), Box::new(r)),
                _ => return None,
            };
            fits(&sym, *dtype).then_some(sym)
        }
        _ => None,
    }
}

#[derive(Clone, Default)]
pub(crate) struct RangeEnv {
    pub(crate) sym_bounds: SymBoundsMap,
    pub(crate) extent_defs: HashMap<(TensorId, usize), SymExpr>,
    pub(crate) val_ranges: HashMap<ValId, IntRange>,
    pub(crate) val_syms: HashMap<ValId, SymExpr>,
    pub(crate) val_bools: HashMap<ValId, bool>,
    pub(crate) axis_ranges: HashMap<AxisId, IntRange>,
    /// For unit-step zero-start `For` loops (`0..end`), records `axis -> end`.
    pub(crate) axis_unit_ends: HashMap<AxisId, SymExpr>,
}

impl RangeEnv {
    pub(crate) fn from_program_and_bounds(
        program: &LoopProgram,
        sym_bounds: SymBoundsMap,
    ) -> Self {
        let mut extent_defs = HashMap::new();
        for decl in &program.tensors {
            for (axis_idx, ext) in decl.view.extents.iter().enumerate() {
                let self_ext = SymExpr::Extent {
                    tensor: decl.id,
                    axis: axis_idx,
                };
                if *ext != self_ext {
                    extent_defs.insert((decl.id, axis_idx), ext.clone());
                }
            }
        }
        Self {
            sym_bounds,
            extent_defs,
            ..Self::default()
        }
    }

    pub(crate) fn eval_sym_range(&self, sym: &SymExpr) -> Option<IntRange> {
        self.eval_sym_range_inner(sym, true, 0)
    }

    fn lookup_sym_bounds(&self, sym: &SymExpr) -> Option<(Option<i64>, Option<i64>)> {
        if let Some(&b) = self.sym_bounds.get(sym) {
            return Some(b);
        }
        if sym_safe_for_additive_simplify(sym, 0) {
            let s = sym.simplify();
            if let Some(&b) = self.sym_bounds.get(&s) {
                return Some(b);
            }
        }
        None
    }

    fn eval_sym_range_inner(
        &self,
        sym: &SymExpr,
        allow_reverse: bool,
        depth: usize,
    ) -> Option<IntRange> {
        if depth > 16 {
            return None;
        }
        if let SymExpr::Const(c) = sym {
            return Some(IntRange::exact(i128::from(*c)));
        }
        // Check exact `sym_bounds` match first (without calling saturating `simplify()`).
        let bound_hint = self.lookup_sym_bounds(sym);
        if let Some((Some(l), Some(h))) = bound_hint {
            return IntRange::new(i128::from(l), i128::from(h));
        }
        let structural = match sym {
            SymExpr::Const(c) => Some(IntRange::exact(i128::from(*c))),
            SymExpr::Axis(ax) => self.axis_ranges.get(ax).copied(),
            SymExpr::Extent { tensor, axis } => {
                if let Some(def_sym) = self.extent_defs.get(&(*tensor, *axis)) {
                    if let Some(dr) = self.eval_sym_range_inner(def_sym, allow_reverse, depth + 1) {
                        let (lo, hi) = bound_hint.unwrap_or((Some(0), None));
                        let l = dr.lo.max(i128::from(lo.unwrap_or(0).max(0)));
                        let h = hi.map_or(dr.hi, |h| dr.hi.min(i128::from(h)));
                        return IntRange::new(l, h);
                    }
                }
                let (lo, hi) = bound_hint.unwrap_or((Some(0), None));
                let l = i128::from(lo.unwrap_or(0).max(0));
                let h = i128::from(hi.unwrap_or(i64::MAX));
                return IntRange::new(l, h);
            }
            SymExpr::Param(v) => {
                if let Some(&r) = self.val_ranges.get(v) {
                    Some(r)
                } else {
                    None
                }
            }
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Min(a, b)
            | SymExpr::Max(a, b) => {
                if allow_reverse && matches!(sym, SymExpr::Add(..) | SymExpr::Sub(..)) {
                    if let Some(r) = self.try_reverse_axis_range(sym) {
                        return Some(r);
                    }
                }
                self.eval_sym_range_inner(a, allow_reverse, depth + 1)
                    .zip(self.eval_sym_range_inner(b, allow_reverse, depth + 1))
                    .and_then(|(lhs, rhs)| lhs.combine_sym(sym, rhs))
            }
        };
        match (structural, bound_hint) {
            (Some(r), Some((lo, hi))) => {
                let l = lo.map_or(r.lo, |v| r.lo.max(i128::from(v)));
                let h = hi.map_or(r.hi, |v| r.hi.min(i128::from(v)));
                IntRange::new(l, h)
            }
            (Some(r), None) => Some(r),
            (None, Some((lo, hi))) if lo.is_some() || hi.is_some() => IntRange::new(
                i128::from(lo.unwrap_or(i64::MIN)),
                i128::from(hi.unwrap_or(i64::MAX)),
            ),
            (None, _) => None,
        }
    }

    /// Recognize `(end - c) - ax` where `ax` is a unit-step `0..end` loop axis
    /// (so `0 <= ax <= end - 1`), yielding `[1 - c, end.hi - c]`.
    fn try_reverse_axis_range(&self, expr: &SymExpr) -> Option<IntRange> {
        if !sym_safe_for_additive_simplify(expr, 0) {
            return None;
        }
        let simplified = expr.simplify();
        for (&ax, end) in &self.axis_unit_ends {
            if !sym_safe_for_additive_simplify(end, 0) {
                continue;
            }
            // Check if `simplified + ax - end` is a constant `-c`.
            let diff = SymExpr::Sub(
                Box::new(SymExpr::Add(
                    Box::new(simplified.clone()),
                    Box::new(SymExpr::Axis(ax)),
                )),
                Box::new(end.clone()),
            )
            .simplify();
            if let SymExpr::Const(neg_c) = diff {
                let end_r = self.eval_sym_range_inner(end, false, 0)?;
                if !end_r.fits_dtype(DType::I32) {
                    continue;
                }
                let c = i128::from(neg_c).checked_neg()?;
                let lo = 1i128.checked_sub(c)?;
                let hi = end_r.hi.checked_sub(c)?;
                return IntRange::new(lo, hi);
            }
        }
        None
    }

    /// Convert `expr` to a `SymExpr` ONLY when its type is `I32`/`U32` (never `U64`)
    /// and every subexpression and result is statically proven to fit in `DType::I32`,
    /// guaranteeing `SymExpr`'s `i64` arithmetic can never overflow or diverge from
    /// `PureExpr`'s `dtype` semantics.
    pub(crate) fn pure_to_sym(&self, expr: &PureExpr) -> Option<SymExpr> {
        pure_to_sym_checked(
            expr,
            &|v| {
                self.val_syms
                    .get(&v)
                    .filter(|_| self.val_ranges.get(&v).is_some_and(|r| r.fits_dtype(DType::I32)))
                    .cloned()
            },
            &|sym| self.eval_sym_range(sym).map(|r| (r.lo, r.hi)),
        )
    }

    pub(crate) fn eval_pure_range(&self, expr: &PureExpr) -> Option<IntRange> {
        if let Some(sym) = self.pure_to_sym(expr) {
            if let Some(r) = self.eval_sym_range(&sym) {
                return Some(r);
            }
        }
        match expr {
            PureExpr::Const(ReferenceScalar::I32(c)) => Some(IntRange::exact(i128::from(*c))),
            PureExpr::Const(ReferenceScalar::U32(c)) => Some(IntRange::exact(i128::from(*c))),
            PureExpr::Const(ReferenceScalar::U64(c)) => Some(IntRange::exact(i128::from(*c))),
            // `interp.rs` evaluates `PureExpr::Axis` and `PureExpr::Extent` as `i32`
            // (`val as i32`); reject any range that could truncate or sign-wrap.
            PureExpr::Axis(ax) => self
                .axis_ranges
                .get(ax)
                .copied()
                .filter(|r| r.fits_dtype(DType::I32)),
            PureExpr::Extent { tensor, axis } => self
                .eval_sym_range(&SymExpr::Extent {
                    tensor: *tensor,
                    axis: *axis,
                })
                .filter(|r| r.fits_dtype(DType::I32)),
            PureExpr::Val(v) => self.val_ranges.get(v).copied(),
            PureExpr::Cast { arg, to, .. }
                if matches!(to, DType::I32 | DType::U32 | DType::U64) =>
            {
                let r = self.eval_pure_range(arg)?;
                r.fits_dtype(*to).then_some(r)
            }
            PureExpr::Binary {
                op,
                lhs,
                rhs,
                dtype,
            } if matches!(dtype, DType::I32 | DType::U32 | DType::U64) => {
                if matches!(op, PureBinaryOp::BitAnd) {
                    if let Some(mr) = self.eval_pure_range(rhs) {
                        if mr.lo == mr.hi && mr.lo >= 0 {
                            let res = IntRange { lo: 0, hi: mr.lo };
                            return res.fits_dtype(*dtype).then_some(res);
                        }
                    }
                    if let Some(ml) = self.eval_pure_range(lhs) {
                        if ml.lo == ml.hi && ml.lo >= 0 {
                            let res = IntRange { lo: 0, hi: ml.lo };
                            return res.fits_dtype(*dtype).then_some(res);
                        }
                    }
                    return None;
                }
                let ra = self.eval_pure_range(lhs)?;
                let rb = self.eval_pure_range(rhs)?;
                let res = match op {
                    PureBinaryOp::Add => {
                        IntRange::new(ra.lo.checked_add(rb.lo)?, ra.hi.checked_add(rb.hi)?)?
                    }
                    PureBinaryOp::Sub => {
                        IntRange::new(ra.lo.checked_sub(rb.hi)?, ra.hi.checked_sub(rb.lo)?)?
                    }
                    PureBinaryOp::Mul => {
                        let corners = [
                            ra.lo.checked_mul(rb.lo)?,
                            ra.lo.checked_mul(rb.hi)?,
                            ra.hi.checked_mul(rb.lo)?,
                            ra.hi.checked_mul(rb.hi)?,
                        ];
                        IntRange::new(*corners.iter().min()?, *corners.iter().max()?)?
                    }
                    _ => return None,
                };
                res.fits_dtype(*dtype).then_some(res)
            }
            _ => None,
        }
    }

    pub(crate) fn eval_pure_bool(&self, expr: &PureExpr) -> Option<bool> {
        match expr {
            PureExpr::Const(ReferenceScalar::Bool(b)) => Some(*b),
            PureExpr::Val(v) => self.val_bools.get(v).copied(),
            PureExpr::Unary {
                op: seismic_lang::syntax::ast::UnaryOp::Not,
                arg,
                ..
            } => self.eval_pure_bool(arg).map(|b| !b),
            PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs,
                rhs,
                ..
            } => match (self.eval_pure_bool(lhs), self.eval_pure_bool(rhs)) {
                (Some(true), Some(true)) => Some(true),
                (Some(false), _) | (_, Some(false)) => Some(false),
                _ => None,
            },
            PureExpr::Binary {
                op: PureBinaryOp::LogicalOr,
                lhs,
                rhs,
                ..
            } => match (self.eval_pure_bool(lhs), self.eval_pure_bool(rhs)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            PureExpr::Binary {
                op:
                    op @ (PureBinaryOp::Lt
                    | PureBinaryOp::Le
                    | PureBinaryOp::Gt
                    | PureBinaryOp::Ge
                    | PureBinaryOp::Eq
                    | PureBinaryOp::Ne),
                lhs,
                rhs,
                ..
            } => {
                let rl = self.eval_pure_range(lhs)?;
                let rr = self.eval_pure_range(rhs)?;
                match op {
                    PureBinaryOp::Lt => {
                        if rl.hi < rr.lo {
                            Some(true)
                        } else if rl.lo >= rr.hi {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    PureBinaryOp::Le => {
                        if rl.hi <= rr.lo {
                            Some(true)
                        } else if rl.lo > rr.hi {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    PureBinaryOp::Gt => {
                        if rl.lo > rr.hi {
                            Some(true)
                        } else if rl.hi <= rr.lo {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    PureBinaryOp::Ge => {
                        if rl.lo >= rr.hi {
                            Some(true)
                        } else if rl.hi < rr.lo {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    PureBinaryOp::Eq => {
                        if rl.lo == rl.hi && rr.lo == rr.hi && rl.lo == rr.lo {
                            Some(true)
                        } else if rl.hi < rr.lo || rr.hi < rl.lo {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    PureBinaryOp::Ne => {
                        if rl.hi < rr.lo || rr.hi < rl.lo {
                            Some(true)
                        } else if rl.lo == rl.hi && rr.lo == rr.hi && rl.lo == rr.lo {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    _ => unreachable!(),
                }
            }
            _ => None,
        }
    }

    pub(crate) fn record_if_joins(&mut self, joins: &[(RegionParam, RegionValue, RegionValue)]) {
        for (rp, tv, ev) in joins {
            if let (
                RegionParam::Scalar(v, dt),
                RegionValue::Scalar(te, _),
                RegionValue::Scalar(ee, _),
            ) = (rp, tv, ev)
            {
                if matches!(dt, DType::I32 | DType::U32 | DType::U64) {
                    if let (Some(rt), Some(re)) =
                        (self.eval_pure_range(te), self.eval_pure_range(ee))
                    {
                        self.val_ranges.insert(
                            *v,
                            IntRange {
                                lo: rt.lo.min(re.lo),
                                hi: rt.hi.max(re.hi),
                            },
                        );
                    }
                } else if *dt == DType::Bool {
                    if let (Some(bt), Some(be)) = (self.eval_pure_bool(te), self.eval_pure_bool(ee))
                    {
                        if bt == be {
                            self.val_bools.insert(*v, bt);
                        }
                    }
                }
            }
        }
    }

    // The AST lift and the lowered program must use the same interval
    // proof before discharging a downstream shift or divisor check.
    pub(crate) fn record_div_rem(
        &mut self,
        dst: ValId,
        lhs: &PureExpr,
        rhs: &PureExpr,
        dtype: DType,
        is_rem: bool,
    ) {
        if !dtype.is_int() {
            return;
        }
        let Some(divisor) = self.eval_pure_range(rhs).filter(|r| r.lo >= 1) else {
            return;
        };
        let dividend = self.eval_pure_range(lhs);
        if dtype == DType::I32 && !dividend.is_some_and(|r| r.lo >= 0) {
            return;
        }
        let result = if is_rem {
            let max_rem = divisor.hi - 1;
            IntRange { lo: 0, hi: dividend.map_or(max_rem, |r| r.hi.min(max_rem)) }
        } else if let Some(r) = dividend {
            IntRange { lo: r.lo / divisor.hi, hi: r.hi / divisor.lo }
        } else {
            return;
        };
        self.val_ranges.insert(dst, result);
    }

    pub(crate) fn record_axis_range(&mut self, axis: AxisId, start: &SymExpr, end: &SymExpr) {
        if let Some(rs) = self.eval_sym_range(start) {
            let hi = self
                .eval_sym_range(end)
                .and_then(|re| re.hi.checked_sub(1))
                .unwrap_or(i128::from(i64::MAX));
            if rs.lo <= hi {
                self.axis_ranges.insert(axis, IntRange { lo: rs.lo, hi });
            }
        }
    }

    pub(crate) fn record_stmt_defs(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let { dst, dtype, expr } => {
                if let Some(sym) = self.pure_to_sym(expr) {
                    self.val_syms.insert(*dst, sym);
                }
                if let Some(r) = self.eval_pure_range(expr) {
                    self.val_ranges.insert(*dst, r);
                }
                if *dtype == DType::Bool {
                    if let Some(b) = self.eval_pure_bool(expr) {
                        self.val_bools.insert(*dst, b);
                    }
                }
            }
            Stmt::DivRem { dst, is_rem, lhs, rhs, dtype } => {
                self.record_div_rem(*dst, lhs, rhs, *dtype, *is_rem);
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                ..
            } => {
                let s_simp = start.simplify();
                let st_simp = step.simplify();
                if s_simp == SymExpr::Const(0) && st_simp == SymExpr::Const(1) {
                    self.axis_unit_ends.insert(*axis, end.simplify());
                }
                self.record_axis_range(*axis, start, end);
            }
            Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::If { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AccessDetail {
    Effects,
    Tensors,
    Sites,
}

struct AccessEffectCollector {
    detail: AccessDetail,
    current_scope: ControlScopeId,
    summary: AccessSummary,
    escaping_tensors: HashSet<TensorId>,
    range_env: RangeEnv,
}

impl AccessEffectCollector {
    fn new(detail: AccessDetail, initial_scope: ControlScopeId) -> Self {
        Self::with_range_env(detail, initial_scope, RangeEnv::default())
    }

    fn with_range_env(
        detail: AccessDetail,
        initial_scope: ControlScopeId,
        range_env: RangeEnv,
    ) -> Self {
        Self {
            detail,
            current_scope: initial_scope,
            summary: AccessSummary::default(),
            escaping_tensors: HashSet::new(),
            range_env,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_access(
        &mut self,
        stmt_id: StmtId,
        scope: ControlScopeId,
        tensor: TensorId,
        component: Option<QuantizedComponent>,
        indices: Vec<PureExpr>,
        src_byte_offset: Option<PureExpr>,
        kind: AccessKind,
        ordering: Option<MemoryOrdering>,
        sync_scope: Option<SyncScope>,
    ) {
        if self.detail == AccessDetail::Effects {
            return;
        }
        if kind.is_read() {
            self.summary.read_tensors.insert(tensor);
        }
        if kind.is_write() {
            self.summary.write_tensors.insert(tensor);
        }
        if self.detail == AccessDetail::Tensors {
            return;
        }
        self.summary.accesses.push(TensorAccess {
            stmt_id,
            scope,
            tensor,
            component,
            indices,
            src_byte_offset,
            kind,
            ordering,
            sync_scope,
        });
    }

    fn record_escaping(&mut self, rv: &RegionValue) {
        if self.detail != AccessDetail::Sites {
            return;
        }
        let mut tids = Vec::new();
        collect_region_value_tensors(rv, &mut tids);
        self.escaping_tensors.extend(tids);
    }
}

impl IrVisitor for AccessEffectCollector {
    fn visit_block(&mut self, block: &Block) {
        let prev_scope = self.current_scope;
        self.current_scope = block.scope;
        for rv in &block.yields {
            self.record_escaping(rv);
        }
        walk_block(self, block);
        self.current_scope = prev_scope;
    }

    fn visit_stmt(&mut self, id: StmtId, stmt: &Stmt) {
        if self.detail != AccessDetail::Tensors {
            self.range_env.record_stmt_defs(stmt);
        }
        match stmt {
            Stmt::Let { .. } => {}
            Stmt::DivRem { rhs, dtype, .. } => {
                let proven_safe = !divrem_may_fail(rhs, *dtype)
                    || self
                        .range_env
                        .eval_pure_range(rhs)
                        .is_some_and(|r| r.lo >= 1);
                if !proven_safe {
                    self.summary.effects |= EffectMask::MAY_FAIL;
                }
            }
            Stmt::Load {
                scope,
                tensor,
                indices,
                component,
                ..
            } => {
                self.summary.effects |= EffectMask::READ;
                self.record_access(
                    id,
                    *scope,
                    *tensor,
                    *component,
                    if self.detail == AccessDetail::Sites {
                        indices.clone()
                    } else {
                        Vec::new()
                    },
                    None,
                    AccessKind::Read,
                    None,
                    None,
                );
            }
            Stmt::Store {
                scope,
                tensor,
                indices,
                ..
            } => {
                self.summary.effects |= EffectMask::WRITE;
                self.record_access(
                    id,
                    *scope,
                    *tensor,
                    None,
                    if self.detail == AccessDetail::Sites {
                        indices.clone()
                    } else {
                        Vec::new()
                    },
                    None,
                    AccessKind::Write,
                    None,
                    None,
                );
            }
            Stmt::Repack {
                scope,
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                self.summary.effects |= EffectMask::READ | EffectMask::WRITE | EffectMask::REPACK;
                if self.detail == AccessDetail::Tensors {
                    self.summary.read_tensors.insert(*src);
                    self.summary.write_tensors.insert(*dst);
                } else if self.detail == AccessDetail::Sites {
                    let mut src_idx = src_batch_indices.clone();
                    if let Some(ru) = row_unit {
                        src_idx.push(ru.clone());
                    }
                    src_idx.push(k_unit.clone());
                    self.record_access(
                        id,
                        *scope,
                        *src,
                        None,
                        src_idx,
                        src_byte_offset.clone(),
                        AccessKind::Read,
                        None,
                        None,
                    );

                    let mut dst_idx = dst_batch_indices.clone();
                    if let Some(ru) = row_unit {
                        dst_idx.push(ru.clone());
                    }
                    dst_idx.push(k_unit.clone());
                    self.record_access(
                        id,
                        *scope,
                        *dst,
                        None,
                        dst_idx,
                        None,
                        AccessKind::Write,
                        None,
                        None,
                    );
                }
            }
            Stmt::Atomic {
                scope_id,
                op,
                tensor,
                indices,
                ordering,
                scope,
                ..
            } => {
                self.summary.effects |= atomic_effect_mask(*op, *ordering);
                let kind = match op {
                    AtomicOp::LoadAcquireU64 => AccessKind::AtomicRead,
                    AtomicOp::StoreReleaseU64 => AccessKind::AtomicWrite,
                    AtomicOp::AwaitSlot | AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                        AccessKind::AtomicRmw
                    }
                };
                self.record_access(
                    id,
                    *scope_id,
                    *tensor,
                    None,
                    if self.detail == AccessDetail::Sites {
                        indices.clone()
                    } else {
                        Vec::new()
                    },
                    None,
                    kind,
                    Some(*ordering),
                    Some(*scope),
                );
            }
            Stmt::Check { .. } => {
                self.summary.effects |= EffectMask::MAY_FAIL;
            }
            Stmt::Return { value } => {
                self.summary.effects |= EffectMask::CONTROL_RETURN;
                self.record_escaping(value);
            }
            Stmt::While { .. } => {
                self.summary.effects |= EffectMask::WHILE_LOOP;
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                let mut arm_tids = Vec::new();
                for (param, then_val, else_val) in joins {
                    arm_tids.clear();
                    collect_region_value_tensors(then_val, &mut arm_tids);
                    for &tid in &arm_tids {
                        self.summary.effects |= EffectMask::READ;
                        self.record_access(
                            id,
                            then_block.scope,
                            tid,
                            None,
                            Vec::new(),
                            None,
                            AccessKind::Read,
                            None,
                            None,
                        );
                    }
                    arm_tids.clear();
                    collect_region_value_tensors(else_val, &mut arm_tids);
                    for &tid in &arm_tids {
                        self.summary.effects |= EffectMask::READ;
                        self.record_access(
                            id,
                            else_block.scope,
                            tid,
                            None,
                            Vec::new(),
                            None,
                            AccessKind::Read,
                            None,
                            None,
                        );
                    }
                    if let RegionParam::Tensor(dst) = param {
                        self.summary.effects |= EffectMask::WRITE;
                        self.record_access(
                            id,
                            self.current_scope,
                            *dst,
                            None,
                            Vec::new(),
                            None,
                            AccessKind::Write,
                            None,
                            None,
                        );
                    }
                }
            }
            Stmt::For { .. } => {}
        }
        walk_stmt(self, id, stmt);
        if self.detail != AccessDetail::Tensors {
            if let Stmt::If { joins, .. } = stmt {
                self.range_env.record_if_joins(joins);
            }
        }
    }

    fn visit_pure_expr(&mut self, expr: &PureExpr) {
        if self.detail == AccessDetail::Tensors {
            return;
        }
        if let PureExpr::Binary {
            op: PureBinaryOp::Shl | PureBinaryOp::Shr,
            rhs,
            dtype,
            ..
        } = expr
        {
            let bit_width: Option<i128> = match dtype {
                DType::I32 | DType::U32 => Some(32),
                DType::U64 => Some(64),
                _ => None,
            };
            let proven_safe = !shift_may_fail(rhs, *dtype)
                || bit_width.is_some_and(|bw| {
                    self.range_env
                        .eval_pure_range(rhs)
                        .is_some_and(|r| r.lo >= 0 && r.hi < bw)
                });
            if !proven_safe {
                self.summary.effects |= EffectMask::MAY_FAIL;
            }
        }
        walk_pure_expr(self, expr);
    }

    fn visit_sym_expr(&mut self, expr: &SymExpr) {
        if self.detail == AccessDetail::Tensors {
            return;
        }
        if let SymExpr::FloorDiv(_, denom) | SymExpr::CeilDiv(_, denom) = expr {
            let proven_safe = !sym_divisor_may_fail(denom)
                || self
                    .range_env
                    .eval_sym_range(denom)
                    .is_some_and(|r| r.lo >= 1);
            if !proven_safe {
                self.summary.effects |= EffectMask::MAY_FAIL;
            }
        }
        walk_sym_expr(self, expr);
    }
}

/// Tensor identities for the block, including nested accesses and tensor joins.
/// A detached scheduled body needs this projection without the parent program,
/// address expressions or live alias tables. Keep the order deterministic.
pub fn block_tensor_accesses(block: &Block) -> (Vec<TensorId>, Vec<TensorId>) {
    let mut collector = AccessEffectCollector::new(AccessDetail::Tensors, block.scope);
    collector.visit_block(block);
    let ordered = |ids: HashSet<TensorId>| {
        let mut ids: Vec<_> = ids.into_iter().collect();
        ids.sort_unstable();
        ids
    };
    (
        ordered(collector.summary.read_tensors),
        ordered(collector.summary.write_tensors),
    )
}

/// Compute the aggregated [`EffectMask`] of `stmt` (including nested blocks and expressions).
pub fn stmt_effect_mask(stmt: &Stmt) -> EffectMask {
    let mut collector = AccessEffectCollector::new(AccessDetail::Effects, ControlScopeId(0));
    collector.visit_stmt(StmtId(0), stmt);
    collector.summary.effects
}

/// Compute the aggregated [`EffectMask`] of `block` (including nested blocks and expressions).
pub fn block_effect_mask(block: &Block) -> EffectMask {
    let mut collector = AccessEffectCollector::new(AccessDetail::Effects, block.scope);
    collector.visit_block(block);
    collector.summary.effects
}

// ============================================================================
// Single-Owner Immutable ProgramAnalysis
// ============================================================================

struct ScratchScopeCollector {
    scope_to_scratches: HashMap<ControlScopeId, Vec<TensorId>>,
    scratch_to_scope: HashMap<TensorId, ControlScopeId>,
}

impl IrVisitor for ScratchScopeCollector {
    fn visit_block(&mut self, block: &Block) {
        if !block.local_scratches.is_empty() {
            self.scope_to_scratches
                .insert(block.scope, block.local_scratches.clone());
            for &tid in &block.local_scratches {
                self.scratch_to_scope.insert(tid, block.scope);
            }
        }
        walk_block(self, block);
    }
}

// ============================================================================
// Whole-Program Logical Value Dependencies (`LogicalDepMap`)
// ============================================================================

/// Whole-program logical dependency summary for one SSA value or expression in
/// a [`LoopProgram`], independent of any physical hardware participant mapping.
///
/// Physical uniformity (`Invocation | Workgroup(Cta) | Lane`) is derived
/// strictly from `(LogicalDepMap, ParticipantMap)` in `seismic-schedule` —
/// never via ad-hoc per-block closures that default unseen `ValId`s to uniform.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LogicalValDep {
    /// Logical loop axes this value transitively depends on via direct `Axis`
    /// references, transitive SSA values, enclosing control flow (`If`/`While`
    /// conditions and `For` bounds), loop carries, and transitive
    /// `TensorDecl::view.extents`.
    pub axes: BTreeSet<AxisId>,
    /// True when the value is intrinsically lane-specific or unresolved (e.g.
    /// `Stmt::Atomic`, an unseen/missing `ValId`, a missing `TensorDecl`, or a
    /// cyclic/self-referential `Scratch` extent). Forces physical `Lane` scope
    /// under every participant map (fail-closed).
    pub opaque_divergent: bool,
    /// True when the value (or a transitive dependency) originates from a
    /// non-rematerializable operation (`Stmt::Load`, `Stmt::DivRem`,
    /// `Stmt::Atomic`, `Stmt::If` join, or `Stmt::For`/`Stmt::While` carry).
    pub non_rematerializable: bool,
}

impl LogicalValDep {
    /// Fail-closed dependency for an unseen/missing `ValId` or ill-formed extent.
    pub fn opaque() -> Self {
        Self {
            axes: BTreeSet::new(),
            opaque_divergent: true,
            non_rematerializable: true,
        }
    }

    /// Join `other` into `self` in place, returning `true` iff `self` grew.
    pub fn join_assign(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for &ax in &other.axes {
            if self.axes.insert(ax) {
                changed = true;
            }
        }
        if other.opaque_divergent && !self.opaque_divergent {
            self.opaque_divergent = true;
            changed = true;
        }
        if other.non_rematerializable && !self.non_rematerializable {
            self.non_rematerializable = true;
            changed = true;
        }
        changed
    }

    /// Lattice join of two logical dependencies.
    pub fn joined(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.join_assign(other);
        out
    }

    /// True iff this value depends on zero logical loop axes and is not opaque.
    pub fn is_invocation_invariant(&self) -> bool {
        !self.opaque_divergent && self.axes.is_empty()
    }

    /// True iff this value is pure, invocation-invariant, and cheap to
    /// rematerialize across stage boundaries.
    pub fn is_rematerializable_invariant(&self) -> bool {
        self.is_invocation_invariant() && !self.non_rematerializable
    }
}

/// Whole-program logical value dependency map computed ONCE over a
/// [`LoopProgram`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LogicalDepMap {
    vals: HashMap<ValId, LogicalValDep>,
    parallel_axes: HashSet<AxisId>,
}

impl LogicalDepMap {
    /// Compute whole-program logical value dependencies for `program` (data
    /// dependencies, control dependencies, thread-private local scratches,
    /// written-tensor dependencies, fixed-point loop carries, and transitive
    /// `TensorDecl::view.extents`).
    pub fn from_program(program: &LoopProgram) -> Self {
        let mut builder = LogicalDepBuilder::default();
        for p in &program.params {
            if let RegionParam::Scalar(val, _) = p {
                builder.map.vals.entry(*val).or_default();
            }
        }
        let root_ctrl = LogicalValDep::default();
        let active_axes = BTreeSet::new();
        let active_par_axes = BTreeSet::new();
        builder.walk_block(
            &program.body,
            &program.tensors,
            &root_ctrl,
            &active_axes,
            &active_par_axes,
        );
        builder.map
    }

    /// Look up the logical dependency of `val`. Returns `None` if `val` was
    /// never defined in the program (callers must fail closed via
    /// [`Self::val_dep_or_opaque`]).
    pub fn get(&self, val: ValId) -> Option<&LogicalValDep> {
        self.vals.get(&val)
    }

    /// Look up the logical dependency of `val`, failing closed to
    /// [`LogicalValDep::opaque`] if `val` is unseen in the program.
    pub fn val_dep_or_opaque(&self, val: ValId) -> LogicalValDep {
        self.vals
            .get(&val)
            .cloned()
            .unwrap_or_else(LogicalValDep::opaque)
    }

    /// All `AxisId`s declared with `parallel: true` anywhere in the program.
    pub fn parallel_axes(&self) -> &HashSet<AxisId> {
        &self.parallel_axes
    }

    /// Evaluate the logical dependencies of a [`SymExpr`] against this map and
    /// `tensors`, resolving `SymExpr::Extent { tensor, axis }` transitively
    /// through `TensorDecl::view.extents[axis]`.
    pub fn eval_sym_expr(&self, expr: &SymExpr, tensors: &[TensorDecl]) -> LogicalValDep {
        let mut visited_extents = HashSet::new();
        self.eval_sym_expr_inner(expr, tensors, &mut visited_extents)
    }

    fn eval_sym_expr_inner(
        &self,
        expr: &SymExpr,
        tensors: &[TensorDecl],
        visited_extents: &mut HashSet<(TensorId, usize)>,
    ) -> LogicalValDep {
        match expr {
            SymExpr::Const(_) => LogicalValDep::default(),
            SymExpr::Axis(ax) => {
                let mut dep = LogicalValDep::default();
                dep.axes.insert(*ax);
                dep
            }
            SymExpr::Param(v) => self.val_dep_or_opaque(*v),
            SymExpr::Extent { tensor, axis } => {
                let decl = tensors
                    .get(tensor.0 as usize)
                    .filter(|t| t.id == *tensor)
                    .or_else(|| tensors.iter().find(|t| t.id == *tensor));
                let Some(decl) = decl else {
                    return LogicalValDep::opaque();
                };
                let Some(ext) = decl.view.extents.get(*axis) else {
                    return LogicalValDep::opaque();
                };
                if matches!(ext, SymExpr::Extent { tensor: t2, axis: a2 } if *t2 == *tensor && *a2 == *axis)
                {
                    // Self-referential extent on an external tensor parameter is
                    // an invocation-level kernel argument; on a local scratch it
                    // is ill-formed, so fail closed.
                    return if decl.role != crate::TensorRole::Scratch {
                        LogicalValDep::default()
                    } else {
                        LogicalValDep::opaque()
                    };
                }
                if !visited_extents.insert((*tensor, *axis)) {
                    return LogicalValDep::opaque();
                }
                let dep = self.eval_sym_expr_inner(ext, tensors, visited_extents);
                visited_extents.remove(&(*tensor, *axis));
                dep
            }
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                let mut dep = self.eval_sym_expr_inner(a, tensors, visited_extents);
                dep.join_assign(&self.eval_sym_expr_inner(b, tensors, visited_extents));
                dep
            }
        }
    }

    /// Evaluate the logical dependencies of a [`PureExpr`] against this map and
    /// `tensors`.
    pub fn eval_pure_expr(&self, expr: &PureExpr, tensors: &[TensorDecl]) -> LogicalValDep {
        match expr {
            PureExpr::Const(_) => LogicalValDep::default(),
            PureExpr::Axis(ax) => {
                let mut dep = LogicalValDep::default();
                dep.axes.insert(*ax);
                dep
            }
            PureExpr::Val(v) => self.val_dep_or_opaque(*v),
            PureExpr::Extent { tensor, axis } => self.eval_sym_expr(
                &SymExpr::Extent {
                    tensor: *tensor,
                    axis: *axis,
                },
                tensors,
            ),
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => self.eval_pure_expr(arg, tensors),
            PureExpr::Math { args, .. } => {
                let mut dep = LogicalValDep::default();
                for a in args {
                    dep.join_assign(&self.eval_pure_expr(a, tensors));
                }
                dep
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                let mut dep = self.eval_pure_expr(lhs, tensors);
                dep.join_assign(&self.eval_pure_expr(rhs, tensors));
                dep
            }
            PureExpr::Fma { a, b, c, .. } => {
                let mut dep = self.eval_pure_expr(a, tensors);
                dep.join_assign(&self.eval_pure_expr(b, tensors));
                dep.join_assign(&self.eval_pure_expr(c, tensors));
                dep
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                let mut dep = self.eval_pure_expr(cond, tensors);
                dep.join_assign(&self.eval_pure_expr(then_val, tensors));
                dep.join_assign(&self.eval_pure_expr(else_val, tensors));
                dep
            }
        }
    }

    fn eval_region_value(&self, rv: &RegionValue, tensors: &[TensorDecl]) -> LogicalValDep {
        match rv {
            RegionValue::Scalar(expr, _) => self.eval_pure_expr(expr, tensors),
            RegionValue::Tensor(tid) => self.eval_tensor_view_deps(*tid, tensors),
            RegionValue::Tuple(items) => {
                let mut dep = LogicalValDep::default();
                for item in items {
                    dep.join_assign(&self.eval_region_value(item, tensors));
                }
                dep
            }
        }
    }

    fn eval_tensor_view_deps(&self, tensor: TensorId, tensors: &[TensorDecl]) -> LogicalValDep {
        let decl = tensors
            .get(tensor.0 as usize)
            .filter(|t| t.id == tensor)
            .or_else(|| tensors.iter().find(|t| t.id == tensor));
        let Some(decl) = decl else {
            return LogicalValDep::opaque();
        };
        let mut dep = self.eval_sym_expr(&decl.view.byte_offset, tensors);
        for axis in 0..decl.view.extents.len() {
            dep.join_assign(&self.eval_sym_expr(
                &SymExpr::Extent { tensor, axis },
                tensors,
            ));
        }
        dep
    }
}

#[derive(Default)]
struct LogicalDepBuilder {
    map: LogicalDepMap,
    /// Thread-private local scratches declared inside enclosing parallel loops.
    par_local_scratches: HashMap<TensorId, BTreeSet<AxisId>>,
    par_local_storages: HashMap<StorageId, BTreeSet<AxisId>>,
    /// Dependencies written into tensors/storages during the program walk.
    written_tensor_deps: HashMap<TensorId, LogicalValDep>,
    written_storage_deps: HashMap<StorageId, LogicalValDep>,
    changes: u64,
}

impl LogicalDepBuilder {
    fn tensor_storage(tensor: TensorId, tensors: &[TensorDecl]) -> Option<StorageId> {
        tensors
            .get(tensor.0 as usize)
            .filter(|t| t.id == tensor)
            .or_else(|| tensors.iter().find(|t| t.id == tensor))
            .map(|decl| decl.view.storage)
    }

    fn record_val(&mut self, val: ValId, dep: LogicalValDep) -> bool {
        let grew = match self.map.vals.get_mut(&val) {
            Some(existing) => existing.join_assign(&dep),
            None => {
                self.map.vals.insert(val, dep);
                true
            }
        };
        if grew {
            self.changes += 1;
        }
        grew
    }

    fn record_tensor_write(
        &mut self,
        tensor: TensorId,
        tensors: &[TensorDecl],
        dep: LogicalValDep,
    ) {
        let grew_tensor = match self.written_tensor_deps.get_mut(&tensor) {
            Some(existing) => existing.join_assign(&dep),
            None => {
                self.written_tensor_deps.insert(tensor, dep.clone());
                true
            }
        };
        let mut grew_storage = false;
        if let Some(sid) = Self::tensor_storage(tensor, tensors) {
            grew_storage = match self.written_storage_deps.get_mut(&sid) {
                Some(existing) => existing.join_assign(&dep),
                None => {
                    self.written_storage_deps.insert(sid, dep);
                    true
                }
            };
        }
        if grew_tensor || grew_storage {
            self.changes += 1;
        }
    }

    fn lookup_tensor_write_dep(
        &self,
        tensor: TensorId,
        tensors: &[TensorDecl],
        active_axes: &BTreeSet<AxisId>,
        active_par_axes: &BTreeSet<AxisId>,
    ) -> LogicalValDep {
        let mut out = LogicalValDep::default();
        let storage = Self::tensor_storage(tensor, tensors);
        let mut is_par_local = false;
        if let Some(par_axes) = self.par_local_scratches.get(&tensor) {
            out.axes.extend(par_axes.iter().copied());
            is_par_local = true;
        }
        if let Some(sid) = storage {
            if let Some(par_axes) = self.par_local_storages.get(&sid) {
                out.axes.extend(par_axes.iter().copied());
                is_par_local = true;
            }
        }
        for wdep in [
            self.written_tensor_deps.get(&tensor),
            storage.and_then(|sid| self.written_storage_deps.get(&sid)),
        ]
        .into_iter()
        .flatten()
        {
            for &ax in &wdep.axes {
                if active_axes.contains(&ax) {
                    out.axes.insert(ax);
                }
            }
            if wdep.opaque_divergent && (!active_par_axes.is_empty() || is_par_local) {
                out.opaque_divergent = true;
            }
        }
        out
    }

    fn eval_region_value_with_writes(
        &self,
        rv: &RegionValue,
        tensors: &[TensorDecl],
        active_axes: &BTreeSet<AxisId>,
        active_par_axes: &BTreeSet<AxisId>,
    ) -> LogicalValDep {
        match rv {
            RegionValue::Scalar(expr, _) => self.map.eval_pure_expr(expr, tensors),
            RegionValue::Tensor(tid) => {
                let mut dep = self.map.eval_tensor_view_deps(*tid, tensors);
                dep.join_assign(&self.lookup_tensor_write_dep(
                    *tid,
                    tensors,
                    active_axes,
                    active_par_axes,
                ));
                dep
            }
            RegionValue::Tuple(items) => {
                let mut dep = LogicalValDep::default();
                for item in items {
                    dep.join_assign(&self.eval_region_value_with_writes(
                        item,
                        tensors,
                        active_axes,
                        active_par_axes,
                    ));
                }
                dep
            }
        }
    }

    fn walk_block(
        &mut self,
        block: &Block,
        tensors: &[TensorDecl],
        ctrl: &LogicalValDep,
        active_axes: &BTreeSet<AxisId>,
        active_par_axes: &BTreeSet<AxisId>,
    ) {
        if !active_par_axes.is_empty() {
            for &tid in &block.local_scratches {
                let entry = self.par_local_scratches.entry(tid).or_default();
                let before_len = entry.len();
                entry.extend(active_par_axes.iter().copied());
                if entry.len() != before_len {
                    self.changes += 1;
                }
                if let Some(sid) = Self::tensor_storage(tid, tensors) {
                    let s_entry = self.par_local_storages.entry(sid).or_default();
                    let s_before_len = s_entry.len();
                    s_entry.extend(active_par_axes.iter().copied());
                    if s_entry.len() != s_before_len {
                        self.changes += 1;
                    }
                }
            }
        }
        for p in &block.params {
            if let RegionParam::Scalar(val, _) = p {
                self.record_val(*val, ctrl.clone());
            }
        }
        for (_, stmt) in &block.stmts {
            self.walk_stmt(stmt, tensors, ctrl, active_axes, active_par_axes);
        }
    }

    fn walk_stmt(
        &mut self,
        stmt: &Stmt,
        tensors: &[TensorDecl],
        ctrl: &LogicalValDep,
        active_axes: &BTreeSet<AxisId>,
        active_par_axes: &BTreeSet<AxisId>,
    ) {
        let in_parallel = !active_par_axes.is_empty();
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                let mut dep = self.map.eval_pure_expr(expr, tensors);
                dep.join_assign(ctrl);
                self.record_val(*dst, dep);
            }
            Stmt::DivRem { dst, lhs, rhs, .. } => {
                let mut dep = self.map.eval_pure_expr(lhs, tensors);
                dep.join_assign(&self.map.eval_pure_expr(rhs, tensors));
                dep.join_assign(ctrl);
                dep.non_rematerializable = true;
                self.record_val(*dst, dep);
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                ..
            } => {
                let mut dep = ctrl.clone();
                dep.join_assign(&self.map.eval_tensor_view_deps(*tensor, tensors));
                dep.join_assign(&self.lookup_tensor_write_dep(
                    *tensor,
                    tensors,
                    active_axes,
                    active_par_axes,
                ));
                for idx in indices {
                    dep.join_assign(&self.map.eval_pure_expr(idx, tensors));
                }
                dep.non_rematerializable = true;
                self.record_val(*dst, dep);
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                let mut wdep = ctrl.clone();
                wdep.join_assign(&self.map.eval_pure_expr(value, tensors));
                for idx in indices {
                    wdep.join_assign(&self.map.eval_pure_expr(idx, tensors));
                }
                self.record_tensor_write(*tensor, tensors, wdep);
            }
            Stmt::Repack {
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                let mut wdep = ctrl.clone();
                wdep.join_assign(&self.map.eval_tensor_view_deps(*src, tensors));
                wdep.join_assign(&self.lookup_tensor_write_dep(
                    *src,
                    tensors,
                    active_axes,
                    active_par_axes,
                ));
                for idx in src_batch_indices {
                    wdep.join_assign(&self.map.eval_pure_expr(idx, tensors));
                }
                if let Some(off) = src_byte_offset {
                    wdep.join_assign(&self.map.eval_pure_expr(off, tensors));
                }
                for idx in dst_batch_indices {
                    wdep.join_assign(&self.map.eval_pure_expr(idx, tensors));
                }
                if let Some(ru) = row_unit {
                    wdep.join_assign(&self.map.eval_pure_expr(ru, tensors));
                }
                wdep.join_assign(&self.map.eval_pure_expr(k_unit, tensors));
                self.record_tensor_write(*dst, tensors, wdep);
            }
            Stmt::Atomic {
                dst_val,
                tensor,
                indices,
                args,
                ..
            } => {
                let mut dep = ctrl.clone();
                dep.join_assign(&self.map.eval_tensor_view_deps(*tensor, tensors));
                dep.join_assign(&self.lookup_tensor_write_dep(
                    *tensor,
                    tensors,
                    active_axes,
                    active_par_axes,
                ));
                for idx in indices {
                    dep.join_assign(&self.map.eval_pure_expr(idx, tensors));
                }
                for arg in args {
                    dep.join_assign(&self.map.eval_pure_expr(arg, tensors));
                }
                // Only an atomic executed inside a parallel loop can produce
                // lane-divergent results across concurrent threads; a top-level
                // sequential atomic (e.g. `await_slot` in a `ControlOrScalar`
                // stage) executes on a single invocation-wide thread and yields
                // an Invocation-scoped (non-rematerializable) scalar.
                if in_parallel {
                    dep.opaque_divergent = true;
                }
                dep.non_rematerializable = true;
                self.record_val(*dst_val, dep.clone());
                self.record_tensor_write(*tensor, tensors, dep);
            }
            Stmt::For {
                axis,
                parallel,
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                // A statically unit-or-empty-trip loop (`e - s <= step` with constant
                // bounds) takes at most one constant value (`s`) across the entire
                // invocation, so its axis carries zero parallel variance.
                let unit_or_empty_const_trip = matches!(
                    (start.simplify(), end.simplify(), step.simplify()),
                    (SymExpr::Const(s), SymExpr::Const(e), SymExpr::Const(st))
                        if st > 0 && e.saturating_sub(s) <= st
                );
                let mut body_active_axes = active_axes.clone();
                body_active_axes.insert(*axis);
                let mut body_active_par_axes = active_par_axes.clone();
                if *parallel && !unit_or_empty_const_trip {
                    self.map.parallel_axes.insert(*axis);
                    body_active_par_axes.insert(*axis);
                }
                let mut loop_ctrl = ctrl.clone();
                loop_ctrl.join_assign(&self.map.eval_sym_expr(start, tensors));
                loop_ctrl.join_assign(&self.map.eval_sym_expr(end, tensors));
                loop_ctrl.join_assign(&self.map.eval_sym_expr(step, tensors));

                for (val, _, init, _) in carries {
                    let mut dep = loop_ctrl.clone();
                    dep.join_assign(&self.map.eval_pure_expr(init, tensors));
                    if *parallel {
                        dep.axes.insert(*axis);
                    }
                    dep.non_rematerializable = true;
                    self.record_val(*val, dep);
                }

                // Fixed-point iteration over loop body + carry back-edges +
                // written local scratches so dependencies propagate transitively.
                loop {
                    let before = self.changes;
                    self.walk_block(
                        body,
                        tensors,
                        &loop_ctrl,
                        &body_active_axes,
                        &body_active_par_axes,
                    );
                    for (val, _, _, next) in carries {
                        let mut step_dep = self.map.eval_pure_expr(next, tensors);
                        step_dep.non_rematerializable = true;
                        self.record_val(*val, step_dep);
                    }
                    for ((val, _, _, _), yield_rv) in carries.iter().zip(body.yields.iter()) {
                        let mut step_dep = self.map.eval_region_value(yield_rv, tensors);
                        step_dep.non_rematerializable = true;
                        self.record_val(*val, step_dep);
                    }
                    if self.changes == before {
                        break;
                    }
                }
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                for (val, _, init, _) in carries {
                    let mut dep = ctrl.clone();
                    dep.join_assign(&self.map.eval_pure_expr(init, tensors));
                    dep.non_rematerializable = true;
                    self.record_val(*val, dep);
                }
                loop {
                    let before = self.changes;
                    self.walk_block(cond_block, tensors, ctrl, active_axes, active_par_axes);
                    let mut while_ctrl = ctrl.clone();
                    while_ctrl.join_assign(&self.map.eval_pure_expr(cond, tensors));
                    for (val, _, _, _) in carries {
                        let mut c_dep = while_ctrl.clone();
                        c_dep.non_rematerializable = true;
                        self.record_val(*val, c_dep);
                    }
                    self.walk_block(body, tensors, &while_ctrl, active_axes, active_par_axes);
                    for (val, _, _, next) in carries {
                        let mut step_dep = self.map.eval_pure_expr(next, tensors);
                        step_dep.non_rematerializable = true;
                        self.record_val(*val, step_dep);
                    }
                    for ((val, _, _, _), yield_rv) in carries.iter().zip(body.yields.iter()) {
                        let mut step_dep = self.map.eval_region_value(yield_rv, tensors);
                        step_dep.non_rematerializable = true;
                        self.record_val(*val, step_dep);
                    }
                    if self.changes == before {
                        break;
                    }
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let mut branch_ctrl = ctrl.clone();
                branch_ctrl.join_assign(&self.map.eval_pure_expr(cond, tensors));
                self.walk_block(then_block, tensors, &branch_ctrl, active_axes, active_par_axes);
                self.walk_block(else_block, tensors, &branch_ctrl, active_axes, active_par_axes);
                for (param, then_rv, else_rv) in joins {
                    match param {
                        RegionParam::Scalar(val, _) => {
                            let mut dep = branch_ctrl.clone();
                            dep.join_assign(&self.map.eval_region_value(then_rv, tensors));
                            dep.join_assign(&self.map.eval_region_value(else_rv, tensors));
                            dep.non_rematerializable = true;
                            self.record_val(*val, dep);
                        }
                        RegionParam::Tensor(dst) => {
                            let mut wdep = branch_ctrl.clone();
                            wdep.join_assign(&self.eval_region_value_with_writes(
                                then_rv,
                                tensors,
                                active_axes,
                                active_par_axes,
                            ));
                            wdep.join_assign(&self.eval_region_value_with_writes(
                                else_rv,
                                tensors,
                                active_axes,
                                active_par_axes,
                            ));
                            self.record_tensor_write(*dst, tensors, wdep);
                        }
                    }
                }
            }
            Stmt::Check { .. } | Stmt::Return { .. } => {}
        }
    }
}

/// Single-owner immutable analysis tied to `&'a LoopProgram`.
///
/// Any mutation to `LoopProgram` is rejected by the borrow checker while a
/// `ProgramAnalysis<'a>` is live, preventing stale alias/effect/scope caches.
pub struct ProgramAnalysis<'a> {
    program: &'a LoopProgram,
    alias: AliasTable,
    scope_tree: ScopeTree,
    body_accesses: AccessSummary,
    escaping_tensors: HashSet<TensorId>,
    scope_to_scratches: HashMap<ControlScopeId, Vec<TensorId>>,
    scratch_to_scope: HashMap<TensorId, ControlScopeId>,
    range_env: RangeEnv,
    logical_deps: LogicalDepMap,
}

impl<'a> ProgramAnalysis<'a> {
    /// Analyze `program` once, building the alias table, lexical scope tree,
    /// whole-body access/effect summary, escaping tensor set, and lexical
    /// scratch index.
    pub fn new(program: &'a LoopProgram) -> Self {
        Self::new_with_bounds(program, SymBoundsMap::new())
    }

    /// Analyze `program` with domain-proven symbolic integer bounds (e.g. from
    /// `entry.domain()` `where` clauses) so provably in-range shifts and
    /// positive divisors are not spuriously marked [`EffectMask::MAY_FAIL`].
    pub fn new_with_bounds(program: &'a LoopProgram, sym_bounds: SymBoundsMap) -> Self {
        let alias = AliasTable::from_program(program);
        let scope_tree = ScopeTree::build(&program.body);
        let mut collector = AccessEffectCollector::with_range_env(
            AccessDetail::Sites,
            program.body.scope,
            RangeEnv::from_program_and_bounds(program, sym_bounds),
        );
        collector.visit_block(&program.body);
        collector.record_escaping(&program.result);
        let mut scratch_collector = ScratchScopeCollector {
            scope_to_scratches: HashMap::new(),
            scratch_to_scope: HashMap::new(),
        };
        scratch_collector.visit_block(&program.body);
        let logical_deps = LogicalDepMap::from_program(program);
        Self {
            program,
            alias,
            scope_tree,
            body_accesses: collector.summary,
            escaping_tensors: collector.escaping_tensors,
            scope_to_scratches: scratch_collector.scope_to_scratches,
            scratch_to_scope: scratch_collector.scratch_to_scope,
            range_env: collector.range_env,
            logical_deps,
        }
    }

    pub fn program(&self) -> &'a LoopProgram {
        self.program
    }

    pub fn logical_deps(&self) -> &LogicalDepMap {
        &self.logical_deps
    }

    pub fn alias_table(&self) -> &AliasTable {
        &self.alias
    }

    pub fn scope_tree(&self) -> &ScopeTree {
        &self.scope_tree
    }

    pub fn body_accesses(&self) -> &AccessSummary {
        &self.body_accesses
    }

    pub fn body_effects(&self) -> EffectMask {
        self.body_accesses.effects
    }

    /// All tensors escaping via `program.result`, `Stmt::Return`, or any `Block::yields`.
    pub fn escaping_tensors(&self) -> &HashSet<TensorId> {
        &self.escaping_tensors
    }

    /// Returns `true` if `tensor` escapes via `program.result`, `Stmt::Return`,
    /// or any `Block::yields`.
    pub fn tensor_escapes(&self, tensor: TensorId) -> bool {
        self.escaping_tensors.contains(&tensor)
    }

    pub fn may_alias(&self, t1: TensorId, t2: TensorId) -> bool {
        self.alias.may_alias(t1, t2)
    }

    pub fn any_may_alias(&self, tensor: TensorId, others: &HashSet<TensorId>) -> bool {
        self.alias.any_may_alias(tensor, others)
    }

    pub fn has_distinct_alias(&self, tensor: TensorId) -> bool {
        self.alias.has_distinct_alias(tensor)
    }

    /// Returns `true` iff `sym` is statically proven strictly positive (`>= 1`)
    /// from constants and domain-proven `where` bounds.
    pub fn sym_is_positive(&self, sym: &SymExpr) -> bool {
        self.range_env
            .eval_sym_range(sym)
            .is_some_and(|r| r.lo >= 1)
    }

    /// Scratch tensors lexically declared in `scope` (populated from
    /// [`Block::local_scratches`]).
    pub fn local_scratches_in(&self, scope: ControlScopeId) -> &[TensorId] {
        self.scope_to_scratches
            .get(&scope)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Lexical declaration scope of `tensor`, if recorded in any
    /// [`Block::local_scratches`].
    pub fn scratch_decl_scope(&self, tensor: TensorId) -> Option<ControlScopeId> {
        self.scratch_to_scope.get(&tensor).copied()
    }

    /// Collect accesses and effects for any sub-block of this program.
    pub fn block_accesses(&self, block: &Block) -> AccessSummary {
        let mut collector = AccessEffectCollector::with_range_env(
            AccessDetail::Sites, block.scope, self.range_env.clone(),
        );
        collector.visit_block(block);
        collector.summary
    }

    /// Collect accesses and effects for any statement of this program.
    pub fn stmt_accesses(&self, id: StmtId, stmt: &Stmt) -> AccessSummary {
        self.stmt_accesses_in(id, stmt, self.program.body.scope)
    }

    /// Collect accesses and effects for `stmt` executing inside `scope`.
    pub fn stmt_accesses_in(
        &self,
        id: StmtId,
        stmt: &Stmt,
        scope: ControlScopeId,
    ) -> AccessSummary {
        let mut collector = AccessEffectCollector::with_range_env(
            AccessDetail::Sites, scope, self.range_env.clone(),
        );
        collector.visit_stmt(id, stmt);
        collector.summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        PhysicalView, PrecisionContract, RegionValue, StorageAccess, TensorRole, ValId, WorkDomainId,
    };
    use seismic_lang::registry;

    fn dummy_decl(id: u32, storage: u32, role: TensorRole) -> TensorDecl {
        TensorDecl {
            id: TensorId(id),
            view: PhysicalView {
                storage: StorageId(storage),
                repr: registry::dense(DType::F32),
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role,
        }
    }

    #[test]
    fn alias_table_tracks_storage_sharing_and_is_conservative_for_unknown() {
        let tensors = vec![
            dummy_decl(0, 10, TensorRole::InOut),
            dummy_decl(1, 10, TensorRole::InOut),
            dummy_decl(2, 20, TensorRole::Output),
        ];
        let alias = AliasTable::from_tensors(&tensors);

        assert!(alias.may_alias(TensorId(0), TensorId(1)));
        assert!(alias.may_alias(TensorId(1), TensorId(0)));
        assert!(!alias.may_alias(TensorId(0), TensorId(2)));
        assert!(!alias.may_alias(TensorId(1), TensorId(2)));
        // Unknown tensor is conservatively treated as aliasing everything.
        assert!(alias.may_alias(TensorId(0), TensorId(99)));
        assert!(alias.may_alias(TensorId(99), TensorId(2)));

        assert_eq!(alias.storages_for_tensor(TensorId(0)), vec![StorageId(10)]);
        assert_eq!(
            alias.tensors_for_storage(StorageId(10)),
            &[TensorId(0), TensorId(1)]
        );
        assert_eq!(alias.tensors_for_storage(StorageId(20)), &[TensorId(2)]);
        assert!(alias.has_distinct_alias(TensorId(0)));
        assert!(!alias.has_distinct_alias(TensorId(2)));
    }

    #[test]
    fn effect_mask_tracks_may_fail_and_atomic_orderings() {
        let check = Stmt::Check {
            cond: PureExpr::Const(ReferenceScalar::Bool(true)),
            code: 1,
        };
        assert!(stmt_effect_mask(&check).contains(EffectMask::MAY_FAIL));

        let dyn_div = Stmt::DivRem {
            dst: ValId(1),
            is_rem: false,
            lhs: PureExpr::Const(ReferenceScalar::I32(10)),
            rhs: PureExpr::Val(ValId(0)),
            dtype: DType::I32,
        };
        assert!(stmt_effect_mask(&dyn_div).contains(EffectMask::MAY_FAIL));

        let zero_div = Stmt::DivRem {
            dst: ValId(2),
            is_rem: true,
            lhs: PureExpr::Val(ValId(0)),
            rhs: PureExpr::Const(ReferenceScalar::I32(0)),
            dtype: DType::I32,
        };
        assert!(stmt_effect_mask(&zero_div).contains(EffectMask::MAY_FAIL));

        let neg_one_div = Stmt::DivRem {
            dst: ValId(3),
            is_rem: false,
            lhs: PureExpr::Val(ValId(0)),
            rhs: PureExpr::Const(ReferenceScalar::I32(-1)),
            dtype: DType::I32,
        };
        assert!(stmt_effect_mask(&neg_one_div).contains(EffectMask::MAY_FAIL));

        let const_div = Stmt::DivRem {
            dst: ValId(4),
            is_rem: false,
            lhs: PureExpr::Val(ValId(0)),
            rhs: PureExpr::Const(ReferenceScalar::I32(4)),
            dtype: DType::I32,
        };
        assert!(!stmt_effect_mask(&const_div).contains(EffectMask::MAY_FAIL));

        let float_div = Stmt::DivRem {
            dst: ValId(5),
            is_rem: false,
            lhs: PureExpr::Val(ValId(0)),
            rhs: PureExpr::Val(ValId(1)),
            dtype: DType::F32,
        };
        assert!(!stmt_effect_mask(&float_div).contains(EffectMask::MAY_FAIL));

        let acq = Stmt::Atomic {
            scope_id: ControlScopeId(0),
            dst_val: ValId(6),
            op: AtomicOp::LoadAcquireU64,
            tensor: TensorId(0),
            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
            args: vec![],
            ordering: MemoryOrdering::Acquire,
            scope: crate::SyncScope::System,
            dtype: DType::U64,
            slot_view: None,
        };
        let acq_mask = stmt_effect_mask(&acq);
        assert!(acq_mask.contains(EffectMask::READ | EffectMask::ATOMIC | EffectMask::ATOMIC_ACQ));
        assert!(!acq_mask.contains(EffectMask::ATOMIC_REL));
        assert!(!acq_mask.contains(EffectMask::WRITE));

        let rel = Stmt::Atomic {
            scope_id: ControlScopeId(0),
            dst_val: ValId(7),
            op: AtomicOp::StoreReleaseU64,
            tensor: TensorId(0),
            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
            args: vec![PureExpr::Const(ReferenceScalar::U64(1))],
            ordering: MemoryOrdering::Release,
            scope: crate::SyncScope::System,
            dtype: DType::U64,
            slot_view: None,
        };
        let rel_mask = stmt_effect_mask(&rel);
        assert!(rel_mask.contains(EffectMask::WRITE | EffectMask::ATOMIC | EffectMask::ATOMIC_REL));
        assert!(!rel_mask.contains(EffectMask::ATOMIC_ACQ));

        let ret = Stmt::Return {
            value: RegionValue::Tensor(TensorId(0)),
        };
        assert!(stmt_effect_mask(&ret).contains(EffectMask::CONTROL_RETURN));
    }

    #[test]
    fn program_analysis_indexes_local_scratches_and_aliased_accesses() {
        let prog = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                dummy_decl(0, 10, TensorRole::InOut),
                dummy_decl(1, 10, TensorRole::InOut),
                dummy_decl(2, 20, TensorRole::Scratch),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: ValId(0),
                            tensor: TensorId(0),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(1),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Val(ValId(0)),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![TensorId(2)],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };

        let analysis = ProgramAnalysis::new(&prog);
        assert!(analysis.may_alias(TensorId(0), TensorId(1)));
        assert!(!analysis.may_alias(TensorId(0), TensorId(2)));
        assert!(analysis.body_accesses().writes_may_alias(TensorId(0), &analysis));
        assert!(analysis.body_accesses().reads_may_alias(TensorId(1), &analysis));
        assert_eq!(
            analysis.local_scratches_in(ControlScopeId(0)),
            &[TensorId(2)]
        );
        assert_eq!(
            analysis.scratch_decl_scope(TensorId(2)),
            Some(ControlScopeId(0))
        );
    }

    #[test]
    fn may_fail_tracks_checked_shifts_and_symbolic_divisors_in_unified_collector() {
        // Dynamic shift count -> MAY_FAIL
        let dyn_shl = Stmt::Let {
            dst: ValId(1),
            dtype: DType::U32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Shl,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                rhs: Box::new(PureExpr::Val(ValId(0))),
                dtype: DType::U32,
            },
        };
        assert!(stmt_effect_mask(&dyn_shl).contains(EffectMask::MAY_FAIL));

        // Out-of-range shift count (>= 32 for U32) -> MAY_FAIL
        let oob_shr = Stmt::Let {
            dst: ValId(2),
            dtype: DType::U32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Shr,
                lhs: Box::new(PureExpr::Val(ValId(0))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(32))),
                dtype: DType::U32,
            },
        };
        assert!(stmt_effect_mask(&oob_shr).contains(EffectMask::MAY_FAIL));

        // Negative shift count -> MAY_FAIL
        let neg_shl = Stmt::Let {
            dst: ValId(3),
            dtype: DType::I32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Shl,
                lhs: Box::new(PureExpr::Val(ValId(0))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(-1))),
                dtype: DType::I32,
            },
        };
        assert!(stmt_effect_mask(&neg_shl).contains(EffectMask::MAY_FAIL));

        // Valid constant shift in 0..32 -> NOT MAY_FAIL
        let ok_shl = Stmt::Let {
            dst: ValId(4),
            dtype: DType::U32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Shl,
                lhs: Box::new(PureExpr::Val(ValId(0))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(31))),
                dtype: DType::U32,
            },
        };
        assert!(!stmt_effect_mask(&ok_shl).contains(EffectMask::MAY_FAIL));

        // Symbolic For loop bound with non-provably-nonzero FloorDiv divisor -> MAY_FAIL
        let sym_div_for = Stmt::For {
            domain: WorkDomainId(0),
            axis: crate::AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::FloorDiv(
                Box::new(SymExpr::Const(64)),
                Box::new(SymExpr::Param(ValId(0))),
            ),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        assert!(stmt_effect_mask(&sym_div_for).contains(EffectMask::MAY_FAIL));

        // Symbolic For loop bound with constant positive CeilDiv divisor -> NOT MAY_FAIL
        let const_div_for = Stmt::For {
            domain: WorkDomainId(0),
            axis: crate::AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::CeilDiv(
                Box::new(SymExpr::Param(ValId(0))),
                Box::new(SymExpr::Const(16)),
            ),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        assert!(!stmt_effect_mask(&const_div_for).contains(EffectMask::MAY_FAIL));
    }

    #[test]
    fn slab_aliasing_is_conservative_and_unified_with_program_analysis() {
        let mut slab_a = dummy_decl(0, 100, TensorRole::InOut);
        slab_a.view.slab = Some(crate::SlabBacking {
            table_storage: StorageId(200),
            page_bytes: SymExpr::Const(64),
            writable: true,
        });
        let mut slab_b = dummy_decl(1, 101, TensorRole::InOut);
        slab_b.view.slab = Some(crate::SlabBacking {
            table_storage: StorageId(201),
            page_bytes: SymExpr::Const(64),
            writable: true,
        });
        let scratch = dummy_decl(2, 300, TensorRole::Scratch);
        let prog = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![slab_a, slab_b, scratch],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                    },
                )],
                yields: vec![],
                local_scratches: vec![TensorId(2)],
            },
            result: RegionValue::Tensor(TensorId(0)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };
        let analysis = ProgramAnalysis::new(&prog);
        // Two distinct slab views may map to overlapping physical slab pages.
        assert!(analysis.may_alias(TensorId(0), TensorId(1)));
        assert!(analysis.has_distinct_alias(TensorId(0)));
        assert!(analysis.body_accesses().writes_may_alias(TensorId(1), &analysis));
        // Distinct-storage compiler scratch does not alias a slab view.
        assert!(!analysis.may_alias(TensorId(0), TensorId(2)));
        assert!(!analysis.body_accesses().writes_may_alias(TensorId(2), &analysis));
    }

    #[test]
    fn distinct_writable_slab_entry_params_are_disjoint_while_shared_table_aliases() {
        let mut slab_a = dummy_decl(0, 100, TensorRole::InOut);
        slab_a.view.slab = Some(crate::SlabBacking {
            table_storage: StorageId(200),
            page_bytes: SymExpr::Const(64),
            writable: true,
        });
        let mut slab_b = dummy_decl(1, 101, TensorRole::InOut);
        slab_b.view.slab = Some(crate::SlabBacking {
            table_storage: StorageId(201),
            page_bytes: SymExpr::Const(64),
            writable: true,
        });
        let mut slab_same_table = dummy_decl(2, 102, TensorRole::InOut);
        slab_same_table.view.slab = Some(crate::SlabBacking {
            table_storage: StorageId(200),
            page_bytes: SymExpr::Const(64),
            writable: true,
        });
        let mut slab_ro_1 = dummy_decl(3, 103, TensorRole::Input);
        slab_ro_1.view.slab = Some(crate::SlabBacking {
            table_storage: StorageId(203),
            page_bytes: SymExpr::Const(64),
            writable: false,
        });
        let mut slab_ro_2 = dummy_decl(4, 104, TensorRole::Input);
        slab_ro_2.view.slab = Some(crate::SlabBacking {
            table_storage: StorageId(204),
            page_bytes: SymExpr::Const(64),
            writable: false,
        });
        let prog = LoopProgram {
            source_hash: 0,
            params: vec![
                RegionParam::Tensor(TensorId(0)),
                RegionParam::Tensor(TensorId(1)),
                RegionParam::Tensor(TensorId(2)),
                RegionParam::Tensor(TensorId(3)),
                RegionParam::Tensor(TensorId(4)),
            ],
            tensors: vec![slab_a, slab_b, slab_same_table, slab_ro_1, slab_ro_2],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(0)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };
        let analysis = ProgramAnalysis::new(&prog);
        // Distinct writable slab entry parameters are disjoint by Seismic's AliasRule::Disjoint.
        assert!(!analysis.may_alias(TensorId(0), TensorId(1)));
        assert!(!analysis.may_alias(TensorId(0), TensorId(3)));
        // Shared slab page table still conservatively aliases.
        assert!(analysis.may_alias(TensorId(0), TensorId(2)));
        // Two read-only slab parameters may overlap (AliasRule::MayOverlap).
        assert!(analysis.may_alias(TensorId(3), TensorId(4)));
    }

    #[test]
    fn tracks_repack_src_byte_offset_atomic_sync_scope_and_tensor_escapes() {
        let repr = registry::dense(DType::F32);
        let prog = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                dummy_decl(0, 10, TensorRole::Input),
                dummy_decl(1, 20, TensorRole::Output),
                dummy_decl(2, 30, TensorRole::InOut),
                dummy_decl(3, 40, TensorRole::Output),
                dummy_decl(4, 50, TensorRole::Scratch),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Repack {
                            scope: ControlScopeId(0),
                            op: crate::RepackOp::Identity(repr),
                            src: TensorId(0),
                            dst: TensorId(1),
                            src_batch_indices: vec![],
                            src_byte_offset: Some(PureExpr::Const(ReferenceScalar::I32(0))),
                            dst_batch_indices: vec![],
                            row_unit: None,
                            k_unit: PureExpr::Const(ReferenceScalar::I32(0)),
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::Repack {
                            scope: ControlScopeId(0),
                            op: crate::RepackOp::Identity(repr),
                            src: TensorId(0),
                            dst: TensorId(1),
                            src_batch_indices: vec![],
                            src_byte_offset: Some(PureExpr::Const(ReferenceScalar::I32(16))),
                            dst_batch_indices: vec![],
                            row_unit: None,
                            k_unit: PureExpr::Const(ReferenceScalar::I32(0)),
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::Atomic {
                            scope_id: ControlScopeId(0),
                            dst_val: ValId(0),
                            op: AtomicOp::LoadAcquireU64,
                            tensor: TensorId(2),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            args: vec![],
                            ordering: MemoryOrdering::Acquire,
                            scope: SyncScope::Workgroup,
                            dtype: DType::U64,
                            slot_view: None,
                        },
                    ),
                    (
                        StmtId(3),
                        Stmt::Return {
                            value: RegionValue::Tuple(vec![RegionValue::Tensor(TensorId(1))]),
                        },
                    ),
                ],
                yields: vec![RegionValue::Tensor(TensorId(2))],
                local_scratches: vec![TensorId(4)],
            },
            result: RegionValue::Tensor(TensorId(3)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };

        assert_eq!(
            block_tensor_accesses(&prog.body),
            (vec![TensorId(0), TensorId(2)], vec![TensorId(1)]),
        );
        let analysis = ProgramAnalysis::new(&prog);
        let repack_reads: Vec<&TensorAccess> = analysis
            .body_accesses()
            .accesses
            .iter()
            .filter(|a| a.tensor == TensorId(0) && a.kind == AccessKind::Read)
            .collect();
        assert_eq!(repack_reads.len(), 2);
        assert_eq!(
            repack_reads[0].src_byte_offset,
            Some(PureExpr::Const(ReferenceScalar::I32(0)))
        );
        assert_eq!(
            repack_reads[1].src_byte_offset,
            Some(PureExpr::Const(ReferenceScalar::I32(16)))
        );
        assert_ne!(repack_reads[0], repack_reads[1]);

        let atomic_access = analysis
            .body_accesses()
            .accesses
            .iter()
            .find(|a| a.kind == AccessKind::AtomicRead)
            .expect("atomic access recorded");
        assert_eq!(atomic_access.sync_scope, Some(SyncScope::Workgroup));

        // Escapes from Stmt::Return (TensorId(1)), Block::yields (TensorId(2)),
        // and program.result (TensorId(3)), excluding local scratch TensorId(4).
        assert!(analysis.tensor_escapes(TensorId(1)));
        assert!(analysis.tensor_escapes(TensorId(2)));
        assert!(analysis.tensor_escapes(TensorId(3)));
        assert!(!analysis.tensor_escapes(TensorId(0)));
        assert!(!analysis.tensor_escapes(TensorId(4)));
    }

    #[test]
    fn if_tensor_join_with_empty_arms_records_reads_and_writes() {
        let if_stmt = Stmt::If {
            cond: PureExpr::Const(ReferenceScalar::Bool(true)),
            then_block: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            else_block: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            joins: vec![(
                RegionParam::Tensor(TensorId(2)),
                RegionValue::Tensor(TensorId(0)),
                RegionValue::Tuple(vec![RegionValue::Tensor(TensorId(1))]),
            )],
        };

        let mask = stmt_effect_mask(&if_stmt);
        assert!(
            mask.contains(EffectMask::READ | EffectMask::WRITE),
            "mwaamp: Stmt::If tensor join with empty arms must report READ | WRITE"
        );

        let prog = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                dummy_decl(0, 10, TensorRole::Input),
                dummy_decl(1, 20, TensorRole::Input),
                dummy_decl(2, 30, TensorRole::Output),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(StmtId(0), if_stmt)],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };
        assert_eq!(
            block_tensor_accesses(&prog.body),
            (vec![TensorId(0), TensorId(1)], vec![TensorId(2)]),
        );
        let analysis = ProgramAnalysis::new(&prog);
        let body = analysis.body_accesses();
        assert!(body.effects.contains(EffectMask::READ | EffectMask::WRITE));
        assert!(body.read_tensors.contains(&TensorId(0)));
        assert!(body.read_tensors.contains(&TensorId(1)));
        assert!(body.write_tensors.contains(&TensorId(2)));
    }

    #[test]
    fn u64_wraparound_divrem_marks_may_fail() {
        // `((u64(i64::MAX) + 1) * 2)` wraps to `0` in U64 arithmetic; range analysis
        // must NOT fold it through `SymExpr` (which uses saturating `i64`) and must
        // conservatively mark `Stmt::DivRem` as `MAY_FAIL`.
        let wrap_rhs = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(i64::MAX as u64))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1))),
                dtype: DType::U64,
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(2))),
            dtype: DType::U64,
        };
        let div_stmt = Stmt::DivRem {
            dst: ValId(0),
            is_rem: false,
            lhs: PureExpr::Const(ReferenceScalar::U64(1)),
            rhs: wrap_rhs,
            dtype: DType::U64,
        };
        assert!(
            stmt_effect_mask(&div_stmt).contains(EffectMask::MAY_FAIL),
            "madhg2 #4a: U64 wraparound ((i64::MAX + 1) * 2) == 0 must set MAY_FAIL"
        );
    }

    #[test]
    fn one_trip_axis_above_i32_max_divrem_marks_may_fail() {
        // One-trip axis `a in 2^32 .. 2^32 + 1`: `interp.rs` evaluates `PureExpr::Axis(a)`
        // as `val as i32` == 0, so `1_i32 / Axis(a)` traps at runtime and MUST set `MAY_FAIL`.
        let loop_stmt = Stmt::For {
            domain: WorkDomainId(1),
            axis: AxisId(0),
            start: SymExpr::Const(1i64 << 32),
            end: SymExpr::Const((1i64 << 32) + 1),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::DivRem {
                        dst: ValId(0),
                        is_rem: false,
                        lhs: PureExpr::Const(ReferenceScalar::I32(1)),
                        rhs: PureExpr::Axis(AxisId(0)),
                        dtype: DType::I32,
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        assert!(
            stmt_effect_mask(&loop_stmt).contains(EffectMask::MAY_FAIL),
            "madhg2 #4b: 1_i32 / Axis(2^32) truncates to 0 in i32 and must set MAY_FAIL"
        );
    }

    #[test]
    fn s3_logical_dep_map_tracks_control_carries_and_unseen_fail_closed() {
        let uniform_param = ValId(0);
        let cond_val = ValId(1);
        let then_let = ValId(2);
        let carry_val = ValId(3);
        let step_val = ValId(4);
        let unseen_val = ValId(77);

        let prog = LoopProgram {
            source_hash: 0x53_0002,
            params: vec![RegionParam::Scalar(uniform_param, DType::I32)],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(16),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![
                                (
                                    StmtId(2),
                                    Stmt::Let {
                                        dst: cond_val,
                                        dtype: DType::Bool,
                                        expr: PureExpr::Binary {
                                            op: PureBinaryOp::Lt,
                                            lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(8))),
                                            dtype: DType::Bool,
                                        },
                                    },
                                ),
                                (
                                    StmtId(3),
                                    Stmt::If {
                                        cond: PureExpr::Val(cond_val),
                                        then_block: Block {
                                            scope: ControlScopeId(2),
                                            domain: WorkDomainId(1),
                                            params: vec![],
                                            stmts: vec![(
                                                StmtId(4),
                                                Stmt::Let {
                                                    dst: then_let,
                                                    dtype: DType::I32,
                                                    expr: PureExpr::Val(uniform_param),
                                                },
                                            )],
                                            yields: vec![],
                                            local_scratches: vec![],
                                        },
                                        else_block: Block {
                                            scope: ControlScopeId(3),
                                            domain: WorkDomainId(1),
                                            params: vec![],
                                            stmts: vec![],
                                            yields: vec![],
                                            local_scratches: vec![],
                                        },
                                        joins: vec![],
                                    },
                                ),
                                (
                                    StmtId(5),
                                    Stmt::For {
                                        domain: WorkDomainId(2),
                                        axis: AxisId(1),
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(4),
                                        step: SymExpr::Const(1),
                                        parallel: false,
                                        carries: vec![(
                                            carry_val,
                                            DType::I32,
                                            PureExpr::Const(ReferenceScalar::I32(0)),
                                            PureExpr::Val(step_val),
                                        )],
                                        body: Block {
                                            scope: ControlScopeId(4),
                                            domain: WorkDomainId(2),
                                            params: vec![],
                                            stmts: vec![(
                                                StmtId(6),
                                                Stmt::Let {
                                                    dst: step_val,
                                                    dtype: DType::I32,
                                                    expr: PureExpr::Binary {
                                                        op: PureBinaryOp::Add,
                                                        lhs: Box::new(PureExpr::Val(carry_val)),
                                                        rhs: Box::new(PureExpr::Axis(AxisId(0))),
                                                        dtype: DType::I32,
                                                    },
                                                },
                                            )],
                                            yields: vec![RegionValue::Scalar(
                                                PureExpr::Val(step_val),
                                                DType::I32,
                                            )],
                                            local_scratches: vec![],
                                        },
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
            result: RegionValue::Scalar(PureExpr::Val(uniform_param), DType::I32),
            use_edges: vec![],
            precision: crate::PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };

        let deps = LogicalDepMap::from_program(&prog);
        assert!(deps.val_dep_or_opaque(uniform_param).is_rematerializable_invariant());
        // Control dependency: `then_let` inside `if Axis(0) < 8` depends on `Axis(0)`.
        assert!(
            deps.val_dep_or_opaque(then_let).axes.contains(&AxisId(0)),
            "control dependency from enclosing If condition must propagate onto then_let"
        );
        // Fixed-point loop carry: `carry_val` picks up `Axis(0)` from its back-edge yield.
        assert!(
            deps.val_dep_or_opaque(carry_val).axes.contains(&AxisId(0)),
            "loop-carry back-edge dependency must propagate onto carry_val"
        );
        // Unseen ValId fails closed (opaque_divergent = true).
        assert!(
            deps.val_dep_or_opaque(unseen_val).opaque_divergent,
            "unseen ValId must fail closed to opaque_divergent"
        );
    }

    #[test]
    fn logical_dep_map_atomic_scope_distinguishes_sequential_vs_parallel() {
        let seq_atomic_val = ValId(0);
        let par_atomic_val = ValId(1);
        let slot_tensor = TensorId(0);
        let prog = LoopProgram {
            source_hash: 0x53_0003,
            params: vec![RegionParam::Tensor(slot_tensor)],
            tensors: vec![dummy_decl(0, 0, TensorRole::InOut)],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Atomic {
                            scope_id: ControlScopeId(0),
                            dst_val: seq_atomic_val,
                            op: AtomicOp::AwaitSlot,
                            tensor: slot_tensor,
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            args: vec![PureExpr::Const(ReferenceScalar::U64(1))],
                            ordering: MemoryOrdering::Acquire,
                            scope: crate::SyncScope::System,
                            dtype: DType::Bool,
                            slot_view: None,
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::For {
                            axis: AxisId(0),
                            domain: WorkDomainId(1),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(8),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![(
                                    StmtId(2),
                                    Stmt::Atomic {
                                        scope_id: ControlScopeId(1),
                                        dst_val: par_atomic_val,
                                        op: AtomicOp::Add,
                                        tensor: slot_tensor,
                                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                        args: vec![PureExpr::Const(ReferenceScalar::I32(1))],
                                        ordering: MemoryOrdering::Relaxed,
                                        scope: crate::SyncScope::Device,
                                        dtype: DType::I32,
                                        slot_view: None,
                                    },
                                )],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Scalar(PureExpr::Val(seq_atomic_val), DType::Bool),
            use_edges: vec![],
            precision: crate::PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };

        let deps = LogicalDepMap::from_program(&prog);
        let seq_dep = deps.val_dep_or_opaque(seq_atomic_val);
        assert!(
            !seq_dep.opaque_divergent && seq_dep.is_invocation_invariant(),
            "top-level sequential Stmt::Atomic must be Invocation-invariant (got {seq_dep:?})"
        );
        assert!(
            seq_dep.non_rematerializable,
            "top-level sequential Stmt::Atomic must remain non-rematerializable"
        );
        let par_dep = deps.val_dep_or_opaque(par_atomic_val);
        assert!(
            par_dep.opaque_divergent && par_dep.non_rematerializable,
            "Stmt::Atomic inside a parallel loop must remain opaque_divergent (got {par_dep:?})"
        );
    }

    #[test]
    fn logical_dep_map_par_local_scratch_load_inherits_enclosing_parallel_axis() {
        let scratch = TensorId(0);
        let loaded = ValId(0);
        let prog = LoopProgram {
            source_hash: 0x53_0004,
            params: vec![],
            tensors: vec![dummy_decl(0, 10, TensorRole::Scratch)],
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
                        end: SymExpr::Const(16),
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
                                        tensor: scratch,
                                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                        value: PureExpr::Axis(AxisId(0)),
                                    },
                                ),
                                (
                                    StmtId(2),
                                    Stmt::Load {
                                        scope: ControlScopeId(1),
                                        dst: loaded,
                                        tensor: scratch,
                                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                        dtype: DType::I32,
                                        component: None,
                                    },
                                ),
                            ],
                            yields: vec![],
                            local_scratches: vec![scratch],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
            use_edges: vec![],
            precision: crate::PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };
        let deps = LogicalDepMap::from_program(&prog);
        let load_dep = deps.val_dep_or_opaque(loaded);
        assert!(
            load_dep.axes.contains(&AxisId(0)),
            "Load from par-local scratch at constant index 0 must inherit enclosing parallel axis (got {load_dep:?})"
        );
    }
}
