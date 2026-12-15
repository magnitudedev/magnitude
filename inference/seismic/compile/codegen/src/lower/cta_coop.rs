use std::collections::{HashMap, HashSet};

use seismic_lang::syntax::ast::UnaryOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, Stmt, SymExpr,
    TensorId, ValId,
};
use seismic_schedule::ReductionOrder;

use crate::{SimtBuilder, SimtCmp};

use super::*;

/// Explicit floating-point / rounding profile binding both fold reassociation
/// legality and outward-rounded binary32 interval pruning certificates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FoldMathProfile {
    /// Whether floating-point reassociation (`AssociativeTree` / `Standard`)
    /// is admitted by the schedule contract.
    pub reduction_order: ReductionOrder,
    /// Whether target hardware may flush binary32 subnormals to zero (FTZ/DAZ).
    /// When `true`, outward-rounded interval endpoints widen subnormals to `0.0`.
    pub ftz_subnormals: bool,
}

impl FoldMathProfile {
    pub(super) const fn from_reduction_order(reduction_order: ReductionOrder) -> Self {
        Self {
            reduction_order,
            // Conservative across CUDA/Metal/Vulkan/CPU targets where FTZ/DAZ may be active.
            ftz_subnormals: true,
        }
    }

    pub(super) const fn allows_float_reassociation(self) -> bool {
        self.reduction_order.allows_float_reassociation()
    }

    /// Maximum outward ULP error of `PureMathOp::Log` under this math profile:
    /// `Exact`: 1 ULP; `Standard` (`AssociativeTree`): 4 ULPs covering SPIR-V
    /// GLSL.std.450 `Log`, MSL `log`, and PTX `lg2.approx * LN_2`.
    pub(super) const fn log_max_ulps(self) -> u32 {
        if self.allows_float_reassociation() {
            4
        } else {
            1
        }
    }

    #[inline]
    pub(super) fn widen_ftz(self, lo: f32, hi: f32) -> (f32, f32) {
        if !self.ftz_subnormals {
            return (lo, hi);
        }
        let lo = if lo > 0.0 && lo < f32::MIN_POSITIVE {
            0.0
        } else {
            lo
        };
        let hi = if hi < 0.0 && hi > -f32::MIN_POSITIVE {
            0.0
        } else {
            hi
        };
        (lo, hi)
    }
}

/// Semantic combine operator for an admitted ordered fold law.
///
/// Covers scalar reductions (`Sum`, `Max`, `Min`, `BitOrI32`, `BoolAnyI32`),
/// coupled atomic `(val, idx)` pairs (`ArgMaxPairF32I32`, `FirstMatchPairI32`),
/// and is structured to extend directly to tuple states such as online-attention
/// `(m, l, o)` and segmented recurrences via the same [`AdmittedFoldLaw`] interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FoldCombineLaw {
    Sum(DType),
    Max(DType),
    Min(DType),
    BitOrI32,
    /// Boolean disjunction over strict `{0, 1}` domain in `I32`.
    BoolAnyI32,
    /// Coupled strict-`>` ArgMax `(val: F32, idx: I32)` with atomic payload+ordinal merge.
    ArgMaxPairF32I32,
    /// Coupled bit-exact first-match `(found: I32, idx: I32)` monoid.
    FirstMatchPairI32,
}

/// Per-lane identity element specification before cooperative strided scanning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FoldIdentityLaw {
    ScalarZero(DType),
    F32NegInf,
    F32PosInf,
    /// `(val = -inf, idx = u32::MAX)` for `ArgMaxPairF32I32`.
    ArgMaxSentinel,
    /// `(found = 0, idx = 0)` for `FirstMatchPairI32` (encoded to `u32::MAX` for min-merge).
    FirstMatchSentinel,
}

/// Semantics when the fold domain is empty (zero trip count) and when combining
/// the CTA-reduced partial with the loop's initial carry value(s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FoldEmptyPolicy {
    /// Combine `init` with the CTA-reduced value via the monoid combine operator
    /// (`combine(init, identity) == init`).
    PreserveInitViaMonoidIdentity,
    /// Overwrite `(init_val, init_idx)` iff `reduced_val > init_val` (ordered strict `>`).
    PreserveInitUnlessStrictImprovement,
    /// Overwrite `(init_found, init_idx)` iff `init_found == 0 && cta_found`.
    PreserveInitUnlessMatchedAndUnset,
}

/// Tie-breaking semantics when two lanes/warps produce equal primary keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FoldTiePolicy {
    /// Commutative scalar combine (no secondary ordinal payload).
    None,
    /// Earliest logical iteration wins (smallest unsigned `U32` ordinal),
    /// selecting `(val, idx)` atomically so the winner's exact payload bits
    /// (including `-0.0` vs `+0.0`) are preserved.
    EarliestOrdinalAtomicPayload,
    /// Smallest matching unsigned `U32` ordinal wins.
    SmallestOrdinal,
}

/// NaN semantics for an admitted fold law.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FoldNanPolicy {
    /// Integer / bitwise fold — no NaN values exist.
    NotApplicable,
    /// IEEE-754 arithmetic propagation under the bound [`FoldMathProfile`].
    IeeePropagateUnderProfile,
    /// Ordered strict-`>` comparison: NaN candidates compare false and never
    /// displace an ordered incumbent.
    OrderedStrictGtRejectsNan,
}

/// Ordinal representation used for deterministic tie-breaking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FoldOrdinalType {
    None,
    /// Unsigned 32-bit loop iteration index (`0..limit`), preserving serial order
    /// even across `2^31`.
    UnsignedU32,
}

/// Self-contained **Admitted Fold Law Contract** attached to each verified carry
/// group in a [`VerifiedFoldPlan`].
///
/// Admission is enforced at construction time: an un-admitted `AdmittedFoldLaw`
/// cannot be constructed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AdmittedFoldLaw {
    pub combine: FoldCombineLaw,
    pub identity: FoldIdentityLaw,
    pub empty: FoldEmptyPolicy,
    pub tie: FoldTiePolicy,
    pub nan_policy: FoldNanPolicy,
    pub ordinal_ty: FoldOrdinalType,
    pub math_profile: FoldMathProfile,
}

impl AdmittedFoldLaw {
    /// Construct an admitted scalar fold law, returning `None` if `op` is
    /// forbidden under `math_profile`.
    pub(super) const fn scalar(
        op: CtaReduceOp,
        is_bool_any: bool,
        math_profile: FoldMathProfile,
    ) -> Option<Self> {
        if !op.is_admitted(math_profile.reduction_order) {
            return None;
        }
        let (combine, identity, nan_policy) = match op {
            CtaReduceOp::F32Add => (
                FoldCombineLaw::Sum(DType::F32),
                FoldIdentityLaw::ScalarZero(DType::F32),
                FoldNanPolicy::IeeePropagateUnderProfile,
            ),
            CtaReduceOp::F32Max => (
                FoldCombineLaw::Max(DType::F32),
                FoldIdentityLaw::F32NegInf,
                FoldNanPolicy::IeeePropagateUnderProfile,
            ),
            CtaReduceOp::F32Min => (
                FoldCombineLaw::Min(DType::F32),
                FoldIdentityLaw::F32PosInf,
                FoldNanPolicy::IeeePropagateUnderProfile,
            ),
            CtaReduceOp::I32Add => (
                FoldCombineLaw::Sum(DType::I32),
                FoldIdentityLaw::ScalarZero(DType::I32),
                FoldNanPolicy::NotApplicable,
            ),
            CtaReduceOp::U32Add => (
                FoldCombineLaw::Sum(DType::U32),
                FoldIdentityLaw::ScalarZero(DType::U32),
                FoldNanPolicy::NotApplicable,
            ),
            CtaReduceOp::I32Or => (
                if is_bool_any {
                    FoldCombineLaw::BoolAnyI32
                } else {
                    FoldCombineLaw::BitOrI32
                },
                FoldIdentityLaw::ScalarZero(DType::I32),
                FoldNanPolicy::NotApplicable,
            ),
        };
        Some(Self {
            combine,
            identity,
            empty: FoldEmptyPolicy::PreserveInitViaMonoidIdentity,
            tie: FoldTiePolicy::None,
            nan_policy,
            ordinal_ty: FoldOrdinalType::None,
            math_profile,
        })
    }

    /// Construct an admitted coupled `(val: F32, idx: I32)` strict-`>` ArgMax law,
    /// returning `None` if floating-point reassociation is forbidden under `math_profile`.
    pub(super) const fn argmax_pair(math_profile: FoldMathProfile) -> Option<Self> {
        if !math_profile.allows_float_reassociation() {
            return None;
        }
        Some(Self {
            combine: FoldCombineLaw::ArgMaxPairF32I32,
            identity: FoldIdentityLaw::ArgMaxSentinel,
            empty: FoldEmptyPolicy::PreserveInitUnlessStrictImprovement,
            tie: FoldTiePolicy::EarliestOrdinalAtomicPayload,
            nan_policy: FoldNanPolicy::OrderedStrictGtRejectsNan,
            ordinal_ty: FoldOrdinalType::UnsignedU32,
            math_profile,
        })
    }

    /// Construct an admitted bit-exact coupled `(found: I32, idx: I32)` FirstMatch law.
    /// Bit-exact under both `Exact` and `Standard` math profiles.
    pub(super) const fn first_match_pair(math_profile: FoldMathProfile) -> Self {
        Self {
            combine: FoldCombineLaw::FirstMatchPairI32,
            identity: FoldIdentityLaw::FirstMatchSentinel,
            empty: FoldEmptyPolicy::PreserveInitUnlessMatchedAndUnset,
            tie: FoldTiePolicy::SmallestOrdinal,
            nan_policy: FoldNanPolicy::NotApplicable,
            ordinal_ty: FoldOrdinalType::UnsignedU32,
            math_profile,
        }
    }

    /// Scalar [`CtaReduceOp`] when this law is a single-carry scalar fold.
    pub(super) const fn scalar_op(self) -> Option<CtaReduceOp> {
        match self.combine {
            FoldCombineLaw::Sum(DType::F32) => Some(CtaReduceOp::F32Add),
            FoldCombineLaw::Max(DType::F32) => Some(CtaReduceOp::F32Max),
            FoldCombineLaw::Min(DType::F32) => Some(CtaReduceOp::F32Min),
            FoldCombineLaw::Sum(DType::I32) => Some(CtaReduceOp::I32Add),
            FoldCombineLaw::Sum(DType::U32) => Some(CtaReduceOp::U32Add),
            FoldCombineLaw::BitOrI32 | FoldCombineLaw::BoolAnyI32 => Some(CtaReduceOp::I32Or),
            FoldCombineLaw::Sum(_)
            | FoldCombineLaw::Max(_)
            | FoldCombineLaw::Min(_)
            | FoldCombineLaw::ArgMaxPairF32I32
            | FoldCombineLaw::FirstMatchPairI32 => None,
        }
    }
}

/// Typed certificate proving a branch-and-bound pruning guard is semantically
/// sound under an explicit [`FoldMathProfile`].
///
/// Constructible ONLY via [`PruneCert::verify`], which discharges:
/// 1. **Unobservable skipped effects:** the pruned region contains zero stores,
///    atomics, repacks, traps (`Check`, dynamic `DivRem`), returns, or while loops.
/// 2. **Ties cannot win:** every candidate updated inside the pruned region is
///    proved `cand <= bound` in outward-rounded binary32 interval arithmetic
///    under `math_profile`, so whenever the guard rejects (`bound < incumbent`),
///    `cand <= bound < incumbent` strictly holds (neither win nor tie is possible).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PruneCert {
    math_profile: FoldMathProfile,
    effects_unobservable: bool,
    ties_cannot_win: bool,
    guarded_candidates: usize,
}

impl PruneCert {
    /// Verify and construct a [`PruneCert`] for a pruned region.
    fn verify(
        pruned_block: &Block,
        math_profile: FoldMathProfile,
        guarded_candidates: usize,
        all_candidates_le_bound: bool,
    ) -> Option<Self> {
        if !all_candidates_le_bound || !verify_pruned_region_effect_free(pruned_block) {
            return None;
        }
        Some(Self {
            math_profile,
            effects_unobservable: true,
            ties_cannot_win: true,
            guarded_candidates,
        })
    }

    #[cfg(test)]
    pub(super) const fn math_profile(&self) -> FoldMathProfile {
        self.math_profile
    }

    #[cfg(test)]
    pub(super) const fn effects_unobservable(&self) -> bool {
        self.effects_unobservable
    }

    #[cfg(test)]
    pub(super) const fn ties_cannot_win(&self) -> bool {
        self.ties_cannot_win
    }

    #[cfg(test)]
    pub(super) const fn guarded_candidates(&self) -> usize {
        self.guarded_candidates
    }
}

/// Verify that skipping `block` under a branch-and-bound prune guard cannot
/// suppress any observable effect (stores, atomics, repacks, traps such as
/// `Stmt::Check` or dynamic `Stmt::DivRem`, returns, or unbounded `While` loops).
fn verify_pruned_region_effect_free(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { .. } | Stmt::Load { .. } => {}
            Stmt::DivRem { rhs, .. } => {
                // Only provably non-zero constant divisors are trap-free.
                let non_zero_const = matches!(
                    rhs,
                    PureExpr::Const(ReferenceScalar::I32(c)) if *c != 0
                ) || matches!(
                    rhs,
                    PureExpr::Const(ReferenceScalar::U32(c)) if *c != 0
                );
                if !non_zero_const {
                    return false;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if !verify_pruned_region_effect_free(then_block)
                    || !verify_pruned_region_effect_free(else_block)
                {
                    return false;
                }
            }
            Stmt::For { body, .. } => {
                if !verify_pruned_region_effect_free(body) {
                    return false;
                }
            }
            Stmt::Store { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. }
            | Stmt::While { .. } => return false,
        }
    }
    true
}

/// A single verified carry group (scalar or coupled tuple) bound to its
/// [`AdmittedFoldLaw`] and any [`PruneCert`]s discharged during verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct VerifiedFoldCarry {
    pub carry_indices: Vec<usize>,
    pub law: AdmittedFoldLaw,
    pub prune_certs: Vec<PruneCert>,
}

impl VerifiedFoldCarry {
    pub(super) fn to_cta_carry_reduction(&self) -> CtaCarryReduction {
        match self.law.combine {
            FoldCombineLaw::ArgMaxPairF32I32 => CtaCarryReduction::ArgMaxF32I32 {
                val_carry_idx: self.carry_indices[0],
                idx_carry_idx: self.carry_indices[1],
            },
            FoldCombineLaw::FirstMatchPairI32 => CtaCarryReduction::FirstMatchI32 {
                found_carry_idx: self.carry_indices[0],
                idx_carry_idx: self.carry_indices[1],
            },
            _ => CtaCarryReduction::Scalar {
                carry_idx: self.carry_indices[0],
                op: self
                    .law
                    .scalar_op()
                    .expect("scalar VerifiedFoldCarry must have a CtaReduceOp"),
            },
        }
    }
}

/// Complete, self-contained verification output for an ordered `Stmt::For` fold.
///
/// Produced by [`verify_ordered_fold`]. Lowering consumes `VerifiedFoldPlan`
/// mechanically with zero interleaved AST pattern-matching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct VerifiedFoldPlan {
    pub math_profile: FoldMathProfile,
    pub carries: Vec<VerifiedFoldCarry>,
    pub has_verified_stores: bool,
}

impl VerifiedFoldPlan {
    pub(super) fn to_cta_carry_reductions(&self) -> Vec<CtaCarryReduction> {
        self.carries
            .iter()
            .map(VerifiedFoldCarry::to_cta_carry_reduction)
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum CtaCarryReduction {
    /// Independent single-carry associative reduction at `carries[carry_idx]`.
    Scalar {
        carry_idx: usize,
        op: CtaReduceOp,
    },
    /// Paired strict-`>` ArgMax reduction `(val: F32, idx: I32)` at
    /// `(carries[val_carry_idx], carries[idx_carry_idx])`, tie-breaking on
    /// smaller unsigned `U32` loop-iteration index and preserving exact
    /// winning payload bits (including `-0.0` vs `+0.0`).
    ArgMaxF32I32 {
        val_carry_idx: usize,
        idx_carry_idx: usize,
    },
    /// Paired first-match monoid reduction `(found: I32, idx: I32)` at
    /// `(carries[found_carry_idx], carries[idx_carry_idx])` where the only
    /// update is `if found == 0 and cond(i) { idx = i32(i); found = 1 }` for
    /// a positive-step loop over `loop_axis`. Bit-exact (no float reassociation):
    /// combines across threads by taking the smallest matching index.
    FirstMatchI32 {
        found_carry_idx: usize,
        idx_carry_idx: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CarryDerivation {
    Identity,
    Reduced(CtaReduceOp),
    /// Conditional set-to-1 (`if cond { x = 1 }` or `select(cond, 1, x)`).
    /// Lowers to `FoldCombineLaw::BoolAnyI32` (`CtaReduceOp::I32Or`) ONLY when
    /// the carry's value domain is provably `{0, 1}` across initialization
    /// (`init == 0 || init == 1`) AND every transition in the loop body.
    BoolFlagOr,
}

/// Generic pure-expression value reference predicate (single owner replacing
/// duplicated `expr_mentions_*` walkers across scalar and coupled fold verifiers).
fn expr_mentions_key<F: Fn(ValId) -> bool>(expr: &PureExpr, pred: &F) -> bool {
    match expr {
        PureExpr::Val(v) => pred(*v),
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => expr_mentions_key(arg, pred),
        PureExpr::Math { args, .. } => args.iter().any(|a| expr_mentions_key(a, pred)),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_key(lhs, pred) || expr_mentions_key(rhs, pred)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_mentions_key(a, pred) || expr_mentions_key(b, pred) || expr_mentions_key(c, pred)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_mentions_key(cond, pred)
                || expr_mentions_key(then_val, pred)
                || expr_mentions_key(else_val, pred)
        }
    }
}

fn expr_mentions_map<V>(expr: &PureExpr, vals: &HashMap<ValId, V>) -> bool {
    expr_mentions_key(expr, &|v| vals.contains_key(&v))
}

fn expr_mentions_set(expr: &PureExpr, vals: &HashSet<ValId>) -> bool {
    expr_mentions_key(expr, &|v| vals.contains(&v))
}

fn sym_expr_mentions_key<F: Fn(ValId) -> bool>(expr: &SymExpr, pred: &F) -> bool {
    match expr {
        SymExpr::Param(v) => pred(*v),
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => sym_expr_mentions_key(a, pred) || sym_expr_mentions_key(b, pred),
    }
}

fn sym_expr_mentions_set(expr: &SymExpr, vals: &HashSet<ValId>) -> bool {
    sym_expr_mentions_key(expr, &|v| vals.contains(&v))
}

fn sym_expr_mentions_map<V>(expr: &SymExpr, vals: &HashMap<ValId, V>) -> bool {
    sym_expr_mentions_key(expr, &|v| vals.contains_key(&v))
}

fn merge_carry_derivations(
    a: CarryDerivation,
    b: CarryDerivation,
) -> Option<CarryDerivation> {
    match (a, b) {
        (CarryDerivation::Identity, CarryDerivation::Identity) => Some(CarryDerivation::Identity),
        (CarryDerivation::Identity, CarryDerivation::Reduced(op))
        | (CarryDerivation::Reduced(op), CarryDerivation::Identity) => {
            Some(CarryDerivation::Reduced(op))
        }
        (CarryDerivation::Reduced(op1), CarryDerivation::Reduced(op2)) if op1 == op2 => {
            Some(CarryDerivation::Reduced(op1))
        }
        (CarryDerivation::Identity, CarryDerivation::BoolFlagOr)
        | (CarryDerivation::BoolFlagOr, CarryDerivation::Identity)
        | (CarryDerivation::BoolFlagOr, CarryDerivation::BoolFlagOr) => {
            Some(CarryDerivation::BoolFlagOr)
        }
        _ => None,
    }
}

fn is_const_i32_one(expr: &PureExpr) -> bool {
    matches!(expr, PureExpr::Const(ReferenceScalar::I32(1)))
}

fn is_provably_i32_bool(
    expr: &PureExpr,
    val_defs: Option<&HashMap<ValId, Stmt>>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    match expr {
        PureExpr::Const(ReferenceScalar::I32(0) | ReferenceScalar::I32(1)) => true,
        PureExpr::Val(v) => val_defs.is_some_and(|defs| match defs.get(v) {
            Some(Stmt::Let { expr: rhs, .. }) => is_provably_i32_bool(rhs, val_defs, depth + 1),
            Some(
                Stmt::DivRem { .. }
                | Stmt::Load { .. }
                | Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::If { .. }
                | Stmt::For { .. }
                | Stmt::While { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. },
            )
            | None => false,
        }),
        PureExpr::Select {
            then_val, else_val, ..
        } => {
            is_provably_i32_bool(then_val, val_defs, depth + 1)
                && is_provably_i32_bool(else_val, val_defs, depth + 1)
        }
        _ => false,
    }
}

fn classify_carry_expr(
    expr: &PureExpr,
    target_dtype: DType,
    state: &HashMap<ValId, CarryDerivation>,
) -> Result<Option<CarryDerivation>, ()> {
    if !expr_mentions_map(expr, state) {
        return Ok(None);
    }
    match expr {
        PureExpr::Val(v) => Ok(state.get(v).copied()),
        PureExpr::Fma { a, b, c, dtype } if *dtype == DType::F32 && target_dtype == DType::F32 => {
            if expr_mentions_map(a, state) || expr_mentions_map(b, state) {
                return Err(());
            }
            match classify_carry_expr(c, target_dtype, state)? {
                Some(CarryDerivation::Identity | CarryDerivation::Reduced(CtaReduceOp::F32Add)) => {
                    Ok(Some(CarryDerivation::Reduced(CtaReduceOp::F32Add)))
                }
                _ => Err(()),
            }
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } if *dtype == target_dtype => {
            let reduce_op = match (*op, target_dtype) {
                (PureBinaryOp::Add, DType::F32) => CtaReduceOp::F32Add,
                (PureBinaryOp::Max, DType::F32) => CtaReduceOp::F32Max,
                (PureBinaryOp::Min, DType::F32) => CtaReduceOp::F32Min,
                (PureBinaryOp::Add, DType::I32) => CtaReduceOp::I32Add,
                (PureBinaryOp::Add, DType::U32) => CtaReduceOp::U32Add,
                (PureBinaryOp::BitOr, DType::I32) => CtaReduceOp::I32Or,
                (PureBinaryOp::BitOr | PureBinaryOp::LogicalOr, DType::Bool) => CtaReduceOp::I32Or,
                _ => return Err(()),
            };
            let l_uses = expr_mentions_map(lhs, state);
            let r_uses = expr_mentions_map(rhs, state);
            if l_uses && r_uses {
                return Err(());
            }
            let carry_side = if l_uses { lhs } else { rhs };
            match classify_carry_expr(carry_side, target_dtype, state)? {
                Some(CarryDerivation::Identity) => Ok(Some(CarryDerivation::Reduced(reduce_op))),
                Some(CarryDerivation::Reduced(op2)) if op2 == reduce_op => {
                    Ok(Some(CarryDerivation::Reduced(reduce_op)))
                }
                _ => Err(()),
            }
        }
        PureExpr::Math {
            op: op @ (PureMathOp::Max | PureMathOp::Min),
            args,
            dtype,
        } if *dtype == DType::F32 && target_dtype == DType::F32 && args.len() == 2 => {
            let reduce_op = if *op == PureMathOp::Max {
                CtaReduceOp::F32Max
            } else {
                CtaReduceOp::F32Min
            };
            let l_uses = expr_mentions_map(&args[0], state);
            let r_uses = expr_mentions_map(&args[1], state);
            if l_uses && r_uses {
                return Err(());
            }
            let carry_side = if l_uses { &args[0] } else { &args[1] };
            match classify_carry_expr(carry_side, target_dtype, state)? {
                Some(CarryDerivation::Identity) => Ok(Some(CarryDerivation::Reduced(reduce_op))),
                Some(CarryDerivation::Reduced(op2)) if op2 == reduce_op => {
                    Ok(Some(CarryDerivation::Reduced(reduce_op)))
                }
                _ => Err(()),
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } if *dtype == target_dtype => {
            if expr_mentions_map(cond, state) {
                return Err(());
            }
            let t = classify_carry_expr(then_val, target_dtype, state)?;
            let e = classify_carry_expr(else_val, target_dtype, state)?;
            match (t, e) {
                (Some(dt), Some(de)) => merge_carry_derivations(dt, de).map(Some).ok_or(()),
                (None, Some(CarryDerivation::Identity | CarryDerivation::BoolFlagOr))
                    if target_dtype == DType::I32 && is_const_i32_one(then_val) =>
                {
                    Ok(Some(CarryDerivation::BoolFlagOr))
                }
                (Some(CarryDerivation::Identity | CarryDerivation::BoolFlagOr), None)
                    if target_dtype == DType::I32 && is_const_i32_one(else_val) =>
                {
                    Ok(Some(CarryDerivation::BoolFlagOr))
                }
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_scalar_fold_carry(
    body: &Block,
    carry_vid: ValId,
    carry_dtype: DType,
    init_expr: Option<&PureExpr>,
    val_defs: Option<&HashMap<ValId, Stmt>>,
    next_expr: &PureExpr,
    math_profile: FoldMathProfile,
    other_carries: &HashSet<ValId>,
) -> Option<AdmittedFoldLaw> {
    if !matches!(
        carry_dtype,
        DType::F32 | DType::I32 | DType::U32 | DType::Bool
    ) {
        return None;
    }
    if carry_dtype == DType::F32 && !math_profile.allows_float_reassociation() {
        return None;
    }

    fn walk_block(
        block: &Block,
        target_dtype: DType,
        state: &mut HashMap<ValId, CarryDerivation>,
        tainted: &mut HashSet<ValId>,
        in_tainted_if: bool,
    ) -> Result<(), ()> {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    if let Some(d) = classify_carry_expr(expr, target_dtype, state)? {
                        if in_tainted_if || expr_mentions_set(expr, tainted) {
                            return Err(());
                        }
                        state.insert(*dst, d);
                    } else if in_tainted_if || expr_mentions_set(expr, tainted) {
                        tainted.insert(*dst);
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    if expr_mentions_map(lhs, state) || expr_mentions_map(rhs, state) {
                        return Err(());
                    }
                    if in_tainted_if
                        || expr_mentions_set(lhs, tainted)
                        || expr_mentions_set(rhs, tainted)
                    {
                        tainted.insert(*dst);
                    }
                }
                Stmt::Load { dst, indices, .. } => {
                    if indices.iter().any(|ix| expr_mentions_map(ix, state)) {
                        return Err(());
                    }
                    if in_tainted_if || indices.iter().any(|ix| expr_mentions_set(ix, tainted)) {
                        tainted.insert(*dst);
                    }
                }
                Stmt::Check { cond, .. } => {
                    if expr_mentions_map(cond, state) || expr_mentions_set(cond, tainted) {
                        return Err(());
                    }
                }
                Stmt::Store {
                    indices, value, ..
                } => {
                    if in_tainted_if
                        || expr_mentions_map(value, state)
                        || expr_mentions_set(value, tainted)
                        || indices
                            .iter()
                            .any(|ix| expr_mentions_map(ix, state) || expr_mentions_set(ix, tainted))
                    {
                        return Err(());
                    }
                }
                Stmt::While { .. }
                | Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::Return { .. } => return Err(()),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    if expr_mentions_map(cond, state) {
                        return Err(());
                    }
                    let cond_tainted = in_tainted_if || expr_mentions_set(cond, tainted);
                    let mut then_state = state.clone();
                    let mut then_tainted = tainted.clone();
                    walk_block(
                        then_block,
                        target_dtype,
                        &mut then_state,
                        &mut then_tainted,
                        cond_tainted,
                    )?;
                    let mut else_state = state.clone();
                    let mut else_tainted = tainted.clone();
                    walk_block(
                        else_block,
                        target_dtype,
                        &mut else_state,
                        &mut else_tainted,
                        cond_tainted,
                    )?;
                    for (param, then_yld, else_yld) in joins {
                        let (
                            RegionParam::Scalar(jvid, jdtype),
                            RegionValue::Scalar(t_expr, _),
                            RegionValue::Scalar(e_expr, _),
                        ) = (param, then_yld, else_yld)
                        else {
                            continue;
                        };
                        let t_uses = expr_mentions_map(t_expr, &then_state);
                        let e_uses = expr_mentions_map(e_expr, &else_state);
                        if !t_uses && !e_uses {
                            if cond_tainted
                                || expr_mentions_set(t_expr, &then_tainted)
                                || expr_mentions_set(e_expr, &else_tainted)
                            {
                                tainted.insert(*jvid);
                            }
                            continue;
                        }
                        if cond_tainted
                            || expr_mentions_set(t_expr, &then_tainted)
                            || expr_mentions_set(e_expr, &else_tainted)
                        {
                            return Err(());
                        }
                        if *jdtype != target_dtype {
                            return Err(());
                        }
                        let t_cls = classify_carry_expr(t_expr, target_dtype, &then_state)?;
                        let e_cls = classify_carry_expr(e_expr, target_dtype, &else_state)?;
                        let merged = match (t_cls, e_cls) {
                            (Some(dt), Some(de)) => merge_carry_derivations(dt, de).ok_or(())?,
                            (
                                None,
                                Some(CarryDerivation::Identity | CarryDerivation::BoolFlagOr),
                            ) if target_dtype == DType::I32 && is_const_i32_one(t_expr) => {
                                CarryDerivation::BoolFlagOr
                            }
                            (
                                Some(CarryDerivation::Identity | CarryDerivation::BoolFlagOr),
                                None,
                            ) if target_dtype == DType::I32 && is_const_i32_one(e_expr) => {
                                CarryDerivation::BoolFlagOr
                            }
                            _ => return Err(()),
                        };
                        state.insert(*jvid, merged);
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
                    if sym_expr_mentions_map(start, state)
                        || sym_expr_mentions_map(end, state)
                        || sym_expr_mentions_map(step, state)
                    {
                        return Err(());
                    }
                    let trip_tainted = in_tainted_if
                        || sym_expr_mentions_set(start, tainted)
                        || sym_expr_mentions_set(end, tainted)
                        || sym_expr_mentions_set(step, tainted);
                    let mut carry_tainted = vec![trip_tainted; carries.len()];
                    for (i, (_, _, init, _)) in carries.iter().enumerate() {
                        if expr_mentions_map(init, state) {
                            return Err(());
                        }
                        if expr_mentions_set(init, tainted) {
                            carry_tainted[i] = true;
                        }
                    }
                    loop {
                        let mut inner_state = state.clone();
                        let mut inner_tainted = tainted.clone();
                        for (i, (cv, _, _, _)) in carries.iter().enumerate() {
                            if carry_tainted[i] {
                                inner_tainted.insert(*cv);
                            }
                        }
                        let before_len = inner_state.len();
                        walk_block(
                            body,
                            target_dtype,
                            &mut inner_state,
                            &mut inner_tainted,
                            trip_tainted,
                        )?;
                        if inner_state.len() != before_len {
                            return Err(());
                        }
                        let mut changed = false;
                        for (i, (_, _, _, next)) in carries.iter().enumerate() {
                            if expr_mentions_map(next, &inner_state) {
                                return Err(());
                            }
                            if !carry_tainted[i] && expr_mentions_set(next, &inner_tainted) {
                                carry_tainted[i] = true;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    for (i, (cv, _, _, _)) in carries.iter().enumerate() {
                        if carry_tainted[i] {
                            tainted.insert(*cv);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    let mut state = HashMap::new();
    state.insert(carry_vid, CarryDerivation::Identity);
    let mut tainted = other_carries.clone();
    walk_block(body, carry_dtype, &mut state, &mut tainted, false).ok()?;
    if expr_mentions_set(next_expr, &tainted) {
        return None;
    }
    match classify_carry_expr(next_expr, carry_dtype, &state).ok()? {
        Some(CarryDerivation::Reduced(op)) => {
            if carry_dtype == DType::Bool && op == CtaReduceOp::I32Or {
                let mut law = AdmittedFoldLaw::scalar(op, true, math_profile)?;
                law.identity = FoldIdentityLaw::ScalarZero(DType::Bool);
                Some(law)
            } else {
                AdmittedFoldLaw::scalar(op, false, math_profile)
            }
        }
        Some(CarryDerivation::BoolFlagOr)
            if init_expr.is_some_and(|e| is_provably_i32_bool(e, val_defs, 0)) =>
        {
            AdmittedFoldLaw::scalar(CtaReduceOp::I32Or, true, math_profile)
        }
        _ => None,
    }
}

#[cfg(test)]
pub(super) fn detect_carry_reduction(
    body: &Block,
    carry_vid: ValId,
    carry_dtype: DType,
    next_expr: &PureExpr,
    reduction_order: ReductionOrder,
) -> Option<CtaReduceOp> {
    verify_scalar_fold_carry(
        body,
        carry_vid,
        carry_dtype,
        None,
        None,
        next_expr,
        FoldMathProfile::from_reduction_order(reduction_order),
        &HashSet::new(),
    )
    .and_then(AdmittedFoldLaw::scalar_op)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArgMaxRole {
    ValIdentity,
    ValUpdated(u32),
    IdxIdentity,
    IdxUpdated(u32),
}

impl ArgMaxRole {
    fn is_val(self) -> bool {
        matches!(self, Self::ValIdentity | Self::ValUpdated(_))
    }
    fn is_idx(self) -> bool {
        matches!(self, Self::IdxIdentity | Self::IdxUpdated(_))
    }
    fn pair_id(self) -> u32 {
        match self {
            Self::ValIdentity | Self::IdxIdentity => 0,
            Self::ValUpdated(id) | Self::IdxUpdated(id) => id,
        }
    }
}

/// Returns `true` iff `expr` evaluates directly to `loop_axis` (possibly via
/// `Let` aliases or a `Cast` to `I32`), with no arithmetic offset that could
/// wrap signed 32-bit `I32` under `min_i32` tie-breaking in
/// `reduce_cta_argmax_broadcast`.
fn expr_is_loop_axis(
    expr: &PureExpr,
    loop_axis: AxisId,
    defs: &HashMap<ValId, PureExpr>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    match expr {
        PureExpr::Axis(a) => *a == loop_axis,
        PureExpr::Val(v) => defs
            .get(v)
            .is_some_and(|e| expr_is_loop_axis(e, loop_axis, defs, depth + 1)),
        PureExpr::Cast { arg, to, .. } if *to == DType::I32 => {
            expr_is_loop_axis(arg, loop_axis, defs, depth + 1)
        }
        _ => false,
    }
}

/// Outward-rounded `f64 -> f32` conversion toward `-inf`.
fn f64_to_f32_down(v: f64) -> f32 {
    if !v.is_finite() {
        return v as f32;
    }
    let f = v as f32;
    if f == f32::INFINITY {
        return f32::MAX;
    }
    if f == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    if f64::from(f) > v {
        f.next_down()
    } else {
        f
    }
}

/// Outward-rounded `f64 -> f32` conversion toward `+inf`.
fn f64_to_f32_up(v: f64) -> f32 {
    if !v.is_finite() {
        return v as f32;
    }
    let f = v as f32;
    if f == f32::NEG_INFINITY {
        return f32::MIN;
    }
    if f == f32::INFINITY {
        return f32::INFINITY;
    }
    if f64::from(f) < v {
        f.next_up()
    } else {
        f
    }
}

/// Exact directed-rounding binary32 addition toward `-inf` (Dekker FastTwoSum in `f64`).
fn add_f32_down(a: f32, b: f32) -> f32 {
    let (hi_arg, lo_arg) = if a.abs() >= b.abs() {
        (f64::from(a), f64::from(b))
    } else {
        (f64::from(b), f64::from(a))
    };
    let s = hi_arg + lo_arg;
    let err = (hi_arg - s) + lo_arg;
    let f = s as f32;
    if f == f32::INFINITY {
        return f32::MAX;
    }
    if !f.is_finite() {
        return f;
    }
    let f64_f = f64::from(f);
    if f64_f > s || (f64_f == s && err < 0.0) {
        f.next_down()
    } else {
        f
    }
}

/// Exact directed-rounding binary32 addition toward `+inf` (Dekker FastTwoSum in `f64`).
fn add_f32_up(a: f32, b: f32) -> f32 {
    let (hi_arg, lo_arg) = if a.abs() >= b.abs() {
        (f64::from(a), f64::from(b))
    } else {
        (f64::from(b), f64::from(a))
    };
    let s = hi_arg + lo_arg;
    let err = (hi_arg - s) + lo_arg;
    let f = s as f32;
    if f == f32::NEG_INFINITY {
        return f32::MIN;
    }
    if !f.is_finite() {
        return f;
    }
    let f64_f = f64::from(f);
    if f64_f < s || (f64_f == s && err > 0.0) {
        f.next_up()
    } else {
        f
    }
}

fn sub_f32_down(a: f32, b: f32) -> f32 {
    add_f32_down(a, -b)
}

fn sub_f32_up(a: f32, b: f32) -> f32 {
    add_f32_up(a, -b)
}

fn step_down_ulps(mut x: f32, ulps: u32) -> f32 {
    for _ in 0..ulps {
        x = x.next_down();
    }
    x
}

fn step_up_ulps(mut x: f32, ulps: u32) -> f32 {
    for _ in 0..ulps {
        x = x.next_up();
    }
    x
}

/// Exact integer interval bounds `(lower, upper)` for a pure `U32` expression.
fn eval_u32_interval_bounds(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    depth: usize,
) -> Option<(u32, u32)> {
    if depth > 16 {
        return None;
    }
    match expr {
        PureExpr::Val(v) => defs
            .get(v)
            .and_then(|e| eval_u32_interval_bounds(e, defs, depth + 1)),
        PureExpr::Const(ReferenceScalar::U32(c)) => Some((*c, *c)),
        PureExpr::Const(ReferenceScalar::I32(c)) if *c >= 0 => Some((*c as u32, *c as u32)),
        PureExpr::Binary {
            op: PureBinaryOp::Shr,
            rhs,
            dtype: DType::U32,
            ..
        } => {
            let k = match resolve_val_alias(rhs, defs, 0) {
                PureExpr::Const(ReferenceScalar::U32(k)) if *k < 32 => *k,
                PureExpr::Const(ReferenceScalar::I32(k)) if (0..32).contains(k) => *k as u32,
                _ => return None,
            };
            Some((0, u32::MAX >> k))
        }
        PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs,
            rhs,
            dtype: DType::U32,
        } => {
            let extract_mask = |e: &PureExpr| match resolve_val_alias(e, defs, 0) {
                PureExpr::Const(ReferenceScalar::U32(m)) => Some(*m),
                PureExpr::Const(ReferenceScalar::I32(m)) if *m >= 0 => Some(*m as u32),
                _ => None,
            };
            let mask = extract_mask(rhs).or_else(|| extract_mask(lhs))?;
            Some((0, mask))
        }
        _ => None,
    }
}

/// Sound outward-rounded binary32 interval bounds `(lo, hi)` for a pure `F32`
/// expression bound explicitly to [`FoldMathProfile`] (`mgh6fh`):
/// - Every binary32 arithmetic operation rounds `lo` toward `-inf` and `hi` toward `+inf`.
/// - `PureMathOp::Log` widens outward by `profile.log_max_ulps()`.
/// - When `profile.ftz_subnormals` is true, subnormal endpoints widen to `0.0`.
/// Returns `Some` only when both endpoints are finite `f32` values with `lo <= hi`.
fn eval_interval_bounds(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    profile: FoldMathProfile,
    depth: usize,
) -> Option<(f32, f32)> {
    if depth > 16 {
        return None;
    }
    let log_ulps = profile.log_max_ulps();
    let bounds = match expr {
        PureExpr::Val(v) => defs
            .get(v)
            .and_then(|e| eval_interval_bounds(e, defs, profile, depth + 1)),
        PureExpr::Const(ReferenceScalar::F32(bits)) => {
            let c = f32::from_bits(*bits);
            c.is_finite().then_some((c, c))
        }
        PureExpr::Cast {
            arg,
            from: DType::U32,
            to: DType::F32,
        } => {
            let (lo_u, hi_u) = eval_u32_interval_bounds(arg, defs, depth + 1)?;
            let lo = f64_to_f32_down(f64::from(lo_u));
            let hi = f64_to_f32_up(f64::from(hi_u));
            (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let (l1, h1) = eval_interval_bounds(lhs, defs, profile, depth + 1)?;
            let (l2, h2) = eval_interval_bounds(rhs, defs, profile, depth + 1)?;
            let lo = add_f32_down(l1, l2);
            let hi = add_f32_up(h1, h2);
            (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let (l1, h1) = eval_interval_bounds(lhs, defs, profile, depth + 1)?;
            let (l2, h2) = eval_interval_bounds(rhs, defs, profile, depth + 1)?;
            let lo = sub_f32_down(l1, h2);
            let hi = sub_f32_up(h1, l2);
            (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let (l1, h1) = eval_interval_bounds(lhs, defs, profile, depth + 1)?;
            let (l2, h2) = eval_interval_bounds(rhs, defs, profile, depth + 1)?;
            // `f64::from(f32) * f64::from(f32)` is exact (24 + 24 = 48 <= 53 bits).
            let p = [
                f64::from(l1) * f64::from(l2),
                f64::from(l1) * f64::from(h2),
                f64::from(h1) * f64::from(l2),
                f64::from(h1) * f64::from(h2),
            ];
            let lo = f64_to_f32_down(p.iter().copied().fold(f64::INFINITY, f64::min));
            let hi = f64_to_f32_up(p.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
        }
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            dtype: DType::F32,
        } => {
            let (lo, hi) = eval_interval_bounds(arg, defs, profile, depth + 1)?;
            Some((-hi, -lo))
        }
        PureExpr::Math {
            op: PureMathOp::Log,
            args,
            dtype: DType::F32,
        } if args.len() == 1 => {
            let (lo, hi) = eval_interval_bounds(&args[0], defs, profile, depth + 1)?;
            if lo <= 0.0 {
                return None;
            }
            let ln_lo = step_down_ulps(
                f64_to_f32_down(f64::from(lo).ln().next_down()),
                log_ulps,
            );
            let ln_hi = step_up_ulps(
                f64_to_f32_up(f64::from(hi).ln().next_up()),
                log_ulps,
            );
            (ln_lo.is_finite() && ln_hi.is_finite()).then_some((ln_lo, ln_hi))
        }
        _ => None,
    }?;
    Some(profile.widen_ftz(bounds.0, bounds.1))
}

fn resolve_val_alias<'a>(
    expr: &'a PureExpr,
    defs: &'a HashMap<ValId, PureExpr>,
    depth: usize,
) -> &'a PureExpr {
    if depth > 16 {
        return expr;
    }
    if let PureExpr::Val(v) = expr {
        if let Some(def) = defs.get(v) {
            return resolve_val_alias(def, defs, depth + 1);
        }
    }
    expr
}

/// Proves `cand <= bound` in binary32 arithmetic under `profile` (using
/// outward-rounded binary32 interval bounds and monotonicity of IEEE-754 `f32`
/// addition, with zero fixed absolute slack) so a branch-and-bound prune guard
/// `if maximum == -inf || bound >= maximum { ... if cand > maximum { ... } }`
/// is provably semantically equivalent to executing the argmax update unconditionally.
fn prove_cand_le_bound(
    cand: &PureExpr,
    bound: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    profile: FoldMathProfile,
) -> bool {
    let cand_r = resolve_val_alias(cand, defs, 0);
    let bound_r = resolve_val_alias(bound, defs, 0);
    if cand_r == bound_r {
        return true;
    }
    // Extract `(base, c)` from `bound = base + c` or `c + base`.
    let (base, c) = match bound_r {
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            dtype: DType::F32,
        } => match (
            resolve_val_alias(lhs, defs, 0),
            resolve_val_alias(rhs, defs, 0),
        ) {
            (b, PureExpr::Const(ReferenceScalar::F32(bits)))
                if f32::from_bits(*bits).is_finite() =>
            {
                (b, f32::from_bits(*bits))
            }
            (PureExpr::Const(ReferenceScalar::F32(bits)), b)
                if f32::from_bits(*bits).is_finite() =>
            {
                (b, f32::from_bits(*bits))
            }
            _ => return false,
        },
        _ => return false,
    };
    let (c_lo, _) = profile.widen_ftz(c, c);
    if cand_r == base && c_lo >= 0.0f32 {
        return true;
    }
    match cand_r {
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let l = resolve_val_alias(lhs, defs, 0);
            let r = resolve_val_alias(rhs, defs, 0);
            if l == base {
                return eval_interval_bounds(r, defs, profile, 0).is_some_and(|(_, hi)| hi <= c_lo);
            }
            if r == base {
                return eval_interval_bounds(l, defs, profile, 0).is_some_and(|(_, hi)| hi <= c_lo);
            }
            false
        }
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs,
            rhs,
            dtype: DType::F32,
        } => {
            let l = resolve_val_alias(lhs, defs, 0);
            if l == base {
                return eval_interval_bounds(rhs, defs, profile, 0)
                    .is_some_and(|(lo, _)| lo >= -c_lo);
            }
            false
        }
        _ => false,
    }
}

/// Verify a paired strict-`>` ArgMax carry `(val_vid: F32, idx_vid: I32)` and
/// construct its [`AdmittedFoldLaw`] plus any discharged [`PruneCert`]s.
///
/// The only permitted update to `(val_vid, idx_vid)` is
/// `if cand > val { val = cand; idx = cand_idx }` (or `val < cand`), optionally
/// guarded by a certified branch-and-bound prune `if val == -inf || bound >= val { ... }`
/// where `PruneCert::verify` proves both unobservable skipped effects and
/// `cand <= bound` under `math_profile`, independent of all `other_carries`,
/// with `cand_idx` equal to `loop_axis` (possibly cast to `I32`).
#[allow(clippy::too_many_arguments)]
fn verify_argmax_pair_fold(
    loop_axis: AxisId,
    body: &Block,
    val_vid: ValId,
    idx_vid: ValId,
    val_next: &PureExpr,
    idx_next: &PureExpr,
    math_profile: FoldMathProfile,
    other_carries: &HashSet<ValId>,
) -> Option<(AdmittedFoldLaw, Vec<PruneCert>)> {
    let law = AdmittedFoldLaw::argmax_pair(math_profile)?;

    // Fast path for canonical `Select`-form `ArgMaxTieLowest`:
    //   take_cand = (cand_val > val_vid) || (cand_val == val_vid && cand_idx < idx_vid)
    //   val_next  = Select(take_cand, cand_val, Val(val_vid))
    //   idx_next  = Select(take_cand, cand_idx, Val(idx_vid))
    if let (
        PureExpr::Select {
            cond: vc,
            then_val: cand_val,
            else_val: ve,
            dtype: DType::F32,
        },
        PureExpr::Select {
            cond: ic,
            then_val: cand_idx,
            else_val: ie,
            dtype: DType::I32 | DType::U32,
        },
    ) = (val_next, idx_next)
    {
        let matches_canonical_argmax = vc == ic
            && matches!(ve.as_ref(), PureExpr::Val(v) if *v == val_vid)
            && matches!(ie.as_ref(), PureExpr::Val(v) if *v == idx_vid)
            && matches!(
                vc.as_ref(),
                PureExpr::Binary {
                    op: PureBinaryOp::LogicalOr,
                    lhs,
                    rhs,
                    ..
                } if matches!(
                    lhs.as_ref(),
                    PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs: gl,
                        rhs: gr,
                        ..
                    } if gl.as_ref() == cand_val.as_ref()
                        && matches!(gr.as_ref(), PureExpr::Val(v) if *v == val_vid)
                ) && matches!(
                    rhs.as_ref(),
                    PureExpr::Binary {
                        op: PureBinaryOp::LogicalAnd,
                        lhs: al,
                        rhs: ar,
                        ..
                    } if matches!(
                        al.as_ref(),
                        PureExpr::Binary {
                            op: PureBinaryOp::Eq,
                            lhs: el,
                            rhs: er,
                            ..
                        } if el.as_ref() == cand_val.as_ref()
                            && matches!(er.as_ref(), PureExpr::Val(v) if *v == val_vid)
                    ) && matches!(
                        ar.as_ref(),
                        PureExpr::Binary {
                            op: PureBinaryOp::Lt,
                            lhs: ll,
                            rhs: lr,
                            ..
                        } if ll.as_ref() == cand_idx.as_ref()
                            && matches!(lr.as_ref(), PureExpr::Val(v) if *v == idx_vid)
                    )
                )
            );
        if matches_canonical_argmax {
            // Ensure body has no disallowed side effects, does not reference `idx_vid`,
            // and only references `val_vid` (if at all) inside monotone prune guards
            // whose `else` branch yields identity `(-inf, u32::MAX)`.
            fn check_body(
                block: &Block,
                val_vid: ValId,
                idx_vid: ValId,
                tainted: &mut HashSet<ValId>,
                in_tainted_if: bool,
                defs: &mut HashMap<ValId, PureExpr>,
            ) -> Result<(), ()> {
                let idx_set: HashSet<ValId> = [idx_vid].into_iter().collect();
                let val_set: HashSet<ValId> = [val_vid].into_iter().collect();
                for (_, stmt) in &block.stmts {
                    match stmt {
                        Stmt::Let { dst, dtype, expr } => {
                            if expr_mentions_set(expr, &idx_set) {
                                return Err(());
                            }
                            if expr_mentions_set(expr, &val_set) && *dtype != DType::Bool {
                                return Err(());
                            }
                            if in_tainted_if || expr_mentions_set(expr, tainted) {
                                tainted.insert(*dst);
                            }
                            defs.insert(*dst, expr.clone());
                        }
                        Stmt::DivRem { dst, lhs, rhs, .. } => {
                            if expr_mentions_set(lhs, &idx_set)
                                || expr_mentions_set(rhs, &idx_set)
                                || expr_mentions_set(lhs, &val_set)
                                || expr_mentions_set(rhs, &val_set)
                            {
                                return Err(());
                            }
                            if in_tainted_if
                                || expr_mentions_set(lhs, tainted)
                                || expr_mentions_set(rhs, tainted)
                            {
                                tainted.insert(*dst);
                            }
                        }
                        Stmt::Load { dst, indices, .. } => {
                            if indices.iter().any(|ix| {
                                expr_mentions_set(ix, &idx_set) || expr_mentions_set(ix, &val_set)
                            }) {
                                return Err(());
                            }
                            if in_tainted_if
                                || indices.iter().any(|ix| expr_mentions_set(ix, tainted))
                            {
                                tainted.insert(*dst);
                            }
                        }
                        Stmt::If {
                            cond,
                            then_block,
                            else_block,
                            joins,
                        } => {
                            if expr_mentions_set(cond, &idx_set) {
                                return Err(());
                            }
                            let cond_tainted = in_tainted_if || expr_mentions_set(cond, tainted);
                            let mut t_tainted = tainted.clone();
                            let mut t_defs = defs.clone();
                            check_body(
                                then_block,
                                val_vid,
                                idx_vid,
                                &mut t_tainted,
                                cond_tainted,
                                &mut t_defs,
                            )?;
                            let mut e_tainted = tainted.clone();
                            let mut e_defs = defs.clone();
                            check_body(
                                else_block,
                                val_vid,
                                idx_vid,
                                &mut e_tainted,
                                cond_tainted,
                                &mut e_defs,
                            )?;
                            for (param, ty, ey) in joins {
                                if let RegionParam::Scalar(jvid, _) = param {
                                    let t_t = match ty {
                                        RegionValue::Scalar(e, _) => {
                                            expr_mentions_set(e, &t_tainted)
                                        }
                                        _ => false,
                                    };
                                    let e_t = match ey {
                                        RegionValue::Scalar(e, _) => {
                                            expr_mentions_set(e, &e_tainted)
                                        }
                                        _ => false,
                                    };
                                    if cond_tainted || t_t || e_t {
                                        tainted.insert(*jvid);
                                    }
                                }
                            }
                        }
                        Stmt::For {
                            carries,
                            body: inner,
                            ..
                        } => {
                            let mut i_tainted = tainted.clone();
                            let mut i_defs = defs.clone();
                            for (cv, _, init, _) in carries {
                                if expr_mentions_set(init, &idx_set)
                                    || expr_mentions_set(init, &val_set)
                                {
                                    return Err(());
                                }
                                if in_tainted_if || expr_mentions_set(init, tainted) {
                                    i_tainted.insert(*cv);
                                }
                            }
                            check_body(
                                inner,
                                val_vid,
                                idx_vid,
                                &mut i_tainted,
                                in_tainted_if,
                                &mut i_defs,
                            )?;
                        }
                        Stmt::Store { .. }
                        | Stmt::While { .. }
                        | Stmt::Atomic { .. }
                        | Stmt::Repack { .. }
                        | Stmt::Check { .. }
                        | Stmt::Return { .. } => return Err(()),
                    }
                }
                Ok(())
            }
            let mut tainted = other_carries.clone();
            let mut defs = HashMap::new();
            if check_body(body, val_vid, idx_vid, &mut tainted, false, &mut defs).is_ok()
                && !expr_mentions_set(cand_val, &tainted)
                && !expr_mentions_set(cand_idx, &tainted)
            {
                return Some((law, Vec::new()));
            }
        }
    }

    fn match_strict_gt(
        expr: &PureExpr,
        roles: &HashMap<ValId, ArgMaxRole>,
        tainted: &HashSet<ValId>,
    ) -> Option<(PureExpr, ValId)> {
        let PureExpr::Binary { op, lhs, rhs, .. } = expr else {
            return None;
        };
        match op {
            PureBinaryOp::Gt => {
                if let PureExpr::Val(v) = rhs.as_ref() {
                    if roles.get(v).is_some_and(|r| r.is_val())
                        && !expr_mentions_map(lhs, roles)
                        && !expr_mentions_set(lhs, tainted)
                    {
                        return Some((lhs.as_ref().clone(), *v));
                    }
                }
                None
            }
            PureBinaryOp::Lt => {
                if let PureExpr::Val(v) = lhs.as_ref() {
                    if roles.get(v).is_some_and(|r| r.is_val())
                        && !expr_mentions_map(rhs, roles)
                        && !expr_mentions_set(rhs, tainted)
                    {
                        return Some((rhs.as_ref().clone(), *v));
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn match_val_is_neg_inf(
        expr: &PureExpr,
        roles: &HashMap<ValId, ArgMaxRole>,
    ) -> Option<ValId> {
        let PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs,
            rhs,
            ..
        } = expr
        else {
            return None;
        };
        let is_neg_inf = |e: &PureExpr| match e {
            PureExpr::Const(ReferenceScalar::F32(bits)) => f32::from_bits(*bits) == f32::NEG_INFINITY,
            PureExpr::Unary {
                op: UnaryOp::Neg,
                arg,
                ..
            } => matches!(arg.as_ref(), PureExpr::Const(ReferenceScalar::F32(bits)) if f32::from_bits(*bits) == f32::INFINITY),
            _ => false,
        };
        match (lhs.as_ref(), rhs.as_ref()) {
            (PureExpr::Val(v), other) | (other, PureExpr::Val(v))
                if roles.get(v).is_some_and(|r| r.is_val()) && is_neg_inf(other) =>
            {
                Some(*v)
            }
            _ => None,
        }
    }

    fn match_upper_bound_cmp(
        expr: &PureExpr,
        roles: &HashMap<ValId, ArgMaxRole>,
        tainted: &HashSet<ValId>,
    ) -> Option<(PureExpr, ValId)> {
        let PureExpr::Binary { op, lhs, rhs, .. } = expr else {
            return None;
        };
        match op {
            PureBinaryOp::Ge | PureBinaryOp::Gt => {
                if let PureExpr::Val(v) = rhs.as_ref() {
                    if roles.get(v).is_some_and(|r| r.is_val())
                        && !expr_mentions_map(lhs, roles)
                        && !expr_mentions_set(lhs, tainted)
                    {
                        return Some((lhs.as_ref().clone(), *v));
                    }
                }
                None
            }
            PureBinaryOp::Le | PureBinaryOp::Lt => {
                if let PureExpr::Val(v) = lhs.as_ref() {
                    if roles.get(v).is_some_and(|r| r.is_val())
                        && !expr_mentions_map(rhs, roles)
                        && !expr_mentions_set(rhs, tainted)
                    {
                        return Some((rhs.as_ref().clone(), *v));
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn match_prune_guard(
        expr: &PureExpr,
        roles: &HashMap<ValId, ArgMaxRole>,
        tainted: &HashSet<ValId>,
        neg_inf_defs: &HashMap<ValId, ValId>,
        prune_defs: &HashMap<ValId, (PureExpr, ValId)>,
    ) -> Option<(PureExpr, ValId)> {
        if let Some(m) = match_upper_bound_cmp(expr, roles, tainted) {
            return Some(m);
        }
        let PureExpr::Binary {
            op: PureBinaryOp::LogicalOr,
            lhs,
            rhs,
            ..
        } = expr
        else {
            return None;
        };
        let resolve_neg_inf = |e: &PureExpr| -> Option<ValId> {
            match_val_is_neg_inf(e, roles).or_else(|| {
                if let PureExpr::Val(v) = e {
                    neg_inf_defs.get(v).copied()
                } else {
                    None
                }
            })
        };
        let resolve_ub = |e: &PureExpr| -> Option<(PureExpr, ValId)> {
            match_upper_bound_cmp(e, roles, tainted).or_else(|| {
                if let PureExpr::Val(v) = e {
                    prune_defs.get(v).cloned()
                } else {
                    None
                }
            })
        };
        if let (Some(v1), Some((bound, v2))) = (resolve_neg_inf(lhs), resolve_ub(rhs)) {
            if v1 == v2 {
                return Some((bound, v1));
            }
        }
        if let (Some(v1), Some((bound, v2))) = (resolve_neg_inf(rhs), resolve_ub(lhs)) {
            if v1 == v2 {
                return Some((bound, v1));
            }
        }
        None
    }

    #[derive(Clone, Debug)]
    enum PairProvenance {
        Identity,
        ArgMaxUpdate {
            parent: u32,
            cand: PureExpr,
            proven_bounds: Vec<PureExpr>,
        },
        Join {
            left: u32,
            right: u32,
        },
        PruneCommit {
            inner: u32,
        },
    }

    /// Prove that every candidate added to `pair_id` since `base_pair_id` is
    /// provably `<= bound_expr` under `math_profile`, returning `Some(count)`
    /// of discharged candidate updates (or `None` if any path is unprovable).
    fn prove_pair_candidates_le_bound(
        pair_id: u32,
        base_pair_id: u32,
        bound_expr: &PureExpr,
        pair_prov: &HashMap<u32, PairProvenance>,
        defs: &HashMap<ValId, PureExpr>,
        math_profile: FoldMathProfile,
        visited: &mut HashSet<u32>,
    ) -> Option<usize> {
        if pair_id == base_pair_id {
            return Some(0);
        }
        if !visited.insert(pair_id) {
            return Some(0);
        }
        match pair_prov.get(&pair_id) {
            Some(PairProvenance::Identity) | None => None,
            Some(PairProvenance::ArgMaxUpdate {
                parent,
                cand,
                proven_bounds,
            }) => {
                let bound_ok = proven_bounds.contains(bound_expr)
                    || prove_cand_le_bound(cand, bound_expr, defs, math_profile);
                if !bound_ok {
                    return None;
                }
                let parent_count = prove_pair_candidates_le_bound(
                    *parent,
                    base_pair_id,
                    bound_expr,
                    pair_prov,
                    defs,
                    math_profile,
                    visited,
                )?;
                Some(parent_count + 1)
            }
            Some(PairProvenance::Join { left, right }) => {
                let lc = prove_pair_candidates_le_bound(
                    *left,
                    base_pair_id,
                    bound_expr,
                    pair_prov,
                    defs,
                    math_profile,
                    visited,
                )?;
                let rc = prove_pair_candidates_le_bound(
                    *right,
                    base_pair_id,
                    bound_expr,
                    pair_prov,
                    defs,
                    math_profile,
                    visited,
                )?;
                Some(lc + rc)
            }
            Some(PairProvenance::PruneCommit { inner }) => prove_pair_candidates_le_bound(
                *inner,
                base_pair_id,
                bound_expr,
                pair_prov,
                defs,
                math_profile,
                visited,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_block(
        loop_axis: AxisId,
        block: &Block,
        roles: &mut HashMap<ValId, ArgMaxRole>,
        cmp_defs: &mut HashMap<ValId, (PureExpr, ValId)>,
        neg_inf_defs: &mut HashMap<ValId, ValId>,
        prune_defs: &mut HashMap<ValId, (PureExpr, ValId)>,
        let_defs: &mut HashMap<ValId, PureExpr>,
        tainted: &mut HashSet<ValId>,
        prune_bounds: &[PureExpr],
        in_tainted_if: bool,
        math_profile: FoldMathProfile,
        next_pair_id: &mut u32,
        pair_prov: &mut HashMap<u32, PairProvenance>,
        prune_certs: &mut Vec<PruneCert>,
    ) -> Result<(), ()> {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    if let Some((cand, v_id)) = match_strict_gt(expr, roles, tainted) {
                        if in_tainted_if {
                            return Err(());
                        }
                        cmp_defs.insert(*dst, (cand, v_id));
                        tainted.insert(*dst);
                    } else if let Some(v_id) = match_val_is_neg_inf(expr, roles) {
                        if in_tainted_if {
                            return Err(());
                        }
                        neg_inf_defs.insert(*dst, v_id);
                        tainted.insert(*dst);
                    } else if let Some((bound, v_id)) =
                        match_prune_guard(expr, roles, tainted, neg_inf_defs, prune_defs)
                    {
                        if in_tainted_if {
                            return Err(());
                        }
                        prune_defs.insert(*dst, (bound, v_id));
                        tainted.insert(*dst);
                    } else if expr_mentions_map(expr, roles) {
                        // Allow direct Val alias (e.g. `let x = max_vid`).
                        if let PureExpr::Val(v) = expr {
                            if let Some(&r) = roles.get(v) {
                                roles.insert(*dst, r);
                                continue;
                            }
                        }
                        return Err(());
                    } else if in_tainted_if || expr_mentions_set(expr, tainted) {
                        if !expr_mentions_set(expr, tainted)
                            && expr_is_loop_axis(expr, loop_axis, let_defs, 0)
                        {
                            let_defs.insert(*dst, expr.clone());
                        }
                        tainted.insert(*dst);
                    } else {
                        let_defs.insert(*dst, expr.clone());
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    if expr_mentions_map(lhs, roles) || expr_mentions_map(rhs, roles) {
                        return Err(());
                    }
                    if in_tainted_if
                        || expr_mentions_set(lhs, tainted)
                        || expr_mentions_set(rhs, tainted)
                    {
                        tainted.insert(*dst);
                    }
                }
                Stmt::Load { dst, indices, .. } => {
                    if indices.iter().any(|ix| expr_mentions_map(ix, roles)) {
                        return Err(());
                    }
                    if in_tainted_if || indices.iter().any(|ix| expr_mentions_set(ix, tainted)) {
                        tainted.insert(*dst);
                    }
                }
                Stmt::Store { .. } => return Err(()),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    let argmax_cmp = match_strict_gt(cond, roles, tainted).or_else(|| {
                        if let PureExpr::Val(cv) = cond {
                            cmp_defs.get(cv).cloned()
                        } else {
                            None
                        }
                    });
                    let prune_guard = if argmax_cmp.is_none() {
                        match_prune_guard(cond, roles, tainted, neg_inf_defs, prune_defs).or_else(
                            || {
                                if let PureExpr::Val(cv) = cond {
                                    prune_defs.get(cv).cloned()
                                } else {
                                    None
                                }
                            },
                        )
                    } else {
                        None
                    };
                    if let Some((cand_expr, compared_val_vid)) = argmax_cmp {
                        if in_tainted_if {
                            return Err(());
                        }
                        let Some(base_pair_id) = roles
                            .get(&compared_val_vid)
                            .filter(|r| r.is_val())
                            .map(|r| r.pair_id())
                        else {
                            return Err(());
                        };
                        // If inside a branch-and-bound prune guard, prove `cand <= bound`
                        // under `math_profile` for every enclosing prune guard.
                        if !prune_bounds
                            .iter()
                            .all(|b| prove_cand_le_bound(&cand_expr, b, let_defs, math_profile))
                        {
                            return Err(());
                        }
                        // Both branches of `if cand > max` are control-dependent on the
                        // incumbent (`in_tainted_if = true`): no nested argmax/prune updates
                        // or side effects are permitted, and every role-free join yielded
                        // out of this `If` MUST be marked tainted (`mxx7by` legality hold).
                        let mut then_roles = roles.clone();
                        let mut then_cmps = cmp_defs.clone();
                        let mut then_neg_infs = neg_inf_defs.clone();
                        let mut then_prunes = prune_defs.clone();
                        let mut then_defs = let_defs.clone();
                        let mut then_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            then_block,
                            &mut then_roles,
                            &mut then_cmps,
                            &mut then_neg_infs,
                            &mut then_prunes,
                            &mut then_defs,
                            &mut then_tainted,
                            prune_bounds,
                            true,
                            math_profile,
                            next_pair_id,
                            pair_prov,
                            prune_certs,
                        )?;
                        let mut else_roles = roles.clone();
                        let mut else_cmps = cmp_defs.clone();
                        let mut else_neg_infs = neg_inf_defs.clone();
                        let mut else_prunes = prune_defs.clone();
                        let mut else_defs = let_defs.clone();
                        let mut else_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            else_block,
                            &mut else_roles,
                            &mut else_cmps,
                            &mut else_neg_infs,
                            &mut else_prunes,
                            &mut else_defs,
                            &mut else_tainted,
                            prune_bounds,
                            true,
                            math_profile,
                            next_pair_id,
                            pair_prov,
                            prune_certs,
                        )?;
                        *next_pair_id += 1;
                        let new_pair_id = *next_pair_id;
                        let mut saw_val = false;
                        let mut saw_idx = false;
                        for (param, then_yld, else_yld) in joins {
                            let (
                                RegionParam::Scalar(jvid, jdtype),
                                RegionValue::Scalar(t_expr, _),
                                RegionValue::Scalar(e_expr, _),
                            ) = (param, then_yld, else_yld)
                            else {
                                return Err(());
                            };
                            let t_mentions = expr_mentions_map(t_expr, &then_roles);
                            let e_mentions = expr_mentions_map(e_expr, &else_roles);
                            if !t_mentions && !e_mentions {
                                tainted.insert(*jvid);
                                continue;
                            }
                            if *jdtype == DType::F32
                                && !saw_val
                                && *t_expr == cand_expr
                                && !expr_mentions_set(t_expr, tainted)
                                && matches!(e_expr, PureExpr::Val(ev) if *ev == compared_val_vid)
                            {
                                roles.insert(*jvid, ArgMaxRole::ValUpdated(new_pair_id));
                                saw_val = true;
                            } else if *jdtype == DType::I32
                                && !saw_idx
                                && !t_mentions
                                && expr_is_loop_axis(t_expr, loop_axis, &then_defs, 0)
                                && matches!(
                                    e_expr,
                                    PureExpr::Val(ev)
                                        if else_roles.get(ev).is_some_and(|r| {
                                            r.is_idx() && r.pair_id() == base_pair_id
                                        })
                                )
                            {
                                roles.insert(*jvid, ArgMaxRole::IdxUpdated(new_pair_id));
                                saw_idx = true;
                            } else {
                                return Err(());
                            }
                        }
                        if !saw_val || !saw_idx {
                            return Err(());
                        }
                        pair_prov.insert(
                            new_pair_id,
                            PairProvenance::ArgMaxUpdate {
                                parent: base_pair_id,
                                cand: cand_expr,
                                proven_bounds: prune_bounds.to_vec(),
                            },
                        );
                    } else if let Some((bound_expr, compared_val_vid)) = prune_guard {
                        if in_tainted_if || !else_block.stmts.is_empty() {
                            return Err(());
                        }
                        let Some(base_pair_id) = roles
                            .get(&compared_val_vid)
                            .filter(|r| r.is_val())
                            .map(|r| r.pair_id())
                        else {
                            return Err(());
                        };
                        let mut nested_bounds = prune_bounds.to_vec();
                        nested_bounds.push(bound_expr.clone());
                        let mut then_roles = roles.clone();
                        let mut then_cmps = cmp_defs.clone();
                        let mut then_neg_infs = neg_inf_defs.clone();
                        let mut then_prunes = prune_defs.clone();
                        let mut then_defs = let_defs.clone();
                        let mut then_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            then_block,
                            &mut then_roles,
                            &mut then_cmps,
                            &mut then_neg_infs,
                            &mut then_prunes,
                            &mut then_defs,
                            &mut then_tainted,
                            &nested_bounds,
                            false,
                            math_profile,
                            next_pair_id,
                            pair_prov,
                            prune_certs,
                        )?;
                        let mut val_join: Option<(ValId, u32)> = None;
                        let mut idx_join: Option<(ValId, u32)> = None;
                        for (param, then_yld, else_yld) in joins {
                            let (
                                RegionParam::Scalar(jvid, jdtype),
                                RegionValue::Scalar(t_expr, _),
                                RegionValue::Scalar(e_expr, _),
                            ) = (param, then_yld, else_yld)
                            else {
                                return Err(());
                            };
                            let t_mentions = expr_mentions_map(t_expr, &then_roles);
                            let e_mentions = expr_mentions_map(e_expr, roles);
                            if !t_mentions && !e_mentions {
                                tainted.insert(*jvid);
                                continue;
                            }
                            if *jdtype == DType::F32
                                && val_join.is_none()
                                && matches!(e_expr, PureExpr::Val(ev) if *ev == compared_val_vid)
                            {
                                let PureExpr::Val(tv) = t_expr else {
                                    return Err(());
                                };
                                let Some(&ArgMaxRole::ValUpdated(t_pair)) = then_roles.get(tv)
                                else {
                                    return Err(());
                                };
                                val_join = Some((*jvid, t_pair));
                            } else if *jdtype == DType::I32
                                && idx_join.is_none()
                                && matches!(
                                    e_expr,
                                    PureExpr::Val(ev)
                                        if roles.get(ev).is_some_and(|r| {
                                            r.is_idx() && r.pair_id() == base_pair_id
                                        })
                                )
                            {
                                let PureExpr::Val(tv) = t_expr else {
                                    return Err(());
                                };
                                let Some(&ArgMaxRole::IdxUpdated(t_pair)) = then_roles.get(tv)
                                else {
                                    return Err(());
                                };
                                idx_join = Some((*jvid, t_pair));
                            } else {
                                return Err(());
                            }
                        }
                        let (Some((vj, vp)), Some((ij, ip))) = (val_join, idx_join) else {
                            return Err(());
                        };
                        if vp != ip {
                            return Err(());
                        }
                        let mut visited = HashSet::new();
                        let Some(guarded_candidates) = prove_pair_candidates_le_bound(
                            vp,
                            base_pair_id,
                            &bound_expr,
                            pair_prov,
                            &then_defs,
                            math_profile,
                            &mut visited,
                        ) else {
                            return Err(());
                        };
                        let Some(cert) =
                            PruneCert::verify(then_block, math_profile, guarded_candidates, true)
                        else {
                            return Err(());
                        };
                        prune_certs.push(cert);
                        *next_pair_id += 1;
                        let new_pair_id = *next_pair_id;
                        pair_prov.insert(new_pair_id, PairProvenance::PruneCommit { inner: vp });
                        roles.insert(vj, ArgMaxRole::ValUpdated(new_pair_id));
                        roles.insert(ij, ArgMaxRole::IdxUpdated(new_pair_id));
                    } else {
                        if expr_mentions_map(cond, roles) {
                            return Err(());
                        }
                        let cond_tainted = in_tainted_if || expr_mentions_set(cond, tainted);
                        let mut then_roles = roles.clone();
                        let mut then_cmps = cmp_defs.clone();
                        let mut then_neg_infs = neg_inf_defs.clone();
                        let mut then_prunes = prune_defs.clone();
                        let mut then_defs = let_defs.clone();
                        let mut then_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            then_block,
                            &mut then_roles,
                            &mut then_cmps,
                            &mut then_neg_infs,
                            &mut then_prunes,
                            &mut then_defs,
                            &mut then_tainted,
                            prune_bounds,
                            cond_tainted,
                            math_profile,
                            next_pair_id,
                            pair_prov,
                            prune_certs,
                        )?;
                        let mut else_roles = roles.clone();
                        let mut else_cmps = cmp_defs.clone();
                        let mut else_neg_infs = neg_inf_defs.clone();
                        let mut else_prunes = prune_defs.clone();
                        let mut else_defs = let_defs.clone();
                        let mut else_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            else_block,
                            &mut else_roles,
                            &mut else_cmps,
                            &mut else_neg_infs,
                            &mut else_prunes,
                            &mut else_defs,
                            &mut else_tainted,
                            prune_bounds,
                            cond_tainted,
                            math_profile,
                            next_pair_id,
                            pair_prov,
                            prune_certs,
                        )?;
                        // Generic `If` joins must transition `(val, idx)` together
                        // under the exact same branch pair IDs (`mwbngh #2`).
                        let mut val_diff_join: Option<(ValId, u32, u32)> = None;
                        let mut idx_diff_join: Option<(ValId, u32, u32)> = None;
                        for (param, then_yld, else_yld) in joins {
                            let (
                                RegionParam::Scalar(jvid, _),
                                RegionValue::Scalar(t_expr, _),
                                RegionValue::Scalar(e_expr, _),
                            ) = (param, then_yld, else_yld)
                            else {
                                return Err(());
                            };
                            let t_mentions = expr_mentions_map(t_expr, &then_roles);
                            let e_mentions = expr_mentions_map(e_expr, &else_roles);
                            if !t_mentions && !e_mentions {
                                if cond_tainted
                                    || expr_mentions_set(t_expr, &then_tainted)
                                    || expr_mentions_set(e_expr, &else_tainted)
                                {
                                    tainted.insert(*jvid);
                                }
                                continue;
                            }
                            if cond_tainted
                                || expr_mentions_set(t_expr, &then_tainted)
                                || expr_mentions_set(e_expr, &else_tainted)
                            {
                                return Err(());
                            }
                            let (PureExpr::Val(tv), PureExpr::Val(ev)) = (t_expr, e_expr) else {
                                return Err(());
                            };
                            let (Some(&tr), Some(&er)) = (then_roles.get(tv), else_roles.get(ev))
                            else {
                                return Err(());
                            };
                            if tr.is_val() && er.is_val() {
                                if tr == er {
                                    roles.insert(*jvid, tr);
                                } else {
                                    if val_diff_join.is_some() {
                                        return Err(());
                                    }
                                    val_diff_join = Some((*jvid, tr.pair_id(), er.pair_id()));
                                }
                            } else if tr.is_idx() && er.is_idx() {
                                if tr == er {
                                    roles.insert(*jvid, tr);
                                } else {
                                    if idx_diff_join.is_some() {
                                        return Err(());
                                    }
                                    idx_diff_join = Some((*jvid, tr.pair_id(), er.pair_id()));
                                }
                            } else {
                                return Err(());
                            }
                        }
                        match (val_diff_join, idx_diff_join) {
                            (None, None) => {}
                            (Some((vj, vt, ve)), Some((ij, it, ie))) if vt == it && ve == ie => {
                                *next_pair_id += 1;
                                let new_pair_id = *next_pair_id;
                                pair_prov.insert(
                                    new_pair_id,
                                    PairProvenance::Join {
                                        left: vt,
                                        right: ve,
                                    },
                                );
                                roles.insert(vj, ArgMaxRole::ValUpdated(new_pair_id));
                                roles.insert(ij, ArgMaxRole::IdxUpdated(new_pair_id));
                            }
                            _ => return Err(()),
                        }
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
                    if sym_expr_mentions_map(start, roles)
                        || sym_expr_mentions_map(end, roles)
                        || sym_expr_mentions_map(step, roles)
                    {
                        return Err(());
                    }
                    let trip_tainted = in_tainted_if
                        || sym_expr_mentions_set(start, tainted)
                        || sym_expr_mentions_set(end, tainted)
                        || sym_expr_mentions_set(step, tainted);
                    let mut carry_tainted = vec![trip_tainted; carries.len()];
                    for (i, (_, _, init, _)) in carries.iter().enumerate() {
                        if expr_mentions_map(init, roles) {
                            return Err(());
                        }
                        if expr_mentions_set(init, tainted) {
                            carry_tainted[i] = true;
                        }
                    }
                    loop {
                        let mut inner_roles = roles.clone();
                        let mut inner_cmps = cmp_defs.clone();
                        let mut inner_neg_infs = neg_inf_defs.clone();
                        let mut inner_prunes = prune_defs.clone();
                        let mut inner_defs = let_defs.clone();
                        let mut inner_tainted = tainted.clone();
                        for (i, (cv, _, _, _)) in carries.iter().enumerate() {
                            if carry_tainted[i] {
                                inner_tainted.insert(*cv);
                            }
                        }
                        let before_len = inner_roles.len();
                        walk_block(
                            loop_axis,
                            body,
                            &mut inner_roles,
                            &mut inner_cmps,
                            &mut inner_neg_infs,
                            &mut inner_prunes,
                            &mut inner_defs,
                            &mut inner_tainted,
                            prune_bounds,
                            trip_tainted,
                            math_profile,
                            next_pair_id,
                            pair_prov,
                            prune_certs,
                        )?;
                        if inner_roles.len() != before_len {
                            return Err(());
                        }
                        let mut changed = false;
                        for (i, (_, _, _, next)) in carries.iter().enumerate() {
                            if expr_mentions_map(next, &inner_roles) {
                                return Err(());
                            }
                            if !carry_tainted[i] && expr_mentions_set(next, &inner_tainted) {
                                carry_tainted[i] = true;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    for (i, (cv, _, _, _)) in carries.iter().enumerate() {
                        if carry_tainted[i] {
                            tainted.insert(*cv);
                        }
                    }
                }
                Stmt::While { .. }
                | Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => return Err(()),
            }
        }
        Ok(())
    }

    let mut roles = HashMap::new();
    roles.insert(val_vid, ArgMaxRole::ValIdentity);
    roles.insert(idx_vid, ArgMaxRole::IdxIdentity);
    let mut cmp_defs = HashMap::new();
    let mut neg_inf_defs = HashMap::new();
    let mut prune_defs = HashMap::new();
    let mut let_defs = HashMap::new();
    let mut tainted = other_carries.clone();
    let mut next_pair_id = 0u32;
    let mut pair_prov = HashMap::new();
    pair_prov.insert(0, PairProvenance::Identity);
    let mut prune_certs = Vec::new();
    walk_block(
        loop_axis,
        body,
        &mut roles,
        &mut cmp_defs,
        &mut neg_inf_defs,
        &mut prune_defs,
        &mut let_defs,
        &mut tainted,
        &[],
        false,
        math_profile,
        &mut next_pair_id,
        &mut pair_prov,
        &mut prune_certs,
    )
    .ok()?;
    let matched = match (val_next, idx_next) {
        (PureExpr::Val(vv), PureExpr::Val(iv)) => matches!(
            (roles.get(vv), roles.get(iv)),
            (
                Some(&ArgMaxRole::ValUpdated(vp)),
                Some(&ArgMaxRole::IdxUpdated(ip))
            ) if vp == ip
        ),
        _ => false,
    };
    matched.then_some((law, prune_certs))
}

/// Verify a paired bit-exact first-match carry `(found_vid: I32, idx_vid: I32)`
/// and construct its [`AdmittedFoldLaw`].
///
/// Because `loop_axis` advances with strictly positive step, each thread's
/// strided scan finds its smallest matching index, and reducing across the CTA
/// via unsigned `min` over `select(found != 0, idx, u32::MAX)` is bit-exact
/// with the serial loop (even under `ReductionOrder::Exact`).
#[allow(clippy::too_many_arguments)]
fn verify_first_match_pair_fold(
    loop_axis: AxisId,
    body: &Block,
    found_vid: ValId,
    idx_vid: ValId,
    found_next: &PureExpr,
    idx_next: &PureExpr,
    math_profile: FoldMathProfile,
    other_carries: &HashSet<ValId>,
) -> Option<AdmittedFoldLaw> {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FirstMatchRole {
        FoundIdentity,
        FoundUpdated(u32),
        IdxIdentity,
        IdxUpdated(u32),
    }
    impl FirstMatchRole {
        fn is_found(self) -> bool {
            matches!(self, Self::FoundIdentity | Self::FoundUpdated(_))
        }
        fn is_idx(self) -> bool {
            matches!(self, Self::IdxIdentity | Self::IdxUpdated(_))
        }
        fn pair_id(self) -> u32 {
            match self {
                Self::FoundIdentity | Self::IdxIdentity => 0,
                Self::FoundUpdated(id) | Self::IdxUpdated(id) => id,
            }
        }
    }

    fn is_const_i32_zero(expr: &PureExpr) -> bool {
        matches!(expr, PureExpr::Const(ReferenceScalar::I32(0)))
    }

    fn match_found_is_zero(
        expr: &PureExpr,
        roles: &HashMap<ValId, FirstMatchRole>,
    ) -> Option<ValId> {
        let PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs,
            rhs,
            ..
        } = expr
        else {
            return None;
        };
        if let PureExpr::Val(v) = lhs.as_ref() {
            if is_const_i32_zero(rhs) && roles.get(v).is_some_and(|r| r.is_found()) {
                return Some(*v);
            }
        }
        if let PureExpr::Val(v) = rhs.as_ref() {
            if is_const_i32_zero(lhs) && roles.get(v).is_some_and(|r| r.is_found()) {
                return Some(*v);
            }
        }
        None
    }

    fn match_first_match_cond(
        expr: &PureExpr,
        roles: &HashMap<ValId, FirstMatchRole>,
        found_zero_defs: &HashMap<ValId, ValId>,
        tainted: &HashSet<ValId>,
    ) -> Option<ValId> {
        let PureExpr::Binary {
            op: PureBinaryOp::LogicalAnd,
            lhs,
            rhs,
            ..
        } = expr
        else {
            return None;
        };
        let side_is_found_zero = |e: &PureExpr| -> Option<ValId> {
            match_found_is_zero(e, roles).or_else(|| {
                if let PureExpr::Val(v) = e {
                    found_zero_defs.get(v).copied()
                } else {
                    None
                }
            })
        };
        let side_is_pure_pred = |e: &PureExpr| -> bool {
            !expr_mentions_map(e, roles)
                && !expr_mentions_set(e, tainted)
                && !matches!(e, PureExpr::Val(v) if found_zero_defs.contains_key(v))
        };
        if let Some(fvid) = side_is_found_zero(lhs) {
            if side_is_pure_pred(rhs) {
                return Some(fvid);
            }
        }
        if let Some(fvid) = side_is_found_zero(rhs) {
            if side_is_pure_pred(lhs) {
                return Some(fvid);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_block(
        loop_axis: AxisId,
        block: &Block,
        roles: &mut HashMap<ValId, FirstMatchRole>,
        found_zero_defs: &mut HashMap<ValId, ValId>,
        cond_defs: &mut HashMap<ValId, ValId>,
        let_defs: &mut HashMap<ValId, PureExpr>,
        tainted: &mut HashSet<ValId>,
        in_tainted_if: bool,
        next_pair_id: &mut u32,
    ) -> Result<(), ()> {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    if let Some(fvid) = match_found_is_zero(expr, roles) {
                        if in_tainted_if {
                            return Err(());
                        }
                        found_zero_defs.insert(*dst, fvid);
                        tainted.insert(*dst);
                    } else if let Some(fvid) =
                        match_first_match_cond(expr, roles, found_zero_defs, tainted)
                    {
                        if in_tainted_if {
                            return Err(());
                        }
                        cond_defs.insert(*dst, fvid);
                        tainted.insert(*dst);
                    } else if expr_mentions_map(expr, roles) {
                        if let PureExpr::Val(v) = expr {
                            if let Some(&r) = roles.get(v) {
                                roles.insert(*dst, r);
                                continue;
                            }
                        }
                        return Err(());
                    } else if in_tainted_if || expr_mentions_set(expr, tainted) {
                        if !expr_mentions_set(expr, tainted)
                            && expr_is_loop_axis(expr, loop_axis, let_defs, 0)
                        {
                            let_defs.insert(*dst, expr.clone());
                        }
                        tainted.insert(*dst);
                    } else {
                        let_defs.insert(*dst, expr.clone());
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    if expr_mentions_map(lhs, roles) || expr_mentions_map(rhs, roles) {
                        return Err(());
                    }
                    if in_tainted_if
                        || expr_mentions_set(lhs, tainted)
                        || expr_mentions_set(rhs, tainted)
                    {
                        tainted.insert(*dst);
                    }
                }
                Stmt::Load { dst, indices, .. } => {
                    if indices.iter().any(|ix| expr_mentions_map(ix, roles)) {
                        return Err(());
                    }
                    if in_tainted_if || indices.iter().any(|ix| expr_mentions_set(ix, tainted)) {
                        tainted.insert(*dst);
                    }
                }
                Stmt::Store { .. }
                | Stmt::Check { .. }
                | Stmt::While { .. }
                | Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::Return { .. } => return Err(()),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    let fm_cond = match_first_match_cond(cond, roles, found_zero_defs, tainted)
                        .or_else(|| {
                            if let PureExpr::Val(cv) = cond {
                                cond_defs.get(cv).copied()
                            } else {
                                None
                            }
                        });
                    if let Some(compared_found_vid) = fm_cond {
                        if in_tainted_if {
                            return Err(());
                        }
                        let Some(base_pair_id) = roles
                            .get(&compared_found_vid)
                            .filter(|r| r.is_found())
                            .map(|r| r.pair_id())
                        else {
                            return Err(());
                        };
                        let mut then_roles = roles.clone();
                        let mut then_fz = found_zero_defs.clone();
                        let mut then_cd = cond_defs.clone();
                        let mut then_defs = let_defs.clone();
                        let mut then_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            then_block,
                            &mut then_roles,
                            &mut then_fz,
                            &mut then_cd,
                            &mut then_defs,
                            &mut then_tainted,
                            true,
                            next_pair_id,
                        )?;
                        let mut else_roles = roles.clone();
                        let mut else_fz = found_zero_defs.clone();
                        let mut else_cd = cond_defs.clone();
                        let mut else_defs = let_defs.clone();
                        let mut else_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            else_block,
                            &mut else_roles,
                            &mut else_fz,
                            &mut else_cd,
                            &mut else_defs,
                            &mut else_tainted,
                            true,
                            next_pair_id,
                        )?;
                        *next_pair_id += 1;
                        let new_pair_id = *next_pair_id;
                        let mut saw_found = false;
                        let mut saw_idx = false;
                        for (param, then_yld, else_yld) in joins {
                            let (
                                RegionParam::Scalar(jvid, jdtype),
                                RegionValue::Scalar(t_expr, _),
                                RegionValue::Scalar(e_expr, _),
                            ) = (param, then_yld, else_yld)
                            else {
                                return Err(());
                            };
                            let t_mentions = expr_mentions_map(t_expr, &then_roles);
                            let e_mentions = expr_mentions_map(e_expr, &else_roles);
                            if !t_mentions && !e_mentions {
                                tainted.insert(*jvid);
                                continue;
                            }
                            if *jdtype == DType::I32
                                && !saw_found
                                && !t_mentions
                                && is_const_i32_one(t_expr)
                                && matches!(e_expr, PureExpr::Val(ev) if *ev == compared_found_vid)
                            {
                                roles.insert(*jvid, FirstMatchRole::FoundUpdated(new_pair_id));
                                saw_found = true;
                            } else if *jdtype == DType::I32
                                && !saw_idx
                                && !t_mentions
                                && expr_is_loop_axis(t_expr, loop_axis, &then_defs, 0)
                                && matches!(
                                    e_expr,
                                    PureExpr::Val(ev)
                                        if else_roles.get(ev).is_some_and(|r| {
                                            r.is_idx() && r.pair_id() == base_pair_id
                                        })
                                )
                            {
                                roles.insert(*jvid, FirstMatchRole::IdxUpdated(new_pair_id));
                                saw_idx = true;
                            } else {
                                return Err(());
                            }
                        }
                        if !saw_found || !saw_idx {
                            return Err(());
                        }
                    } else {
                        if expr_mentions_map(cond, roles) {
                            return Err(());
                        }
                        let cond_tainted = in_tainted_if || expr_mentions_set(cond, tainted);
                        let mut then_roles = roles.clone();
                        let mut then_fz = found_zero_defs.clone();
                        let mut then_cd = cond_defs.clone();
                        let mut then_defs = let_defs.clone();
                        let mut then_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            then_block,
                            &mut then_roles,
                            &mut then_fz,
                            &mut then_cd,
                            &mut then_defs,
                            &mut then_tainted,
                            cond_tainted,
                            next_pair_id,
                        )?;
                        let mut else_roles = roles.clone();
                        let mut else_fz = found_zero_defs.clone();
                        let mut else_cd = cond_defs.clone();
                        let mut else_defs = let_defs.clone();
                        let mut else_tainted = tainted.clone();
                        walk_block(
                            loop_axis,
                            else_block,
                            &mut else_roles,
                            &mut else_fz,
                            &mut else_cd,
                            &mut else_defs,
                            &mut else_tainted,
                            cond_tainted,
                            next_pair_id,
                        )?;
                        for (param, then_yld, else_yld) in joins {
                            let (
                                RegionParam::Scalar(jvid, _),
                                RegionValue::Scalar(t_expr, _),
                                RegionValue::Scalar(e_expr, _),
                            ) = (param, then_yld, else_yld)
                            else {
                                continue;
                            };
                            let t_mentions = expr_mentions_map(t_expr, &then_roles);
                            let e_mentions = expr_mentions_map(e_expr, &else_roles);
                            if !t_mentions && !e_mentions {
                                if cond_tainted
                                    || expr_mentions_set(t_expr, &then_tainted)
                                    || expr_mentions_set(e_expr, &else_tainted)
                                {
                                    tainted.insert(*jvid);
                                }
                                continue;
                            }
                            return Err(());
                        }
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
                    if sym_expr_mentions_map(start, roles)
                        || sym_expr_mentions_map(end, roles)
                        || sym_expr_mentions_map(step, roles)
                    {
                        return Err(());
                    }
                    let trip_tainted = in_tainted_if
                        || sym_expr_mentions_set(start, tainted)
                        || sym_expr_mentions_set(end, tainted)
                        || sym_expr_mentions_set(step, tainted);
                    let mut carry_tainted = vec![trip_tainted; carries.len()];
                    for (i, (_, _, init, _)) in carries.iter().enumerate() {
                        if expr_mentions_map(init, roles) {
                            return Err(());
                        }
                        if expr_mentions_set(init, tainted) {
                            carry_tainted[i] = true;
                        }
                    }
                    loop {
                        let mut inner_roles = roles.clone();
                        let mut inner_fz = found_zero_defs.clone();
                        let mut inner_cd = cond_defs.clone();
                        let mut inner_defs = let_defs.clone();
                        let mut inner_tainted = tainted.clone();
                        for (i, (cv, _, _, _)) in carries.iter().enumerate() {
                            if carry_tainted[i] {
                                inner_tainted.insert(*cv);
                            }
                        }
                        let before_len = inner_roles.len();
                        walk_block(
                            loop_axis,
                            body,
                            &mut inner_roles,
                            &mut inner_fz,
                            &mut inner_cd,
                            &mut inner_defs,
                            &mut inner_tainted,
                            trip_tainted,
                            next_pair_id,
                        )?;
                        if inner_roles.len() != before_len {
                            return Err(());
                        }
                        let mut changed = false;
                        for (i, (_, _, _, next)) in carries.iter().enumerate() {
                            if expr_mentions_map(next, &inner_roles) {
                                return Err(());
                            }
                            if !carry_tainted[i] && expr_mentions_set(next, &inner_tainted) {
                                carry_tainted[i] = true;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    for (i, (cv, _, _, _)) in carries.iter().enumerate() {
                        if carry_tainted[i] {
                            tainted.insert(*cv);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    let mut roles = HashMap::new();
    roles.insert(found_vid, FirstMatchRole::FoundIdentity);
    roles.insert(idx_vid, FirstMatchRole::IdxIdentity);
    let mut found_zero_defs = HashMap::new();
    let mut cond_defs = HashMap::new();
    let mut let_defs = HashMap::new();
    let mut tainted = other_carries.clone();
    let mut next_pair_id = 0u32;
    walk_block(
        loop_axis,
        body,
        &mut roles,
        &mut found_zero_defs,
        &mut cond_defs,
        &mut let_defs,
        &mut tainted,
        false,
        &mut next_pair_id,
    )
    .ok()?;
    if expr_mentions_set(found_next, &tainted) || expr_mentions_set(idx_next, &tainted) {
        return None;
    }
    let found_pair = match found_next {
        PureExpr::Val(v) => match roles.get(v) {
            Some(FirstMatchRole::FoundUpdated(id)) => Some(*id),
            _ => None,
        },
        _ => None,
    };
    let idx_pair = match idx_next {
        PureExpr::Val(v) => match roles.get(v) {
            Some(FirstMatchRole::IdxUpdated(id)) => Some(*id),
            _ => None,
        },
        _ => None,
    };
    matches!((found_pair, idx_pair), (Some(f_id), Some(i_id)) if f_id == i_id)
        .then(|| AdmittedFoldLaw::first_match_pair(math_profile))
}

fn tensors_may_alias(
    a: TensorId,
    b: TensorId,
    tensor_storages: &HashMap<TensorId, seismic_loop_ir::StorageId>,
) -> bool {
    if a == b {
        return true;
    }
    match (tensor_storages.get(&a), tensor_storages.get(&b)) {
        (Some(sa), Some(sb)) => sa == sb,
        // Unknown storage falls back conservatively to aliased.
        _ => true,
    }
}

fn block_has_unsafe_reduction_side_effect(
    block: &Block,
    loop_axis: AxisId,
    reduction_order: ReductionOrder,
    ctx: &LoweringContext,
) -> bool {
    fn store_is_self_injective(
        tensor: TensorId,
        indices: &[PureExpr],
        loop_axis: AxisId,
        body_defined_vals: &HashSet<ValId>,
        inner_axes: &HashSet<AxisId>,
        ctx: &LoweringContext,
    ) -> bool {
        // Require `loop_axis` to appear as a bare `PureExpr::Axis(loop_axis)` in
        // EXACTLY ONE dimension `d_ax`, and forbid any other dimension from
        // mentioning `loop_axis` or any value defined inside the loop body
        // (e.g. `dst[i, 1 - i]` or `let j = 1 - i; dst[i, j]`).
        let mut axis_dim: Option<usize> = None;
        let mut other_dim_varies_inner = false;
        for (d, ix) in indices.iter().enumerate() {
            if matches!(ix, PureExpr::Axis(ax) if *ax == loop_axis) {
                if axis_dim.is_some() {
                    return false;
                }
                axis_dim = Some(d);
            } else {
                if super::expr_mentions_axis(ix, loop_axis)
                    || expr_mentions_set(ix, body_defined_vals)
                {
                    return false;
                }
                if inner_axes.iter().any(|&ia| super::expr_mentions_axis(ix, ia)) {
                    other_dim_varies_inner = true;
                }
            }
        }
        let Some(d_ax) = axis_dim else {
            return false;
        };
        // Dynamic stride on `d_ax` (or on any dim when an inner loop varies another
        // dim) could be zero or alias across dimensions.
        if ctx.abi.stride_params.contains_key(&(tensor, d_ax)) {
            return false;
        }
        if other_dim_varies_inner && ctx.abi.stride_params.keys().any(|(t, _)| *t == tensor) {
            return false;
        }
        // Static stride check: `d_ax` must have a strictly positive stride, and if
        // another dimension varies across an inner loop, custom non-row-major
        // strides (such as `[1, 1]`) are rejected unless proven non-aliasing.
        if let Some(strides) = ctx.abi.tensor_strides.get(&tensor) {
            if !matches!(strides.get(d_ax), Some(SymExpr::Const(s)) if *s > 0) {
                return false;
            }
            if other_dim_varies_inner {
                let Some(extents) = ctx.abi.tensor_extents.get(&tensor) else {
                    return false;
                };
                if strides.len() != indices.len() || extents.len() != indices.len() {
                    return false;
                }
                let mut expected: i64 = 1;
                for dim in (0..indices.len()).rev() {
                    let Some(SymExpr::Const(st)) = strides.get(dim) else {
                        return false;
                    };
                    if *st < expected {
                        return false;
                    }
                    let Some(SymExpr::Const(ext)) = extents.get(dim) else {
                        return false;
                    };
                    if *ext <= 0 {
                        return false;
                    }
                    expected = st.saturating_mul(*ext);
                }
            }
        }
        true
    }

    fn collect_rw_and_check_effects<'a>(
        block: &'a Block,
        loop_axis: AxisId,
        ctx: &LoweringContext,
        body_defined_vals: &mut HashSet<ValId>,
        inner_axes: &mut HashSet<AxisId>,
        stores: &mut Vec<(TensorId, &'a [PureExpr])>,
        read: &mut HashSet<TensorId>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::Return { .. }
                | Stmt::While { .. } => return true,
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    if !store_is_self_injective(
                        *tensor,
                        indices,
                        loop_axis,
                        body_defined_vals,
                        inner_axes,
                        ctx,
                    ) {
                        return true;
                    }
                    stores.push((*tensor, indices.as_slice()));
                }
                Stmt::Load { dst, tensor, .. } => {
                    read.insert(*tensor);
                    body_defined_vals.insert(*dst);
                }
                Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } => {
                    body_defined_vals.insert(*dst);
                }
                Stmt::For {
                    axis,
                    carries,
                    body,
                    ..
                } => {
                    let inserted_ax = inner_axes.insert(*axis);
                    for (cv, _, _, _) in carries {
                        body_defined_vals.insert(*cv);
                    }
                    let bad = collect_rw_and_check_effects(
                        body,
                        loop_axis,
                        ctx,
                        body_defined_vals,
                        inner_axes,
                        stores,
                        read,
                    );
                    if inserted_ax {
                        inner_axes.remove(axis);
                    }
                    if bad {
                        return true;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    if collect_rw_and_check_effects(
                        then_block,
                        loop_axis,
                        ctx,
                        body_defined_vals,
                        inner_axes,
                        stores,
                        read,
                    ) || collect_rw_and_check_effects(
                        else_block,
                        loop_axis,
                        ctx,
                        body_defined_vals,
                        inner_axes,
                        stores,
                        read,
                    ) {
                        return true;
                    }
                    for (rp, _, _) in joins {
                        if let RegionParam::Scalar(v, _) = *rp {
                            body_defined_vals.insert(v);
                        }
                    }
                }
                Stmt::Check { .. } => {}
            }
        }
        false
    }

    fn block_loads_axis_as_last_dim_rank2(block: &Block, axis: AxisId) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Load { indices, .. }
                    if indices.len() >= 2
                        && matches!(indices.last(), Some(PureExpr::Axis(a)) if *a == axis) =>
                {
                    return true;
                }
                Stmt::For { body, .. } => {
                    if block_loads_axis_as_last_dim_rank2(body, axis) {
                        return true;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if block_loads_axis_as_last_dim_rank2(then_block, axis)
                        || block_loads_axis_as_last_dim_rank2(else_block, axis)
                    {
                        return true;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if block_loads_axis_as_last_dim_rank2(cond_block, axis)
                        || block_loads_axis_as_last_dim_rank2(body, axis)
                    {
                        return true;
                    }
                }
                Stmt::Load { .. }
                | Stmt::Let { .. }
                | Stmt::DivRem { .. }
                | Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
        false
    }

    let mut stores: Vec<(TensorId, &[PureExpr])> = Vec::new();
    let mut read = HashSet::new();
    let mut body_defined_vals = HashSet::new();
    let mut inner_axes = HashSet::new();
    if collect_rw_and_check_effects(
        block,
        loop_axis,
        ctx,
        &mut body_defined_vals,
        &mut inner_axes,
        &mut stores,
        &mut read,
    ) {
        return true;
    }
    // Reject any written tensor that may alias any read tensor (prevents
    // loop-carried RAW/WAR hazards across parallel CTA lanes, including
    // aliased views sharing a StorageId or tensors with unknown storage).
    if stores
        .iter()
        .any(|(w, _)| read.iter().any(|r| tensors_may_alias(*w, *r, &ctx.index.tensor_storages())))
    {
        return true;
    }
    // Prove pairwise cross-iteration WAW disjointness across every pair of
    // store sites targeting the same (or possibly aliased) StorageId:
    // both stores must target the exact same TensorId view and place bare
    // `loop_axis` at the exact same index position with identical remaining
    // index expressions (so `i != j` is always disjoint and `i == j` stays
    // in program order on the same thread).
    for i in 0..stores.len() {
        let (w1, idx1) = stores[i];
        for &(w2, idx2) in &stores[i + 1..] {
            if tensors_may_alias(w1, w2, &ctx.index.tensor_storages()) {
                let same_disjoint_site = w1 == w2 && idx1 == idx2;
                if !same_disjoint_site {
                    return true;
                }
            }
        }
    }
    // When the outer loop has stores (e.g. `for s in 0..S { for h in 0..H { ... } inv[s] = ... }`),
    // prefer parallelizing an unconditional inner pure carry reduction over a contiguous
    // last-dim load axis (`h`) rather than splitting the outer non-contiguous axis (`s`).
    if !stores.is_empty() {
        for (_, stmt) in &block.stmts {
            if let Stmt::For {
                axis: inner_ax,
                end: inner_end,
                step: inner_step,
                carries: inner_carries,
                body: inner_body,
                ..
            } = stmt
            {
                if !inner_carries.is_empty()
                    && !matches!(inner_end, SymExpr::Const(1))
                    && !block_has_store(inner_body)
                    && block_loads_axis_as_last_dim_rank2(inner_body, *inner_ax)
                    && detect_multi_carry_reduction(
                        *inner_ax,
                        inner_step,
                        inner_body,
                        inner_carries,
                        reduction_order,
                        ctx,
                    )
                    .is_some()
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Verify an ordered `Stmt::For` fold and produce ONE self-contained
/// [`VerifiedFoldPlan`] (or `None` if any carry or side effect cannot be proved
/// sound under `math_profile`).
///
/// Structural separation: all semantic fold-law verification, alias/effect
/// verification, and typed [`PruneCert`] discharging happen exclusively here;
/// lowering consumes [`VerifiedFoldPlan`] mechanically.
pub(super) fn verify_ordered_fold(
    loop_axis: AxisId,
    step: &SymExpr,
    body: &Block,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    math_profile: FoldMathProfile,
    ctx: &LoweringContext,
) -> Option<VerifiedFoldPlan> {
    if carries.is_empty()
        || block_has_unsafe_reduction_side_effect(
            body,
            loop_axis,
            math_profile.reduction_order,
            ctx,
        )
    {
        return None;
    }
    let mut claimed = vec![false; carries.len()];
    let mut verified_carries = Vec::new();

    // 1. Verify independent scalar fold carries.
    for i in 0..carries.len() {
        let (vid, dtype, init, next) = &carries[i];
        let others: HashSet<ValId> = carries
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, (v, _, _, _))| *v)
            .collect();
        if let Some(law) = verify_scalar_fold_carry(
            body,
            *vid,
            *dtype,
            Some(init),
            Some(ctx.index.val_defs()),
            next,
            math_profile,
            &others,
        ) {
            claimed[i] = true;
            verified_carries.push(VerifiedFoldCarry {
                carry_indices: vec![i],
                law,
                prune_certs: Vec::new(),
            });
        }
    }

    // 2. Verify coupled ordinal-dependent fold carries (requires strictly positive
    // step so earliest-iteration ordering matches ascending unsigned `U32` index).
    let step_is_positive = matches!(step, SymExpr::Const(c) if *c > 0);
    if step_is_positive {
        // 2a. Coupled strict-`>` ArgMax `(val: F32, idx: I32)` with optional `PruneCert`s.
        for i in 0..carries.len() {
            if claimed[i] || carries[i].1 != DType::F32 {
                continue;
            }
            for j in 0..carries.len() {
                if claimed[j]
                    || i == j
                    || !matches!(carries[j].1, DType::I32 | DType::U32)
                {
                    continue;
                }
                let others: HashSet<ValId> = carries
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k != i && k != j)
                    .map(|(_, (v, _, _, _))| *v)
                    .collect();
                if let Some((law, prune_certs)) = verify_argmax_pair_fold(
                    loop_axis,
                    body,
                    carries[i].0,
                    carries[j].0,
                    &carries[i].3,
                    &carries[j].3,
                    math_profile,
                    &others,
                ) {
                    claimed[i] = true;
                    claimed[j] = true;
                    verified_carries.push(VerifiedFoldCarry {
                        carry_indices: vec![i, j],
                        law,
                        prune_certs,
                    });
                    break;
                }
            }
        }

        // 2b. Coupled bit-exact FirstMatch `(found: I32, idx: I32)`.
        for i in 0..carries.len() {
            if claimed[i] || carries[i].1 != DType::I32 {
                continue;
            }
            for j in 0..carries.len() {
                if claimed[j]
                    || i == j
                    || !matches!(carries[j].1, DType::I32 | DType::U32)
                {
                    continue;
                }
                let others: HashSet<ValId> = carries
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k != i && k != j)
                    .map(|(_, (v, _, _, _))| *v)
                    .collect();
                if let Some(law) = verify_first_match_pair_fold(
                    loop_axis,
                    body,
                    carries[i].0,
                    carries[j].0,
                    &carries[i].3,
                    &carries[j].3,
                    math_profile,
                    &others,
                ) {
                    claimed[i] = true;
                    claimed[j] = true;
                    verified_carries.push(VerifiedFoldCarry {
                        carry_indices: vec![i, j],
                        law,
                        prune_certs: Vec::new(),
                    });
                    break;
                }
            }
        }
    }

    if claimed.iter().all(|&c| c) && !verified_carries.is_empty() {
        Some(VerifiedFoldPlan {
            math_profile,
            carries: verified_carries,
            has_verified_stores: block_has_store(body),
        })
    } else {
        None
    }
}

/// Compatibility projection returning [`CtaCarryReduction`]s for callers outside
/// `cta_coop.rs` (`reduce.rs`, `mod.rs`), backed by [`verify_ordered_fold`].
pub(super) fn detect_multi_carry_reduction(
    loop_axis: AxisId,
    step: &SymExpr,
    body: &Block,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    reduction_order: ReductionOrder,
    ctx: &LoweringContext,
) -> Option<Vec<CtaCarryReduction>> {
    verify_ordered_fold(
        loop_axis,
        step,
        body,
        carries,
        FoldMathProfile::from_reduction_order(reduction_order),
        ctx,
    )
    .map(|plan| plan.to_cta_carry_reductions())
}

/// Try to lower a `Stmt::For` with one or more reduction carries as a
/// CTA-cooperative block-strided loop followed by CTA-wide tree reduction.
fn block_has_any_load(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::Load { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_any_load(then_block) || block_has_any_load(else_block),
        Stmt::For { body, .. } => block_has_any_load(body),
        Stmt::While {
            cond_block, body, ..
        } => block_has_any_load(cond_block) || block_has_any_load(body),
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    })
}

fn find_v4_f32_global_load<B: SimtBuilder>(
    axis: AxisId,
    step: &SymExpr,
    body: &Block,
    env: &LowerEnv<'_, B>,
) -> Option<(usize, ValId, TensorId, Vec<PureExpr>)> {
    if *step != SymExpr::Const(1) {
        return None;
    }
    let mut found: Option<(usize, ValId, TensorId, Vec<PureExpr>)> = None;
    let mut body_defined_vals: HashSet<ValId> = HashSet::new();
    let mut body_lets: HashMap<ValId, PureExpr> = HashMap::new();
    fn is_direct_axis_expr<'a>(
        mut e: &'a PureExpr,
        axis: AxisId,
        lets: &'a HashMap<ValId, PureExpr>,
    ) -> bool {
        for _ in 0..8 {
            match e {
                PureExpr::Axis(ax) => return *ax == axis,
                // Only strip identity / lossless 32/64-bit integer casts; never
                // strip lossy casts such as `u32(f32(i))`, `u32(u16(i))`, or `bool`.
                PureExpr::Cast { arg, from, to }
                    if matches!(
                        (*from, *to),
                        (DType::U32, DType::U32 | DType::I32 | DType::U64)
                            | (DType::I32, DType::I32 | DType::U32)
                            | (DType::U64, DType::U64)
                    ) =>
                {
                    e = arg;
                }
                PureExpr::Val(v) => {
                    if let Some(next) = lets.get(v) {
                        e = next;
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        false
    }
    for (idx, (_, stmt)) in body.stmts.iter().enumerate() {
        match stmt {
            Stmt::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                if found.is_some()
                    || component.is_some()
                    || *dtype != DType::F32
                    || indices.is_empty()
                {
                    return None;
                }
                if env
                    .ctx
                    .abi.tensor_dtypes
                    .get(tensor)
                    .copied()
                    .unwrap_or(DType::F32)
                    != DType::F32
                    || env
                        .ctx
                        .abi.tensor_formats
                        .get(tensor)
                        .is_some_and(|fmt| fmt.elems_per_block() != 1 || fmt.bytes_per_block() != 4)
                    || env.ctx.abi.tensor_unsupported_reprs.contains_key(tensor)
                    || env.ctx.abi.slab_tensors.contains(tensor)
                    || env.ctx.abi.slab_rows_words.contains_key(tensor)
                    || super::effective_tensor_coherence(env.ctx, *tensor).is_system_coherent()
                {
                    return None;
                }
                if env.shared_override_for_tensor(*tensor).is_some() {
                    return None;
                }
                if let Some(layout) = env
                    .launch_scratch
                    .filter(|_| !env.is_external_tensor(*tensor))
                {
                    if layout.intra_stage_shared_slot_for_tensor(*tensor).is_some() {
                        return None;
                    }
                    if let Some(alloc) = layout.placement_for_tensor(*tensor) {
                        if alloc.shared_slot.is_some()
                            || matches!(
                                alloc.local_forwarding,
                                Some(
                                    seismic_schedule::ScratchTier::Shared
                                        | seismic_schedule::ScratchTier::Registers
                                )
                            )
                        {
                            return None;
                        }
                    }
                }
                let last_dim = indices.len() - 1;
                if !is_direct_axis_expr(&indices[last_dim], axis, &body_lets) {
                    return None;
                }
                if env.ctx.abi.stride_params.contains_key(&(*tensor, last_dim)) {
                    return None;
                }
                if env
                    .ctx
                    .abi.tensor_strides
                    .get(tensor)
                    .and_then(|s| s.get(last_dim))
                    .is_some_and(|st| *st != SymExpr::Const(1))
                {
                    return None;
                }
                if indices[..last_dim].iter().any(|ix| {
                    super::expr_mentions_axis(ix, axis)
                        || expr_mentions_set(ix, &body_defined_vals)
                }) {
                    return None;
                }
                let mut norm_indices = indices.clone();
                norm_indices[last_dim] = PureExpr::Axis(axis);
                found = Some((idx, *dst, *tensor, norm_indices));
                body_defined_vals.insert(*dst);
            }
            Stmt::Let { dst, expr, .. } => {
                body_defined_vals.insert(*dst);
                body_lets.insert(*dst, expr.clone());
            }
            Stmt::DivRem { dst, .. } => {
                body_defined_vals.insert(*dst);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                if block_has_any_load(then_block) || block_has_any_load(else_block) {
                    return None;
                }
                for (rp, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = *rp {
                        body_defined_vals.insert(v);
                    }
                }
            }
            Stmt::For { body: sub, .. } => {
                if block_has_any_load(sub) {
                    return None;
                }
            }
            Stmt::While {
                cond_block,
                body: sub,
                ..
            } => {
                if block_has_any_load(cond_block) || block_has_any_load(sub) {
                    return None;
                }
            }
            Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    found
}

/// Allocate per-thread identity cells strictly from a verified carry's
/// [`AdmittedFoldLaw::identity`] specification.
fn alloc_fold_identity_cells<B: SimtBuilder>(
    b: &B,
    carry: &VerifiedFoldCarry,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    env: &LowerEnv<'_, B>,
    local_cells: &mut [Option<TypedVal<B>>],
) -> Result<(), String> {
    match carry.law.identity {
        FoldIdentityLaw::ScalarZero(DType::F32) => {
            let idx = carry.carry_indices[0];
            let cell = alloc_mutable_cell(b, TypedVal::F32(b.const_f32(0.0)))?;
            env.insert_val(carries[idx].0, cell);
            local_cells[idx] = Some(cell);
        }
        FoldIdentityLaw::F32NegInf => {
            let idx = carry.carry_indices[0];
            let cell = alloc_mutable_cell(b, TypedVal::F32(b.const_f32(f32::NEG_INFINITY)))?;
            env.insert_val(carries[idx].0, cell);
            local_cells[idx] = Some(cell);
        }
        FoldIdentityLaw::F32PosInf => {
            let idx = carry.carry_indices[0];
            let cell = alloc_mutable_cell(b, TypedVal::F32(b.const_f32(f32::INFINITY)))?;
            env.insert_val(carries[idx].0, cell);
            local_cells[idx] = Some(cell);
        }
        FoldIdentityLaw::ScalarZero(DType::I32) => {
            let idx = carry.carry_indices[0];
            let cell = alloc_mutable_cell(b, TypedVal::I32(b.const_u32(0)))?;
            env.insert_val(carries[idx].0, cell);
            local_cells[idx] = Some(cell);
        }
        FoldIdentityLaw::ScalarZero(DType::U32) => {
            let idx = carry.carry_indices[0];
            let cell = alloc_mutable_cell(b, TypedVal::U32(b.const_u32(0)))?;
            env.insert_val(carries[idx].0, cell);
            local_cells[idx] = Some(cell);
        }
        FoldIdentityLaw::ScalarZero(DType::Bool) => {
            let idx = carry.carry_indices[0];
            let cell = alloc_mutable_cell(b, TypedVal::Pred(b.const_pred(false)))?;
            env.insert_val(carries[idx].0, cell);
            local_cells[idx] = Some(cell);
        }
        FoldIdentityLaw::ScalarZero(other) => {
            return Err(format!("unsupported scalar fold identity dtype {other:?}"));
        }
        FoldIdentityLaw::ArgMaxSentinel => {
            let val_idx = carry.carry_indices[0];
            let idx_idx = carry.carry_indices[1];
            let val_cell = alloc_mutable_cell(b, TypedVal::F32(b.const_f32(f32::NEG_INFINITY)))?;
            let idx_init_val = if carries[idx_idx].1 == DType::U32 {
                TypedVal::U32(b.const_u32(u32::MAX))
            } else {
                TypedVal::I32(b.const_u32(u32::MAX))
            };
            let idx_cell = alloc_mutable_cell(b, idx_init_val)?;
            env.insert_val(carries[val_idx].0, val_cell);
            env.insert_val(carries[idx_idx].0, idx_cell);
            local_cells[val_idx] = Some(val_cell);
            local_cells[idx_idx] = Some(idx_cell);
        }
        FoldIdentityLaw::FirstMatchSentinel => {
            let found_idx = carry.carry_indices[0];
            let idx_idx = carry.carry_indices[1];
            let found_cell = alloc_mutable_cell(b, TypedVal::I32(b.const_u32(0)))?;
            let idx_cell = alloc_mutable_cell(b, TypedVal::I32(b.const_u32(0)))?;
            env.insert_val(carries[found_idx].0, found_cell);
            env.insert_val(carries[idx_idx].0, idx_cell);
            local_cells[found_idx] = Some(found_cell);
            local_cells[idx_idx] = Some(idx_cell);
        }
    }
    Ok(())
}

/// Mechanically emit CTA-wide tree reduction, empty-domain/init combination,
/// and cross-launch value publication strictly from [`VerifiedFoldCarry::law`].
fn reduce_and_finalize_fold_carry<B: SimtBuilder>(
    b: &B,
    carry: &VerifiedFoldCarry,
    local_cells: &[TypedVal<B>],
    init_vals: &[TypedVal<B>],
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    env: &LowerEnv<'_, B>,
    smem_synced: bool,
) -> Result<(), String> {
    match carry.law.combine {
        FoldCombineLaw::Sum(_)
        | FoldCombineLaw::Max(_)
        | FoldCombineLaw::Min(_)
        | FoldCombineLaw::BitOrI32
        | FoldCombineLaw::BoolAnyI32 => {
            let carry_idx = carry.carry_indices[0];
            let op = carry
                .law
                .scalar_op()
                .ok_or_else(|| format!("missing scalar op for {:?}", carry.law.combine))?;
            if carries[carry_idx].1 == DType::Bool {
                let lu = match local_cells[carry_idx] {
                    TypedVal::U32(u) | TypedVal::I32(u) => u,
                    TypedVal::Pred(p) => pred_to_u32(b, p),
                    _ => return Err("Bool CTA reduction expected U32/I32/Pred cell".to_string()),
                };
                let iu = match init_vals[carry_idx] {
                    TypedVal::Pred(p) => pred_to_u32(b, p),
                    TypedVal::U32(u) | TypedVal::I32(u) => u,
                    _ => return Err("Bool CTA reduction expected Pred/U32/I32 init".to_string()),
                };
                let reduced = reduce_cta_broadcast(b, TypedVal::I32(lu), op, env, smem_synced)?;
                let TypedVal::I32(red_u) = reduced else {
                    return Err("Bool CTA reduction expected I32 result".to_string());
                };
                let combined_u = b.or_u32(iu, red_u);
                let final_val = TypedVal::Pred(b.cmp_u32(SimtCmp::Ne, combined_u, b.const_u32(0)));
                env.define_val(b, carries[carry_idx].0, final_val)?;
            } else {
                let reduced =
                    reduce_cta_broadcast(b, local_cells[carry_idx], op, env, smem_synced)?;
                let final_val = match carry.law.empty {
                    FoldEmptyPolicy::PreserveInitViaMonoidIdentity => {
                        op.combine(b, init_vals[carry_idx], reduced)?
                    }
                    other => {
                        return Err(format!(
                            "unexpected empty policy {other:?} for scalar fold {:?}",
                            carry.law.combine
                        ));
                    }
                };
                env.define_val(b, carries[carry_idx].0, final_val)?;
            }
        }
        FoldCombineLaw::ArgMaxPairF32I32 => {
            debug_assert_eq!(carry.law.tie, FoldTiePolicy::EarliestOrdinalAtomicPayload);
            debug_assert_eq!(carry.law.nan_policy, FoldNanPolicy::OrderedStrictGtRejectsNan);
            debug_assert_eq!(carry.law.ordinal_ty, FoldOrdinalType::UnsignedU32);
            let val_carry_idx = carry.carry_indices[0];
            let idx_carry_idx = carry.carry_indices[1];
            let (lv, li) = match (local_cells[val_carry_idx], local_cells[idx_carry_idx]) {
                (TypedVal::F32(lv), TypedVal::I32(li) | TypedVal::U32(li)) => (lv, li),
                _ => return Err("ArgMaxPairF32I32 carry type mismatch".to_string()),
            };
            let (iv, ii) = match (init_vals[val_carry_idx], init_vals[idx_carry_idx]) {
                (TypedVal::F32(iv), TypedVal::I32(ii) | TypedVal::U32(ii)) => (iv, ii),
                _ => return Err("ArgMaxPairF32I32 init type mismatch".to_string()),
            };
            let (red_val, red_idx) = reduce_cta_argmax_broadcast(b, lv, li, env, smem_synced)?;
            let red_gt = cmp_f32_ordered(b, SimtCmp::Gt, red_val, iv);
            let take_reduced = if carries[idx_carry_idx].1 == DType::U32 {
                let red_eq = cmp_f32_ordered(b, SimtCmp::Eq, red_val, iv);
                let idx_lt = b.cmp_u32(SimtCmp::Lt, red_idx, ii);
                let tie_win = b.and_pred(red_eq, idx_lt);
                b.cmp_u32(
                    SimtCmp::Ne,
                    b.or_u32(pred_to_u32(b, red_gt), pred_to_u32(b, tie_win)),
                    b.const_u32(0),
                )
            } else {
                red_gt
            };
            let final_val = TypedVal::F32(b.selp_f32(red_val, iv, take_reduced));
            let sel_idx = b.selp_u32(red_idx, ii, take_reduced);
            let final_idx = if carries[idx_carry_idx].1 == DType::U32 {
                TypedVal::U32(sel_idx)
            } else {
                TypedVal::I32(sel_idx)
            };
            env.define_val(b, carries[val_carry_idx].0, final_val)?;
            env.define_val(b, carries[idx_carry_idx].0, final_idx)?;
        }
        FoldCombineLaw::FirstMatchPairI32 => {
            debug_assert_eq!(carry.law.tie, FoldTiePolicy::SmallestOrdinal);
            debug_assert_eq!(carry.law.ordinal_ty, FoldOrdinalType::UnsignedU32);
            let found_carry_idx = carry.carry_indices[0];
            let idx_carry_idx = carry.carry_indices[1];
            let (TypedVal::I32(lf), TypedVal::I32(li)) =
                (local_cells[found_carry_idx], local_cells[idx_carry_idx])
            else {
                return Err("FirstMatchPairI32 carry type mismatch".to_string());
            };
            let (TypedVal::I32(init_f), TypedVal::I32(init_i)) =
                (init_vals[found_carry_idx], init_vals[idx_carry_idx])
            else {
                return Err("FirstMatchPairI32 init type mismatch".to_string());
            };
            let global_encoded = reduce_cta_first_match_broadcast(b, lf, li, env, smem_synced)?;
            let init_is_zero = b.cmp_u32(SimtCmp::Eq, init_f, b.const_u32(0));
            let cta_found = b.cmp_u32(SimtCmp::Ne, global_encoded, b.const_u32(u32::MAX));
            let use_cta = b.and_pred(init_is_zero, cta_found);
            let final_found = TypedVal::I32(b.selp_u32(b.const_u32(1), init_f, use_cta));
            let final_idx = TypedVal::I32(b.selp_u32(global_encoded, init_i, use_cta));
            env.define_val(b, carries[found_carry_idx].0, final_found)?;
            env.define_val(b, carries[idx_carry_idx].0, final_idx)?;
        }
    }
    Ok(())
}

/// Returns `Ok(true)` if lowered, `Ok(false)` if the loop is not an admissible
/// CTA-cooperative carry reduction (caller falls back to sequential lowering).
///
/// Structural separation: calls [`verify_ordered_fold`] once to produce a
/// self-contained [`VerifiedFoldPlan`], then emits warp/CTA-coop code
/// mechanically strictly from that plan.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_lower_cta_coop_carry_for<B: SimtBuilder>(
    b: &B,
    axis: AxisId,
    start: &SymExpr,
    init_u: B::U32,
    limit_u: B::U32,
    end: &SymExpr,
    step: &SymExpr,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    body: &Block,
    env: &LowerEnv<'_, B>,
) -> Result<bool, String> {
    if carries.is_empty() || matches!(end, SymExpr::Const(1)) {
        return Ok(false);
    }
    let math_profile = FoldMathProfile::from_reduction_order(
        env.state.borrow().root_execution_mode.reduction_order(),
    );
    let Some(verified_plan) =
        verify_ordered_fold(axis, step, body, carries, math_profile, env.ctx)
    else {
        return Ok(false);
    };

    let step_u = eval_sym_expr_u32(b, step, env)?;

    // Evaluate all initial carry values before modifying the loop env.
    let mut init_vals: Vec<TypedVal<B>> = Vec::with_capacity(carries.len());
    for (_, dtype, init_expr, _) in carries {
        init_vals.push(eval_pure_expr_typed(b, init_expr, *dtype, env)?);
    }

    // Allocate per-thread identity cells mechanically from `verified_plan`.
    let mut local_cells: Vec<Option<TypedVal<B>>> = vec![None; carries.len()];
    for item in &verified_plan.carries {
        alloc_fold_identity_cells(b, item, carries, env, &mut local_cells)?;
    }
    let local_cells: Vec<TypedVal<B>> = local_cells
        .into_iter()
        .map(|c| c.expect("every carry in VerifiedFoldPlan has a local cell"))
        .collect();

    let has_stores = verified_plan.has_verified_stores;
    if has_stores && !env.last_stmt_was_barrier() {
        coop_barrier(b, env);
    }
    let (lane, stride) = coop_lane_and_stride(b, env);
    let prev_ax = env.get_axis(axis);
    env.set_in_block_stride(true);
    let static_total_iters = static_loop_iters(start, end, step);
    let lower_scalar_range = |b: &B, from_u: B::U32, to_u: B::U32, is_full_range: bool| -> Result<(), String> {
        env.with_isolated_scope(|| {
            strided_for_loop_u32_static(
                b,
                from_u,
                to_u,
                step,
                step_u,
                lane,
                stride,
                Some(1),
                if is_full_range { static_total_iters } else { None },
                |b, iter_val| {
                    env.insert_axis(axis, iter_val);
                    lower_block(b, body, env)?;
                    let mut next_vals = Vec::with_capacity(carries.len());
                    for (_, dtype, _, next_expr) in carries {
                        next_vals.push(eval_pure_expr_typed(b, next_expr, *dtype, env)?);
                    }
                    for ((vid, _, _, _), (&cell, next_val)) in
                        carries.iter().zip(local_cells.iter().zip(next_vals))
                    {
                        assign_mutable_cell(b, cell, next_val)?;
                        env.insert_val(*vid, cell);
                    }
                    Ok(())
                },
            )
        })
    };
    let compat_plan = verified_plan.to_cta_carry_reductions();
    let res = if let Some(qplan) = (!has_stores)
        .then(|| detect_quantized_dot_plan(axis, start, step, body, carries, &compat_plan, env))
        .flatten()
    {
        let ge = qplan.group_elems;
        let shift = b.const_u32(ge.trailing_zeros());
        let num_groups = b.shr_u32(limit_u, shift);
        let vec_limit = b.shl_u32(num_groups, shift);
        let main_res =
            lower_quantized_dot_plan(b, &qplan, num_groups, lane, stride, &local_cells, env);
        let static_exact = matches!(
            end,
            SymExpr::Const(c) if *c >= 0 && (*c as u64).is_multiple_of(u64::from(ge))
        );
        if main_res.is_ok() && !static_exact {
            lower_scalar_range(b, vec_limit, limit_u, false)
        } else {
            main_res
        }
    } else if let Some((load_idx, load_dst, load_tid, load_indices)) =
        find_v4_f32_global_load(axis, step, body, env)
    {
        // Generic 128-bit (`v4.u32` = 4× `f32`) vectorized CTA-cooperative scan
        // with runtime 16-byte alignment check + scalar tail + unaligned fallback.
        env.insert_axis(axis, init_u);
        let (start_ptr, start_off) = resolve_tensor_access(b, load_tid, &load_indices, env)?;
        let start_base = b.add_base_u64(start_ptr, b.cvt_u32_to_u64(start_off));
        let base_lo = b.cvt_u64_to_u32(start_base);
        let is_aligned_16 = b.cmp_u32(
            SimtCmp::Eq,
            b.and_u32(base_lo, b.const_u32(15)),
            b.const_u32(0),
        );
        let zero_u = b.const_u32(0);
        let one_u = b.const_u32(1);
        let before_scope = env.scope_snapshot();
        let aligned_res = b.if_else(
            is_aligned_16,
            |b| {
                let has_iters = b.cmp_u32(SimtCmp::Lt, init_u, limit_u);
                let span = b.selp_u32(b.sub_u32(limit_u, init_u), zero_u, has_iters);
                let num_vecs = b.shr_u32(span, b.const_u32(2));
                env.with_isolated_scope(|| {
                    strided_for_loop_u32(
                        b,
                        zero_u,
                        num_vecs,
                        &SymExpr::Const(1),
                        one_u,
                        lane,
                        stride,
                        Some(1),
                        |b, vec_idx| {
                            let vec_byte_off64 =
                                super::addr::mul_u64_by_u32_exact(b, b.const_u64(16), vec_idx);
                            let vec_ptr = b.add_base_u64(start_base, vec_byte_off64);
                            let words = b.ld_global_v4_u32(
                                crate::Window16B::verified(vec_ptr, zero_u, "cta_coop_vec4_aligned"),
                                false,
                            );
                            let elem0 = b.add_u32(init_u, b.shl_u32(vec_idx, b.const_u32(2)));
                            for (k, w) in words.into_iter().enumerate() {
                                let iter_val = if k == 0 {
                                    elem0
                                } else {
                                    b.add_u32(elem0, b.const_u32(k as u32))
                                };
                                env.insert_axis(axis, iter_val);
                                for (si, (_, stmt)) in body.stmts.iter().enumerate() {
                                    if si == load_idx {
                                        let fval = TypedVal::F32(b.bitcast_u32_to_f32(w));
                                        env.define_val(b, load_dst, fval)?;
                                    } else {
                                        lower_stmt(b, stmt, env)?;
                                    }
                                }
                                let mut next_vals = Vec::with_capacity(carries.len());
                                for (_, dtype, _, next_expr) in carries {
                                    next_vals.push(eval_pure_expr_typed(b, next_expr, *dtype, env)?);
                                }
                                for ((vid, _, _, _), (&cell, next_val)) in
                                    carries.iter().zip(local_cells.iter().zip(next_vals))
                                {
                                    assign_mutable_cell(b, cell, next_val)?;
                                    env.insert_val(*vid, cell);
                                }
                            }
                            Ok(())
                        },
                    )
                })?;
                let tail_start = b.add_u32(init_u, b.shl_u32(num_vecs, b.const_u32(2)));
                lower_scalar_range(b, tail_start, limit_u, false)
            },
            |b| {
                env.restore_scope(before_scope.clone());
                lower_scalar_range(b, init_u, limit_u, true)
            },
        );
        env.restore_scope(before_scope);
        aligned_res
    } else {
        lower_scalar_range(b, init_u, limit_u, true)
    };
    env.set_in_block_stride(false);
    env.restore_axis(axis, prev_ax);
    res?;

    // Mechanically emit CTA-wide reduction, empty/init combination, and
    // cross-launch publication strictly from `verified_plan`.
    for (plan_idx, item) in verified_plan.carries.iter().enumerate() {
        reduce_and_finalize_fold_carry(
            b,
            item,
            &local_cells,
            &init_vals,
            carries,
            env,
            plan_idx > 0,
        )?;
    }

    if has_stores {
        coop_barrier(b, env);
        env.set_last_stmt_was_barrier(true);
    }

    Ok(true)
}

fn block_has_while(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::While { .. } => return true,
            Stmt::For { body, .. } => {
                if block_has_while(body) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_while(then_block) || block_has_while(else_block) {
                    return true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    false
}

fn block_has_nested_admissible_reduction(
    block: &Block,
    order: ReductionOrder,
    ctx: &LoweringContext,
) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For {
                axis,
                end,
                step,
                carries,
                body,
                ..
            } => {
                if !carries.is_empty()
                    && !matches!(end, SymExpr::Const(1))
                    && detect_multi_carry_reduction(
                        *axis,
                        step,
                        body,
                        carries,
                        order,
                        ctx,
                    )
                    .is_some()
                {
                    return true;
                }
                if block_has_nested_admissible_reduction(body, order, ctx) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_nested_admissible_reduction(then_block, order, ctx)
                    || block_has_nested_admissible_reduction(else_block, order, ctx)
                {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_has_nested_admissible_reduction(cond_block, order, ctx)
                    || block_has_nested_admissible_reduction(body, order, ctx)
                {
                    return true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    false
}

/// Returns `true` when a parallel `Stmt::For` with nested parallel/reduction loops
/// can be distributed across warps/subgroups in a multi-warp CTA-coop kernel
/// (`warp_id = tid / sg`, stride `num_warps`), switching each warp into lockstep
/// subgroup-cooperative mode with zero CTA-wide barriers inside the loop.
pub(super) fn is_warp_coop_parallel_for(
    axis: AxisId,
    end: &SymExpr,
    parallel: bool,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    body: &Block,
    order: ReductionOrder,
    ctx: &LoweringContext,
) -> bool {
    is_cta_coop_parallel_for(axis, end, parallel, carries, body)
        && !block_has_while(body)
        && (block_has_nested_parallel_for(body)
            || block_has_nested_admissible_reduction(body, order, ctx))
}

pub(super) fn is_cta_coop_parallel_for(
    axis: AxisId,
    end: &SymExpr,
    parallel: bool,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    body: &Block,
) -> bool {
    let has_stores = block_has_store(body);
    carries.is_empty()
        && !matches!(end, SymExpr::Const(1))
        && !block_has_atomic_or_repack(body)
        && if has_stores {
            block_stores_disjoint_along_axis_with_end(body, axis, Some(end))
        } else {
            parallel
        }
}

pub(super) fn block_has_nested_parallel_for(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For {
                axis,
                end,
                parallel,
                carries,
                body,
                ..
            } => {
                if is_cta_coop_parallel_for(*axis, end, *parallel, carries, body)
                    || block_has_nested_parallel_for(body)
                {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_nested_parallel_for(then_block)
                    || block_has_nested_parallel_for(else_block)
                {
                    return true;
                }
            }
            Stmt::While { body, .. } => {
                if block_has_nested_parallel_for(body) {
                    return true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    false
}

#[derive(Clone, Debug, PartialEq)]
enum AffineAxisIndex {
    /// `axis` (unit stride, zero offset)
    Direct,
    /// `base + axis` or `base + axis + end` (unit stride, split at loop bound `end`)
    UnitSplit {
        base: Option<PureExpr>,
        shifted_by_end: bool,
    },
    /// `base + 2 * axis + rem` where `rem in {0, 1}`
    Stride2 {
        base: Option<PureExpr>,
        rem: i64,
    },
    /// Value provably in `[axis * stride, (axis + 1) * stride)` (`stride >= 1`),
    /// e.g. an inner loop `for i in axis * S .. (axis + 1) * S` or `i / D` with `D | S`.
    StridedBlock { stride: u64 },
}

fn sym_expr_matches_pure(sym: &SymExpr, pure: &PureExpr, defs: &HashMap<ValId, PureExpr>, depth: usize) -> bool {
    if depth > 12 {
        return false;
    }
    match (sym, pure) {
        (_, PureExpr::Val(v)) => defs
            .get(v)
            .is_some_and(|e| sym_expr_matches_pure(sym, e, defs, depth + 1)),
        (_, PureExpr::Cast { arg, .. }) => sym_expr_matches_pure(sym, arg, defs, depth + 1),
        (SymExpr::Const(c), PureExpr::Const(ReferenceScalar::I32(v))) => *c == i64::from(*v),
        (SymExpr::Const(c), PureExpr::Const(ReferenceScalar::U32(v))) => *c == i64::from(*v),
        (
            SymExpr::Extent { tensor: t1, axis: a1 },
            PureExpr::Extent { tensor: t2, axis: a2, .. },
        ) => t1 == t2 && a1 == a2,
        _ => false,
    }
}

fn is_lossless_int_widening_cast(from: DType, to: DType) -> bool {
    matches!(
        (from, to),
        (DType::U32, DType::U32 | DType::U64)
            | (DType::U64, DType::U64)
            | (DType::I32, DType::I32)
    )
}

fn collect_region_param_vals(rp: &RegionParam, out: &mut HashSet<ValId>) {
    if let RegionParam::Scalar(v, _) = rp {
        out.insert(*v);
    }
}

fn collect_block_defined_vals(
    block: &Block,
    out_vals: &mut HashSet<ValId>,
    out_axes: &mut HashSet<AxisId>,
) {
    for rp in &block.params {
        collect_region_param_vals(rp, out_vals);
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, .. }
            | Stmt::DivRem { dst, .. }
            | Stmt::Load { dst, .. } => {
                out_vals.insert(*dst);
            }
            Stmt::Atomic { dst_val, .. } => {
                out_vals.insert(*dst_val);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                collect_block_defined_vals(then_block, out_vals, out_axes);
                collect_block_defined_vals(else_block, out_vals, out_axes);
                for (rp, _, _) in joins {
                    collect_region_param_vals(rp, out_vals);
                }
            }
            Stmt::For {
                axis,
                carries,
                body,
                ..
            } => {
                out_axes.insert(*axis);
                for (cv, _, _, _) in carries {
                    out_vals.insert(*cv);
                }
                collect_block_defined_vals(body, out_vals, out_axes);
            }
            Stmt::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                for (cv, _, _, _) in carries {
                    out_vals.insert(*cv);
                }
                collect_block_defined_vals(cond_block, out_vals, out_axes);
                collect_block_defined_vals(body, out_vals, out_axes);
            }
            Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

fn pure_const_i64(expr: &PureExpr, defs: &HashMap<ValId, PureExpr>, depth: usize) -> Option<i64> {
    if depth > 12 {
        return None;
    }
    match expr {
        PureExpr::Const(ReferenceScalar::I32(v)) => Some(i64::from(*v)),
        PureExpr::Const(ReferenceScalar::U32(v)) => Some(i64::from(*v)),
        PureExpr::Val(v) => defs.get(v).and_then(|e| pure_const_i64(e, defs, depth + 1)),
        PureExpr::Cast { arg, from, to } if is_lossless_int_widening_cast(*from, *to) => {
            pure_const_i64(arg, defs, depth + 1)
        }
        _ => None,
    }
}

fn expr_mentions_axis(
    expr: &PureExpr,
    axis: AxisId,
    defs: &HashMap<ValId, PureExpr>,
    loop_local_vals: &HashSet<ValId>,
    loop_local_axes: &HashSet<AxisId>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return true;
    }
    match expr {
        PureExpr::Axis(a) => *a == axis || loop_local_axes.contains(a),
        PureExpr::Val(v) => match defs.get(v) {
            Some(e) => expr_mentions_axis(e, axis, defs, loop_local_vals, loop_local_axes, depth + 1),
            None => loop_local_vals.contains(v),
        },
        PureExpr::Const(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            expr_mentions_axis(arg, axis, defs, loop_local_vals, loop_local_axes, depth + 1)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| expr_mentions_axis(a, axis, defs, loop_local_vals, loop_local_axes, depth + 1)),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_axis(lhs, axis, defs, loop_local_vals, loop_local_axes, depth + 1)
                || expr_mentions_axis(rhs, axis, defs, loop_local_vals, loop_local_axes, depth + 1)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_mentions_axis(a, axis, defs, loop_local_vals, loop_local_axes, depth + 1)
                || expr_mentions_axis(b, axis, defs, loop_local_vals, loop_local_axes, depth + 1)
                || expr_mentions_axis(c, axis, defs, loop_local_vals, loop_local_axes, depth + 1)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_mentions_axis(cond, axis, defs, loop_local_vals, loop_local_axes, depth + 1)
                || expr_mentions_axis(
                    then_val,
                    axis,
                    defs,
                    loop_local_vals,
                    loop_local_axes,
                    depth + 1,
                )
                || expr_mentions_axis(
                    else_val,
                    axis,
                    defs,
                    loop_local_vals,
                    loop_local_axes,
                    depth + 1,
                )
        }
    }
}

fn is_axis_expr(expr: &PureExpr, axis: AxisId, defs: &HashMap<ValId, PureExpr>, depth: usize) -> bool {
    if depth > 12 {
        return false;
    }
    match expr {
        PureExpr::Axis(a) => *a == axis,
        PureExpr::Val(v) => defs.get(v).is_some_and(|e| is_axis_expr(e, axis, defs, depth + 1)),
        PureExpr::Cast { arg, from, to } if is_lossless_int_widening_cast(*from, *to) => {
            is_axis_expr(arg, axis, defs, depth + 1)
        }
        _ => false,
    }
}

fn is_two_times_axis(expr: &PureExpr, axis: AxisId, defs: &HashMap<ValId, PureExpr>, depth: usize) -> bool {
    if depth > 12 {
        return false;
    }
    match expr {
        PureExpr::Val(v) => defs
            .get(v)
            .is_some_and(|e| is_two_times_axis(e, axis, defs, depth + 1)),
        PureExpr::Cast { arg, from, to } if is_lossless_int_widening_cast(*from, *to) => {
            is_two_times_axis(arg, axis, defs, depth + 1)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            (pure_const_i64(lhs, defs, depth + 1) == Some(2)
                && is_axis_expr(rhs, axis, defs, depth + 1))
                || (pure_const_i64(rhs, defs, depth + 1) == Some(2)
                    && is_axis_expr(lhs, axis, defs, depth + 1))
        }
        _ => false,
    }
}

fn flatten_add_terms(expr: &PureExpr, defs: &HashMap<ValId, PureExpr>, out: &mut Vec<PureExpr>, depth: usize) {
    if depth > 12 {
        out.push(expr.clone());
        return;
    }
    match expr {
        PureExpr::Val(v) => {
            if let Some(e) = defs.get(v) {
                flatten_add_terms(e, defs, out, depth + 1);
            } else {
                out.push(expr.clone());
            }
        }
        PureExpr::Cast { arg, from, to } if is_lossless_int_widening_cast(*from, *to) => {
            flatten_add_terms(arg, defs, out, depth + 1)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            flatten_add_terms(lhs, defs, out, depth + 1);
            flatten_add_terms(rhs, defs, out, depth + 1);
        }
        _ => out.push(expr.clone()),
    }
}

fn classify_affine_axis_index(
    expr: &PureExpr,
    axis: AxisId,
    loop_end: Option<&SymExpr>,
    defs: &HashMap<ValId, PureExpr>,
    loop_local_vals: &HashSet<ValId>,
    loop_local_axes: &HashSet<AxisId>,
) -> Option<AffineAxisIndex> {
    if is_axis_expr(expr, axis, defs, 0) {
        return Some(AffineAxisIndex::Direct);
    }
    let mut terms = Vec::new();
    flatten_add_terms(expr, defs, &mut terms, 0);
    let mut axis_count = 0usize;
    let mut two_axis_count = 0usize;
    let mut other_terms = Vec::new();
    for t in terms {
        if is_axis_expr(&t, axis, defs, 0) {
            axis_count += 1;
        } else if is_two_times_axis(&t, axis, defs, 0) {
            two_axis_count += 1;
        } else {
            if expr_mentions_axis(&t, axis, defs, loop_local_vals, loop_local_axes, 0) {
                return None;
            }
            other_terms.push(t);
        }
    }
    if axis_count == 1 && two_axis_count == 0 {
        let end = loop_end?;
        let mut shifted_by_end = false;
        let mut base_terms = Vec::new();
        for t in other_terms {
            if !shifted_by_end && sym_expr_matches_pure(end, &t, defs, 0) {
                shifted_by_end = true;
            } else {
                base_terms.push(t);
            }
        }
        if base_terms.len() > 1 {
            return None;
        }
        return Some(AffineAxisIndex::UnitSplit {
            base: base_terms
                .into_iter()
                .next()
                .map(|e| resolve_pure_defs(&e, defs, 0)),
            shifted_by_end,
        });
    }
    if axis_count == 0 && two_axis_count == 1 {
        let mut rem = 0i64;
        let mut base_terms = Vec::new();
        for t in other_terms {
            if let Some(c) = pure_const_i64(&t, defs, 0) {
                rem += c;
            } else {
                base_terms.push(t);
            }
        }
        if base_terms.len() > 1 || !(0..=1).contains(&rem) {
            return None;
        }
        return Some(AffineAxisIndex::Stride2 {
            base: base_terms
                .into_iter()
                .next()
                .map(|e| resolve_pure_defs(&e, defs, 0)),
            rem,
        });
    }
    None
}

/// Recursively substitute local `Stmt::Let` definitions so structurally identical
/// loop-invariant base expressions (e.g. `q * 2 * H` computed twice into two SSA
/// temps) compare equal in `AffineAxisIndex`.
fn resolve_pure_defs(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    depth: usize,
) -> PureExpr {
    if depth > 12 {
        return expr.clone();
    }
    match expr {
        PureExpr::Val(v) => defs
            .get(v)
            .map(|e| resolve_pure_defs(e, defs, depth + 1))
            .unwrap_or_else(|| expr.clone()),
        PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
            op: *op,
            arg: Box::new(resolve_pure_defs(arg, defs, depth + 1)),
            dtype: *dtype,
        },
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => PureExpr::Binary {
            op: *op,
            lhs: Box::new(resolve_pure_defs(lhs, defs, depth + 1)),
            rhs: Box::new(resolve_pure_defs(rhs, defs, depth + 1)),
            dtype: *dtype,
        },
        PureExpr::Cast { arg, from, to } => PureExpr::Cast {
            arg: Box::new(resolve_pure_defs(arg, defs, depth + 1)),
            from: *from,
            to: *to,
        },
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => PureExpr::Select {
            cond: Box::new(resolve_pure_defs(cond, defs, depth + 1)),
            then_val: Box::new(resolve_pure_defs(then_val, defs, depth + 1)),
            else_val: Box::new(resolve_pure_defs(else_val, defs, depth + 1)),
            dtype: *dtype,
        },
        _ => expr.clone(),
    }
}

fn collect_eq_constraints(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    out: &mut Vec<(PureExpr, i64)>,
    depth: usize,
) {
    if depth > 12 {
        return;
    }
    match expr {
        PureExpr::Val(v) => {
            if let Some(e) = defs.get(v) {
                collect_eq_constraints(e, defs, out, depth + 1);
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::LogicalAnd | PureBinaryOp::BitAnd,
            lhs,
            rhs,
            ..
        } => {
            collect_eq_constraints(lhs, defs, out, depth + 1);
            collect_eq_constraints(rhs, defs, out, depth + 1);
        }
        PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs,
            rhs,
            ..
        } => {
            if let Some(c) = pure_const_i64(rhs, defs, depth + 1) {
                out.push((lhs.as_ref().clone(), c));
            } else if let Some(c) = pure_const_i64(lhs, defs, depth + 1) {
                out.push((rhs.as_ref().clone(), c));
            }
        }
        _ => {}
    }
}

fn eq_constraints_mutually_exclusive(a: &[(PureExpr, i64)], b: &[(PureExpr, i64)]) -> bool {
    for (ea, va) in a {
        for (eb, vb) in b {
            if ea == eb && va != vb {
                return true;
            }
        }
    }
    false
}

fn affine_indices_compatible_same_path(a: &AffineAxisIndex, b: &AffineAxisIndex) -> bool {
    match (a, b) {
        (AffineAxisIndex::Direct, AffineAxisIndex::Direct) => true,
        (
            AffineAxisIndex::Direct,
            AffineAxisIndex::UnitSplit {
                base: None,
                shifted_by_end: true,
            },
        )
        | (
            AffineAxisIndex::UnitSplit {
                base: None,
                shifted_by_end: true,
            },
            AffineAxisIndex::Direct,
        ) => true,
        (
            AffineAxisIndex::UnitSplit { base: b1, .. },
            AffineAxisIndex::UnitSplit { base: b2, .. },
        ) => b1 == b2,
        (
            AffineAxisIndex::Stride2 { base: b1, .. },
            AffineAxisIndex::Stride2 { base: b2, .. },
        ) => b1 == b2,
        (
            AffineAxisIndex::StridedBlock { stride: s1 },
            AffineAxisIndex::StridedBlock { stride: s2 },
        ) => s1 == s2,
        _ => false,
    }
}

fn eval_sym_const(sym: &SymExpr) -> Option<u64> {
    match sym {
        SymExpr::Const(c) => (*c >= 0).then_some(*c as u64),
        SymExpr::Add(a, b) => eval_sym_const(a)?.checked_add(eval_sym_const(b)?),
        SymExpr::Sub(a, b) => eval_sym_const(a)?.checked_sub(eval_sym_const(b)?),
        SymExpr::Mul(a, b) => eval_sym_const(a)?.checked_mul(eval_sym_const(b)?),
        SymExpr::FloorDiv(a, b) => {
            let d = eval_sym_const(b)?;
            (d > 0).then(|| eval_sym_const(a).map(|n| n / d))?
        }
        SymExpr::CeilDiv(a, b) => {
            let d = eval_sym_const(b)?;
            (d > 0).then(|| eval_sym_const(a).map(|n| n.div_ceil(d)))?
        }
        SymExpr::Min(a, b) => Some(eval_sym_const(a)?.min(eval_sym_const(b)?)),
        SymExpr::Max(a, b) => Some(eval_sym_const(a)?.max(eval_sym_const(b)?)),
        _ => None,
    }
}

/// Match `start == axis * S` and `end == (axis + 1) * S` (or `axis * S + S`) for a
/// constant positive stride `S > 0`.
fn match_sym_axis_block(start: &SymExpr, end: &SymExpr, axis: AxisId) -> Option<u64> {
    fn match_mul_axis(expr: &SymExpr, axis: AxisId) -> Option<u64> {
        match expr {
            SymExpr::Axis(a) if *a == axis => Some(1),
            SymExpr::Mul(a, b) => {
                if matches!(a.as_ref(), SymExpr::Axis(ax) if *ax == axis) {
                    eval_sym_const(b)
                } else if matches!(b.as_ref(), SymExpr::Axis(ax) if *ax == axis) {
                    eval_sym_const(a)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
    fn is_axis_plus_one(expr: &SymExpr, axis: AxisId) -> bool {
        match expr {
            SymExpr::Add(a, b) => {
                (matches!(a.as_ref(), SymExpr::Axis(ax) if *ax == axis)
                    && eval_sym_const(b) == Some(1))
                    || (matches!(b.as_ref(), SymExpr::Axis(ax) if *ax == axis)
                        && eval_sym_const(a) == Some(1))
            }
            _ => false,
        }
    }
    let stride = match_mul_axis(start, axis)?;
    if stride == 0 {
        return None;
    }
    let end_matches = match end {
        SymExpr::Mul(a, b) => {
            (is_axis_plus_one(a, axis) && eval_sym_const(b) == Some(stride))
                || (is_axis_plus_one(b, axis) && eval_sym_const(a) == Some(stride))
        }
        SymExpr::Add(a, b) => {
            (match_mul_axis(a, axis) == Some(stride) && eval_sym_const(b) == Some(stride))
                || (match_mul_axis(b, axis) == Some(stride) && eval_sym_const(a) == Some(stride))
        }
        _ => false,
    };
    end_matches.then_some(stride)
}

fn classify_strided_block(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    axis_blocks: &HashMap<AxisId, u64>,
    val_blocks: &HashMap<ValId, u64>,
    depth: usize,
) -> Option<u64> {
    if depth > 12 {
        return None;
    }
    match expr {
        PureExpr::Axis(a) => axis_blocks.get(a).copied(),
        PureExpr::Val(v) => val_blocks.get(v).copied().or_else(|| {
            defs.get(v)
                .and_then(|e| classify_strided_block(e, defs, axis_blocks, val_blocks, depth + 1))
        }),
        PureExpr::Cast { arg, from, to } if is_lossless_int_widening_cast(*from, *to) => {
            classify_strided_block(arg, defs, axis_blocks, val_blocks, depth + 1)
        }
        _ => None,
    }
}

pub(super) fn block_stores_disjoint_along_axis_with_end(
    block: &Block,
    axis: AxisId,
    loop_end: Option<&SymExpr>,
) -> bool {
    // Fast path: every Store to T and every Load from T indexes T at the same position `pos`
    // with `PureExpr::Axis(axis)`.
    let mut written_axis_pos: HashMap<TensorId, usize> = HashMap::new();
    fn check_stores(
        block: &Block,
        axis: AxisId,
        written: &mut HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    let Some(pos) = indices
                        .iter()
                        .position(|ix| matches!(ix, PureExpr::Axis(a) if *a == axis))
                    else {
                        return false;
                    };
                    if let Some(&prev_pos) = written.get(tensor) {
                        if prev_pos != pos {
                            return false;
                        }
                    } else {
                        written.insert(*tensor, pos);
                    }
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    if !check_stores(body, axis, written) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_stores(then_block, axis, written)
                        || !check_stores(else_block, axis, written)
                    {
                        return false;
                    }
                }
                Stmt::Repack { .. } | Stmt::Atomic { .. } => return false,
                Stmt::Let { .. }
                | Stmt::DivRem { .. }
                | Stmt::Load { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
        true
    }
    fn check_no_cross_reads(
        block: &Block,
        axis: AxisId,
        written: &HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    if let Some(&pos) = written.get(tensor) {
                        if !matches!(indices.get(pos), Some(PureExpr::Axis(a)) if *a == axis) {
                            return false;
                        }
                    }
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    if !check_no_cross_reads(body, axis, written) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_no_cross_reads(then_block, axis, written)
                        || !check_no_cross_reads(else_block, axis, written)
                    {
                        return false;
                    }
                }
                Stmt::Repack { .. } | Stmt::Atomic { .. } => return false,
                Stmt::Let { .. }
                | Stmt::DivRem { .. }
                | Stmt::Store { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
        true
    }
    if check_stores(block, axis, &mut written_axis_pos)
        && check_no_cross_reads(block, axis, &written_axis_pos)
    {
        return true;
    }

    // Generalized path for injective affine / strided-block stores (e.g. `rotate_pairs`:
    // `rotated[pair]` / `rotated[pair + P]`, `rotated[2*pair]` / `rotated[2*pair + 1]`
    // under mutually exclusive loop-invariant `If` branches, or `affine_encode`
    // `for group in 0..C/2` with inner `for i in group*S..(group+1)*S` and `word = i / D`).
    type StoreRec = (usize, AffineAxisIndex, Vec<(PureExpr, i64)>);
    let mut loads_by_tensor: HashMap<TensorId, Vec<Option<(usize, AffineAxisIndex)>>> =
        HashMap::new();
    let mut stores_by_tensor: HashMap<TensorId, Vec<StoreRec>> = HashMap::new();
    let mut defs: HashMap<ValId, PureExpr> = HashMap::new();
    let mut loop_local_vals: HashSet<ValId> = HashSet::new();
    let mut loop_local_axes: HashSet<AxisId> = HashSet::new();
    collect_block_defined_vals(block, &mut loop_local_vals, &mut loop_local_axes);
    let mut axis_blocks: HashMap<AxisId, u64> = HashMap::new();
    let mut val_blocks: HashMap<ValId, u64> = HashMap::new();
    let mut path_eqs: Vec<(PureExpr, i64)> = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn collect_affine(
        block: &Block,
        axis: AxisId,
        loop_end: Option<&SymExpr>,
        defs: &mut HashMap<ValId, PureExpr>,
        loop_local_vals: &HashSet<ValId>,
        loop_local_axes: &HashSet<AxisId>,
        axis_blocks: &mut HashMap<AxisId, u64>,
        val_blocks: &mut HashMap<ValId, u64>,
        path_eqs: &mut Vec<(PureExpr, i64)>,
        loads: &mut HashMap<TensorId, Vec<Option<(usize, AffineAxisIndex)>>>,
        stores: &mut HashMap<TensorId, Vec<StoreRec>>,
    ) -> bool {
        let classify_indices = |indices: &[PureExpr],
                                defs: &HashMap<ValId, PureExpr>,
                                axis_blocks: &HashMap<AxisId, u64>,
                                val_blocks: &HashMap<ValId, u64>|
         -> Option<(usize, AffineAxisIndex)> {
            for (pos, ix) in indices.iter().enumerate() {
                if let Some(aff) = classify_affine_axis_index(
                    ix,
                    axis,
                    loop_end,
                    defs,
                    loop_local_vals,
                    loop_local_axes,
                ) {
                    return Some((pos, aff));
                }
                if let Some(stride) = classify_strided_block(ix, defs, axis_blocks, val_blocks, 0) {
                    return Some((pos, AffineAxisIndex::StridedBlock { stride }));
                }
            }
            None
        };
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    defs.insert(*dst, expr.clone());
                    if let Some(s) = classify_strided_block(expr, defs, axis_blocks, val_blocks, 0)
                    {
                        val_blocks.insert(*dst, s);
                    }
                }
                Stmt::DivRem {
                    dst,
                    is_rem: false,
                    lhs,
                    rhs,
                    ..
                } => {
                    if let (Some(s), Some(d)) = (
                        classify_strided_block(lhs, defs, axis_blocks, val_blocks, 0),
                        pure_const_i64(rhs, defs, 0),
                    ) {
                        if d > 0 && (s as i64) % d == 0 {
                            val_blocks.insert(*dst, s / (d as u64));
                        }
                    }
                }
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    let matched = classify_indices(indices, defs, axis_blocks, val_blocks);
                    loads.entry(*tensor).or_default().push(matched);
                }
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    let Some((pos, aff)) = classify_indices(indices, defs, axis_blocks, val_blocks)
                    else {
                        return false;
                    };
                    stores
                        .entry(*tensor)
                        .or_default()
                        .push((pos, aff, path_eqs.clone()));
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    ..
                } => {
                    let saved_len = path_eqs.len();
                    if !expr_mentions_axis(cond, axis, defs, loop_local_vals, loop_local_axes, 0) {
                        collect_eq_constraints(cond, defs, path_eqs, 0);
                    }
                    let mut then_defs = defs.clone();
                    let mut then_vblocks = val_blocks.clone();
                    if !collect_affine(
                        then_block,
                        axis,
                        loop_end,
                        &mut then_defs,
                        loop_local_vals,
                        loop_local_axes,
                        axis_blocks,
                        &mut then_vblocks,
                        path_eqs,
                        loads,
                        stores,
                    ) {
                        path_eqs.truncate(saved_len);
                        return false;
                    }
                    path_eqs.truncate(saved_len);
                    let mut else_defs = defs.clone();
                    let mut else_vblocks = val_blocks.clone();
                    if !collect_affine(
                        else_block,
                        axis,
                        loop_end,
                        &mut else_defs,
                        loop_local_vals,
                        loop_local_axes,
                        axis_blocks,
                        &mut else_vblocks,
                        path_eqs,
                        loads,
                        stores,
                    ) {
                        return false;
                    }
                }
                Stmt::For {
                    axis: inner_ax,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    let mut inner_defs = defs.clone();
                    let mut inner_ablocks = axis_blocks.clone();
                    let mut inner_vblocks = val_blocks.clone();
                    if eval_sym_const(step) == Some(1) {
                        if let Some(stride) = match_sym_axis_block(start, end, axis) {
                            inner_ablocks.insert(*inner_ax, stride);
                        }
                    }
                    if !collect_affine(
                        body,
                        axis,
                        loop_end,
                        &mut inner_defs,
                        loop_local_vals,
                        loop_local_axes,
                        &mut inner_ablocks,
                        &mut inner_vblocks,
                        path_eqs,
                        loads,
                        stores,
                    ) {
                        return false;
                    }
                }
                Stmt::While { body, .. } => {
                    let mut inner_defs = defs.clone();
                    let mut inner_vblocks = val_blocks.clone();
                    if !collect_affine(
                        body,
                        axis,
                        loop_end,
                        &mut inner_defs,
                        loop_local_vals,
                        loop_local_axes,
                        axis_blocks,
                        &mut inner_vblocks,
                        path_eqs,
                        loads,
                        stores,
                    ) {
                        return false;
                    }
                }
                Stmt::DivRem { is_rem: true, .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
        true
    }
    if !collect_affine(
        block,
        axis,
        loop_end,
        &mut defs,
        &loop_local_vals,
        &loop_local_axes,
        &mut axis_blocks,
        &mut val_blocks,
        &mut path_eqs,
        &mut loads_by_tensor,
        &mut stores_by_tensor,
    ) {
        return false;
    }
    if stores_by_tensor.is_empty() {
        return false;
    }
    for (tid, recs) in &stores_by_tensor {
        if let Some(load_recs) = loads_by_tensor.get(tid) {
            for lrec in load_recs {
                let Some((lpos, laff)) = lrec else {
                    return false;
                };
                for (spos, saff, _) in recs {
                    if lpos != spos || !affine_indices_compatible_same_path(laff, saff) {
                        return false;
                    }
                }
            }
        }
        for i in 0..recs.len() {
            for j in (i + 1)..recs.len() {
                if eq_constraints_mutually_exclusive(&recs[i].2, &recs[j].2) {
                    continue;
                }
                if recs[i].0 != recs[j].0
                    || !affine_indices_compatible_same_path(&recs[i].1, &recs[j].1)
                {
                    return false;
                }
            }
        }
    }
    true
}

pub(super) fn stmts_have_cta_coop_reduction(
    stmts: &[&Stmt],
    outer_axes: &[AxisId],
    reduction_order: ReductionOrder,
    ctx: &LoweringContext,
) -> bool {
    let (can_coop, has_red) = scan_cta_coop_capability(stmts, outer_axes, reduction_order, ctx);
    can_coop && has_red
}

pub(super) fn scan_cta_coop_capability(
    stmts: &[&Stmt],
    outer_axes: &[AxisId],
    reduction_order: ReductionOrder,
    ctx: &LoweringContext,
) -> (bool, bool) {
    fn scan(
        stmt: &Stmt,
        outer_axes: &[AxisId],
        reduction_order: ReductionOrder,
        ctx: &LoweringContext,
        has_coop_inner: &mut bool,
        has_coop_reduction: &mut bool,
        has_forbidden: &mut bool,
    ) {
        if *has_forbidden {
            return;
        }
        match stmt {
            Stmt::Atomic { .. } | Stmt::Repack { .. } => {
                *has_forbidden = true;
            }
            Stmt::For {
                axis,
                end,
                step,
                parallel,
                carries,
                body,
                ..
            } => {
                if !outer_axes.contains(axis) {
                    if is_cta_coop_parallel_for(*axis, end, *parallel, carries, body) {
                        *has_coop_inner = true;
                    } else if !carries.is_empty() && !matches!(end, SymExpr::Const(1)) {
                        if detect_multi_carry_reduction(
                            *axis,
                            step,
                            body,
                            carries,
                            reduction_order,
                            ctx,
                        )
                        .is_some()
                        {
                            *has_coop_inner = true;
                            *has_coop_reduction = true;
                        }
                    }
                }
                for (_, s) in &body.stmts {
                    scan(
                        s,
                        outer_axes,
                        reduction_order,
                        ctx,
                        has_coop_inner,
                        has_coop_reduction,
                        has_forbidden,
                    );
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                for (_, s) in &cond_block.stmts {
                    scan(
                        s,
                        outer_axes,
                        reduction_order,
                        ctx,
                        has_coop_inner,
                        has_coop_reduction,
                        has_forbidden,
                    );
                }
                for (_, s) in &body.stmts {
                    scan(
                        s,
                        outer_axes,
                        reduction_order,
                        ctx,
                        has_coop_inner,
                        has_coop_reduction,
                        has_forbidden,
                    );
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (_, s) in &then_block.stmts {
                    scan(
                        s,
                        outer_axes,
                        reduction_order,
                        ctx,
                        has_coop_inner,
                        has_coop_reduction,
                        has_forbidden,
                    );
                }
                for (_, s) in &else_block.stmts {
                    scan(
                        s,
                        outer_axes,
                        reduction_order,
                        ctx,
                        has_coop_inner,
                        has_coop_reduction,
                        has_forbidden,
                    );
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    let mut has_coop_inner = false;
    let mut has_coop_reduction = false;
    let mut has_forbidden = false;
    for stmt in stmts {
        scan(
            stmt,
            outer_axes,
            reduction_order,
            ctx,
            &mut has_coop_inner,
            &mut has_coop_reduction,
            &mut has_forbidden,
        );
        if has_forbidden {
            return (false, false);
        }
    }
    (has_coop_inner, has_coop_reduction)
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_loop_ir::{ControlScopeId, StmtId, WorkDomainId};

    fn make_argmax_block(
        loop_ax: AxisId,
        val_carry: ValId,
        idx_carry: ValId,
        cand_val: ValId,
        cmp: ValId,
        next_val: ValId,
        next_idx: ValId,
        idx_payload_expr: PureExpr,
        trailing_stmts: Vec<(StmtId, Stmt)>,
    ) -> Block {
        let mut stmts = vec![
            (
                StmtId(1),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: cand_val,
                    tensor: TensorId(0),
                    indices: vec![PureExpr::Axis(loop_ax)],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(2),
                Stmt::Let {
                    dst: cmp,
                    dtype: DType::Bool,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs: Box::new(PureExpr::Val(cand_val)),
                        rhs: Box::new(PureExpr::Val(val_carry)),
                        dtype: DType::Bool,
                    },
                },
            ),
            (
                StmtId(3),
                Stmt::If {
                    cond: PureExpr::Val(cmp),
                    then_block: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(2),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(3),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    joins: vec![
                        (
                            RegionParam::Scalar(next_val, DType::F32),
                            RegionValue::Scalar(PureExpr::Val(cand_val), DType::F32),
                            RegionValue::Scalar(PureExpr::Val(val_carry), DType::F32),
                        ),
                        (
                            RegionParam::Scalar(next_idx, DType::I32),
                            RegionValue::Scalar(idx_payload_expr, DType::I32),
                            RegionValue::Scalar(PureExpr::Val(idx_carry), DType::I32),
                        ),
                    ],
                },
            ),
        ];
        stmts.extend(trailing_stmts);
        Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts,
            yields: vec![],
            local_scratches: Vec::new(),
        }
    }

    #[test]
    fn as27_cta_coop_carry_finalization_spills_to_external_slot() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use seismic_schedule::{GlobalSlot, ScratchValueKey, ValueReplicationScope};

        let loop_ax = AxisId(0);
        let sum_carry = ValId(1);
        let max_val_carry = ValId(2);
        let max_idx_carry = ValId(3);
        let cand_val = ValId(4);
        let cmp = ValId(5);
        let next_sum = ValId(6);
        let next_max_val = ValId(7);
        let next_max_idx = ValId(8);

        let mut body = make_argmax_block(
            loop_ax,
            max_val_carry,
            max_idx_carry,
            cand_val,
            cmp,
            next_max_val,
            next_max_idx,
            PureExpr::Cast {
                arg: Box::new(PureExpr::Axis(loop_ax)),
                from: DType::U32,
                to: DType::I32,
            },
            vec![(
                StmtId(4),
                Stmt::Let {
                    dst: next_sum,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(sum_carry)),
                        rhs: Box::new(PureExpr::Val(cand_val)),
                        dtype: DType::F32,
                    },
                },
            )],
        );
        body.yields.clear();

        let carries = vec![
            (
                sum_carry,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(next_sum),
            ),
            (
                max_val_carry,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())),
                PureExpr::Val(next_max_val),
            ),
            (
                max_idx_carry,
                DType::I32,
                PureExpr::Const(ReferenceScalar::I32(-1)),
                PureExpr::Val(next_max_idx),
            ),
        ];

        let mut allocations = HashMap::new();
        for (vid, byte_off) in [
            (sum_carry, 0u64),
            (max_val_carry, 4u64),
            (max_idx_carry, 8u64),
        ] {
            let key = ScratchValueKey::Ssa(vid);
            allocations.insert(
                key,
                super::test_device::make_val_alloc(
                    key,
                    0,
                    None,
                    None,
                    Some(GlobalSlot::static_slot(byte_off, 4, 4)),
                    ValueReplicationScope::Invocation,
                ),
            );
        }
        let dag_plan = super::test_device::make_dag_plan(allocations, HashMap::new(), vec![0]);

        let mut ctx = LoweringContext::default().with_dag_scratch_plan(0, Some(1), dag_plan);
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(sum_carry, DType::F32).build();
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(max_val_carry, DType::F32).build();
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(max_idx_carry, DType::I32).build();

        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "as27_cta_coop_spill");
        let env = LowerEnv::new(&ctx);
        env.state.borrow_mut().root_execution_mode =
            seismic_schedule::RootExecutionMode::ParallelGrid;

        let init_u = emitter.const_u32(0);
        let limit_u = emitter.const_u32(4);
        let lowered = try_lower_cta_coop_carry_for(
            &emitter,
            loop_ax,
            &SymExpr::Const(0),
            init_u,
            limit_u,
            &SymExpr::Const(4),
            &SymExpr::Const(1),
            &carries,
            &body,
            &env,
        )
        .expect("try_lower_cta_coop_carry_for must succeed");
        assert!(lowered, "combined scalar+ArgMax reduction must lower");

        // Pre-poison workspace slots with 0xDEADBEEF to witness cross-launch spill.
        let mut mem = CpuExecMemory::new();
        let input_f32: [f32; 4] = [1.5, 7.5, 2.5, 7.5];
        let mut input_bytes = Vec::with_capacity(16);
        for v in input_f32 {
            input_bytes.extend_from_slice(&v.to_le_bytes());
        }
        mem.set_bytes(0, input_bytes);
        let mut poisoned_ws = Vec::with_capacity(12);
        for _ in 0..3 {
            poisoned_ws.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        }
        mem.set_bytes(1, poisoned_ws);

        emitter
            .execute(&mut mem, &CpuExecParams::default())
            .expect("execute as27_cta_coop_spill");

        let ws = mem.bytes(1).expect("workspace buffer");
        let got_sum = f32::from_le_bytes(ws[0..4].try_into().unwrap());
        let got_max_val = f32::from_le_bytes(ws[4..8].try_into().unwrap());
        let got_max_idx = i32::from_le_bytes(ws[8..12].try_into().unwrap());
        assert_eq!(got_sum, 19.0, "AS-27: scalar carry must spill to external slot");
        assert_eq!(
            got_max_val, 7.5,
            "AS-27: ArgMax val carry must spill to external slot"
        );
        assert_eq!(
            got_max_idx, 1,
            "AS-27: ArgMax idx carry must spill earliest tie index to external slot"
        );
    }

    #[test]
    fn as28_argmax_rejects_offset_payload_and_accepts_bare_or_i32_cast_axis() {
        let loop_ax = AxisId(0);
        let val_carry = ValId(1);
        let idx_carry = ValId(2);
        let cand_val = ValId(3);
        let cmp = ValId(4);
        let next_val = ValId(5);
        let next_idx = ValId(6);
        let carries = vec![
            (
                val_carry,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())),
                PureExpr::Val(next_val),
            ),
            (
                idx_carry,
                DType::I32,
                PureExpr::Const(ReferenceScalar::I32(-1)),
                PureExpr::Val(next_idx),
            ),
        ];

        // Witness: `axis + i32::MAX` wraps INT_MAX -> INT_MIN under 32-bit signed arithmetic.
        let offset_body = make_argmax_block(
            loop_ax,
            val_carry,
            idx_carry,
            cand_val,
            cmp,
            next_val,
            next_idx,
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Axis(loop_ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(i32::MAX))),
                dtype: DType::I32,
            },
            vec![],
        );
        assert!(
            detect_multi_carry_reduction(
                loop_ax,
                &SymExpr::Const(1),
                &offset_body,
                &carries,
                ReductionOrder::AssociativeTree,
                &LoweringContext::default(),
            )
            .is_none(),
            "AS-28: ArgMax with `axis + i32::MAX` offset payload must be rejected"
        );

        // Bare `Axis(loop_ax)` and `Cast { to: I32, arg: Axis(loop_ax) }` remain admitted.
        for payload in [
            PureExpr::Axis(loop_ax),
            PureExpr::Cast {
                arg: Box::new(PureExpr::Axis(loop_ax)),
                from: DType::U32,
                to: DType::I32,
            },
        ] {
            let ok_body = make_argmax_block(
                loop_ax,
                val_carry,
                idx_carry,
                cand_val,
                cmp,
                next_val,
                next_idx,
                payload,
                vec![],
            );
            assert_eq!(
                detect_multi_carry_reduction(
                    loop_ax,
                    &SymExpr::Const(1),
                    &ok_body,
                    &carries,
                    ReductionOrder::AssociativeTree,
                    &LoweringContext::default(),
                ),
                Some(vec![CtaCarryReduction::ArgMaxF32I32 {
                    val_carry_idx: 0,
                    idx_carry_idx: 1,
                }]),
                "AS-28: bare or I32-cast loop axis payload must remain admitted"
            );
        }
    }

    #[test]
    fn argmax_fold_requires_independent_candidates_and_a_coupled_index() {
        let axis = AxisId(0);
        let value = ValId(1);
        let index = ValId(2);
        let candidate = ValId(3);
        let comparison = ValId(4);
        let next_value = ValId(5);
        let next_index = ValId(6);
        let body = make_argmax_block(
            axis, value, index, candidate, comparison, next_value, next_index,
            PureExpr::Axis(axis), Vec::new(),
        );
        let verify = |block: &Block, order| {
            verify_argmax_pair_fold(
                axis, block, value, index, &PureExpr::Val(next_value),
                &PureExpr::Val(next_index), FoldMathProfile::from_reduction_order(order),
                &HashSet::new(),
            )
        };
        let (law, proofs) = verify(&body, ReductionOrder::AssociativeTree).expect("argmax");
        assert_eq!(law.combine, FoldCombineLaw::ArgMaxPairF32I32);
        assert_eq!(law.identity, FoldIdentityLaw::ArgMaxSentinel);
        assert_eq!(law.empty, FoldEmptyPolicy::PreserveInitUnlessStrictImprovement);
        assert_eq!(law.tie, FoldTiePolicy::EarliestOrdinalAtomicPayload);
        assert_eq!(law.nan_policy, FoldNanPolicy::OrderedStrictGtRejectsNan);
        assert_eq!(law.ordinal_ty, FoldOrdinalType::UnsignedU32);
        assert!(proofs.is_empty());
        assert!(verify(&body, ReductionOrder::ExactSerial).is_none());

        // A winning candidate cannot preserve an independently chosen index.
        let mut uncoupled = body.clone();
        let Stmt::If { joins, .. } = &mut uncoupled.stmts[2].1 else { unreachable!() };
        joins[1].1 = RegionValue::Scalar(PureExpr::Val(index), DType::I32);
        assert!(verify(&uncoupled, ReductionOrder::AssociativeTree).is_none());

        // A bonus selected by comparing against the incumbent is not a
        // lane-local quantity. With input [5, 4] a serial loop can choose 14,
        // whereas separate lanes would choose 5.
        let mut dependent = body.clone();
        let bonus = ValId(7);
        let augmented = ValId(8);
        let Stmt::If { then_block, else_block, joins, .. } = &mut dependent.stmts[2].1
        else { unreachable!() };
        let bonus_branch = Stmt::If {
            cond: PureExpr::Val(comparison),
            then_block: then_block.clone(),
            else_block: else_block.clone(),
            joins: vec![(
                RegionParam::Scalar(bonus, DType::F32),
                RegionValue::Scalar(PureExpr::Const(ReferenceScalar::F32(0)), DType::F32),
                RegionValue::Scalar(
                    PureExpr::Const(ReferenceScalar::F32(10.0f32.to_bits())), DType::F32,
                ),
            )],
        };
        joins[0].1 = RegionValue::Scalar(PureExpr::Val(augmented), DType::F32);
        dependent.stmts.insert(2, (StmtId(4), bonus_branch));
        dependent.stmts.insert(3, (StmtId(5), Stmt::Let {
            dst: augmented,
            dtype: DType::F32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(candidate)),
                rhs: Box::new(PureExpr::Val(bonus)),
                dtype: DType::F32,
            },
        }));
        let Stmt::If { cond, .. } = &mut dependent.stmts[4].1 else { unreachable!() };
        *cond = PureExpr::Binary {
            op: PureBinaryOp::Gt,
            lhs: Box::new(PureExpr::Val(augmented)),
            rhs: Box::new(PureExpr::Val(value)),
            dtype: DType::Bool,
        };
        assert!(verify(&dependent, ReductionOrder::AssociativeTree).is_none());

        // The same dependency can cross an inner loop through its carry.
        // Reach a fixed point before claiming the outer fold is separable.
        let sum = ValId(9);
        let next_sum = ValId(10);
        let Stmt::If { then_block, .. } = &dependent.stmts[2].1 else { unreachable!() };
        let mut inner = then_block.clone();
        inner.scope = ControlScopeId(4);
        inner.domain = WorkDomainId(4);
        inner.stmts.push((StmtId(6), Stmt::Let {
            dst: next_sum,
            dtype: DType::F32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Val(sum)),
                rhs: Box::new(PureExpr::Val(bonus)),
                dtype: DType::F32,
            },
        }));
        let Stmt::Let { expr: PureExpr::Binary { rhs, .. }, .. } = &mut dependent.stmts[3].1
        else { unreachable!() };
        **rhs = PureExpr::Val(sum);
        dependent.stmts.insert(3, (StmtId(7), Stmt::For {
            domain: inner.domain, axis: AxisId(1),
            start: SymExpr::Const(0), end: SymExpr::Const(1), step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                sum, DType::F32, PureExpr::Const(ReferenceScalar::F32(0)), PureExpr::Val(next_sum),
            )],
            body: inner,
        }));
        assert!(verify(&dependent, ReductionOrder::AssociativeTree).is_none());
    }

    #[test]
    fn argmax_guard_cannot_commit_an_unbounded_precomputed_candidate() {
        let axis = AxisId(0);
        let best = ValId(1);
        let index = ValId(2);
        let mut block = make_argmax_block(
            axis, best, index, ValId(3), ValId(4), ValId(5), ValId(6),
            PureExpr::Axis(axis), Vec::new(),
        );
        // Starting at -inf on [5, 9], the guard lets the serial fold commit
        // only 5. Independent lanes would commit 9.
        let Stmt::If { then_block, else_block, .. } = &block.stmts[2].1 else { unreachable!() };
        let mut yes = then_block.clone();
        let mut no = else_block.clone();
        yes.scope = ControlScopeId(4);
        no.scope = ControlScopeId(5);
        let commit = |out, new, old, dtype| (
            RegionParam::Scalar(out, dtype),
            RegionValue::Scalar(PureExpr::Val(new), dtype),
            RegionValue::Scalar(PureExpr::Val(old), dtype),
        );
        block.stmts.push((StmtId(4), Stmt::If {
            cond: PureExpr::Binary {
                op: PureBinaryOp::Ge,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(0))),
                rhs: Box::new(PureExpr::Val(best)),
                dtype: DType::Bool,
            },
            then_block: yes, else_block: no,
            joins: vec![
                commit(ValId(7), ValId(5), best, DType::F32),
                commit(ValId(8), ValId(6), index, DType::I32),
            ],
        }));
        assert!(verify_argmax_pair_fold(
            axis, &block, best, index, &PureExpr::Val(ValId(7)), &PureExpr::Val(ValId(8)),
            FoldMathProfile::from_reduction_order(ReductionOrder::AssociativeTree),
            &HashSet::new(),
        ).is_none());
    }

    #[test]
    fn conditional_or_requires_boolean_initial_value() {
        // For x = 2, updating x to 1 differs from the lane merge 2 | 1 = 3.
        let axis = AxisId(0);
        let empty = |id| Block {
            scope: ControlScopeId(id), domain: WorkDomainId(id),
            params: vec![], stmts: vec![], yields: vec![], local_scratches: vec![],
        };
        let int = |i| PureExpr::Const(ReferenceScalar::I32(i));
        let mut block = empty(1);
        block.stmts.push((StmtId(1), Stmt::Load {
            scope: block.scope, dst: ValId(2), tensor: TensorId(0),
            indices: vec![PureExpr::Axis(axis)], dtype: DType::I32, component: None,
        }));
        block.stmts.push((StmtId(2), Stmt::If {
            cond: PureExpr::Binary {
                op: PureBinaryOp::Ne,
                lhs: Box::new(PureExpr::Val(ValId(2))),
                rhs: Box::new(int(0)),
                dtype: DType::Bool,
            },
            then_block: empty(2), else_block: empty(3),
            joins: vec![(
                RegionParam::Scalar(ValId(3), DType::I32),
                RegionValue::Scalar(int(1), DType::I32),
                RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::I32),
            )],
        }));
        let detect = |init| detect_multi_carry_reduction(
            axis, &SymExpr::Const(1), &block,
            &[(ValId(1), DType::I32, int(init), PureExpr::Val(ValId(3)))],
            ReductionOrder::AssociativeTree, &LoweringContext::default(),
        );
        assert!(detect(2).is_none());
        for init in [0, 1] {
            assert_eq!(detect(init), Some(vec![CtaCarryReduction::Scalar {
                carry_idx: 0, op: CtaReduceOp::I32Or,
            }]));
        }
    }

    #[test]
    fn as29_multi_carry_reduction_rejects_store_outside_if_branch() {
        let loop_ax = AxisId(0);
        let val_carry = ValId(1);
        let idx_carry = ValId(2);
        let cand_val = ValId(3);
        let won = ValId(4);
        let next_val = ValId(5);
        let next_idx = ValId(6);

        // Witness: `let won = cand > max_val; if won { ... } marks[i] = won;`
        let argmax_store_body = make_argmax_block(
            loop_ax,
            val_carry,
            idx_carry,
            cand_val,
            won,
            next_val,
            next_idx,
            PureExpr::Axis(loop_ax),
            vec![(
                StmtId(4),
                Stmt::Store {
                    scope: ControlScopeId(1),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Axis(loop_ax)],
                    value: PureExpr::Val(won),
                },
            )],
        );
        let argmax_carries = vec![
            (
                val_carry,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())),
                PureExpr::Val(next_val),
            ),
            (
                idx_carry,
                DType::I32,
                PureExpr::Const(ReferenceScalar::I32(-1)),
                PureExpr::Val(next_idx),
            ),
        ];
        assert!(
            detect_multi_carry_reduction(
                loop_ax,
                &SymExpr::Const(1),
                &argmax_store_body,
                &argmax_carries,
                ReductionOrder::AssociativeTree,
                &LoweringContext::default(),
            )
            .is_none(),
            "AS-29: ArgMax loop with Store (`marks[i] = won`) outside If branch must be rejected"
        );

        // Scalar reduction loop with a Store in the body must also be rejected.
        let scalar_store_body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Load {
                        scope: ControlScopeId(1),
                        dst: cand_val,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(loop_ax)],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: next_val,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(val_carry)),
                            rhs: Box::new(PureExpr::Val(cand_val)),
                            dtype: DType::F32,
                        },
                    },
                ),
                (
                    StmtId(3),
                    Stmt::Store {
                        scope: ControlScopeId(1),
                        tensor: TensorId(1),
                        indices: vec![PureExpr::Axis(loop_ax)],
                        value: PureExpr::Val(cand_val),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let scalar_carries = vec![(
            val_carry,
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Val(next_val),
        )];
        assert!(
            detect_multi_carry_reduction(
                loop_ax,
                &SymExpr::Const(1),
                &scalar_store_body,
                &scalar_carries,
                ReductionOrder::AssociativeTree,
                &LoweringContext::default(),
            )
            .is_none(),
            "AS-29: scalar carry reduction loop with Store in body must be rejected"
        );
    }

    #[test]
    fn as47_cta_coop_reduction_stride_overflow_64_threads_step_2_pow_26() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use seismic_schedule::{GlobalSlot, ScratchValueKey, ValueReplicationScope};

        let loop_ax = AxisId(0);
        let sum_carry = ValId(1);
        let elem_val = ValId(2);
        let next_sum = ValId(3);

        let body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Load {
                        scope: ControlScopeId(1),
                        dst: elem_val,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(loop_ax)],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: next_sum,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(sum_carry)),
                            rhs: Box::new(PureExpr::Val(elem_val)),
                            dtype: DType::F32,
                        },
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        let carries = vec![(
            sum_carry,
            DType::F32,
            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
            PureExpr::Val(next_sum),
        )];

        let key = ScratchValueKey::Ssa(sum_carry);
        let mut allocations = HashMap::new();
        allocations.insert(
            key,
            super::test_device::make_val_alloc(
                key,
                0,
                None,
                None,
                Some(GlobalSlot::static_slot(0, 4, 4)),
                ValueReplicationScope::Invocation,
            ),
        );
        let dag_plan = super::test_device::make_dag_plan(allocations, HashMap::new(), vec![0]);

        let mut ctx = LoweringContext::default().with_dag_scratch_plan(0, Some(1), dag_plan);
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(sum_carry, DType::F32).build();

        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "as47_stride_overflow");
        // 64 threads with step = 2^26 => 64 * 2^26 == 2^32 == 0 (mod u32)!
        let env = LowerEnv::with_block_dim_x(&ctx, Some(64));
        env.state.borrow_mut().root_execution_mode =
            seismic_schedule::RootExecutionMode::ParallelGrid;
        env.ensure_cta_reduce_smem_base(&emitter, 2);

        let step_val: i64 = 1i64 << 26;
        let lowered = try_lower_cta_coop_carry_for(
            &emitter,
            loop_ax,
            &SymExpr::Const(0),
            emitter.const_u32(0),
            emitter.const_u32(2),
            &SymExpr::Const(2),
            &SymExpr::Const(step_val),
            &carries,
            &body,
            &env,
        )
        .expect("try_lower_cta_coop_carry_for must succeed");
        assert!(lowered, "AS-47: strided sum reduction must lower");

        let mut mem = CpuExecMemory::new();
        let mut input_bytes = Vec::with_capacity(8);
        input_bytes.extend_from_slice(&42.5f32.to_le_bytes());
        input_bytes.extend_from_slice(&99.0f32.to_le_bytes());
        mem.set_bytes(0, input_bytes);
        mem.set_bytes(1, vec![0u8; 4]);

        emitter
            .execute(
                &mut mem,
                &CpuExecParams {
                    max_loop_iters: 128,
                    ..Default::default()
                },
            )
            .expect("AS-47: 0..2 step 2^26 with 64 threads must terminate without hanging");

        let ws = mem.bytes(1).expect("workspace buffer");
        let got = f32::from_le_bytes(ws[0..4].try_into().unwrap());
        assert_eq!(
            got, 42.5,
            "AS-47: expected exact 1-iteration sum 42.5 (index 0 only), got {got}"
        );
    }

    #[test]
    fn as50_strided_for_loop_u32_u32_max_stride64_and_wide_64bit_dense_elem_load() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use crate::ptx::{PtxEmitter, PtxTarget};
        use seismic_lang::types::DType;

        // 1. Verify `strided_for_loop_u32` on `0..u32::MAX step 1, lane 0, stride 64`
        //    computes `lane_trips = (u32::MAX - 1 - 0) / 64 + 1 = 67_108_864` with
        //    unit step `1`, so `trip += 1` never wraps back to `0`.
        //    We run the exact generated loop with a small upper bound (`u32::MAX - 64..u32::MAX`,
        //    lane 0, stride 64) on CpuSimdEmitter to prove termination + exact value, AND inspect
        //    PTX for `0..u32::MAX step 1, lane 0, stride 64` to verify unit-step trip count.
        let ptx = PtxEmitter::new(
            PtxTarget::SM120,
            "as50_u32_max_stride64",
            crate::DirectLaunchAbi::new(1, 0),
        );
        let base = ptx.load_buf_base(0);
        strided_for_loop_u32(
            &ptx,
            ptx.const_u32(0),
            ptx.const_u32(u32::MAX),
            &SymExpr::Const(1),
            ptx.const_u32(1),
            ptx.const_u32(0),
            64,
            None,
            |b, k_idx| {
                // Also verify `load_dense_elem_f32` widens `k_idx * 4` to 64-bit (`mul.wide.u32`).
                let v = super::super::contract::load_dense_elem_f32(
                    b,
                    super::super::contract::DenseRowSource::Global(base),
                    k_idx,
                    DType::F32,
                    false,
                )?;
                b.st_global_f32(base, b.const_u32(0), v);
                Ok(())
            },
        )
        .expect("strided_for_loop_u32");
        let ptx_src = ptx.finish();
        assert!(
            ptx_src.contains("mul.wide.u32"),
            "AS-50: load_dense_elem_f32 must widen activation byte offset to 64-bit:\n{ptx_src}"
        );

        // Execute the exact boundary range `[u32::MAX - 128, u32::MAX)` with lane 0, stride 64:
        // must execute exactly 2 iterations (`u32::MAX - 128`, `u32::MAX - 64`) and terminate
        // cleanly without wrapping `u32::MAX - 64 + 64` to `0`!
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "as50_boundary_terminates");
        let out_base = cpu.load_buf_base(0);
        let cnt = cpu.alloc_u32(cpu.const_u32(0));
        strided_for_loop_u32(
            &cpu,
            cpu.const_u32(u32::MAX - 128),
            cpu.const_u32(u32::MAX),
            &SymExpr::Const(1),
            cpu.const_u32(1),
            cpu.const_u32(0),
            64,
            None,
            |b, _iter_val| {
                b.assign_u32(cnt, b.add_u32(cnt, b.const_u32(1)));
                Ok(())
            },
        )
        .expect("strided_for_loop_u32 cpu");
        cpu.st_global_u32(out_base, cpu.const_u32(0), cnt);
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, vec![0u8; 4]);
        cpu.execute(
            &mut mem,
            &CpuExecParams {
                max_loop_iters: 16,
                ..Default::default()
            },
        )
        .expect("AS-50: boundary strided loop near u32::MAX must terminate cleanly");
        let got_trips = u32::from_le_bytes(mem.bytes(0).unwrap()[0..4].try_into().unwrap());
        assert_eq!(
            got_trips, 2,
            "AS-50: expected exactly 2 trips for [u32::MAX-128, u32::MAX) stride 64, got {got_trips}"
        );
    }

    #[test]
    fn as50_strided_for_loop_u32_online_softmax_split_narrowed_interval() {
        // mrnxrn #2:
        // 1. `static_loop_iters` must reject negative / reversed / out-of-u32 bounds.
        assert_eq!(
            static_loop_iters(&SymExpr::Const(-4), &SymExpr::Const(8), &SymExpr::Const(1)),
            None
        );
        assert_eq!(
            static_loop_iters(&SymExpr::Const(0), &SymExpr::Const(-1), &SymExpr::Const(1)),
            None
        );
        assert_eq!(
            static_loop_iters(&SymExpr::Const(10), &SymExpr::Const(5), &SymExpr::Const(1)),
            None
        );
        assert_eq!(
            static_loop_iters(
                &SymExpr::Const(0),
                &SymExpr::Const(i64::from(u32::MAX) + 1),
                &SymExpr::Const(1)
            ),
            None
        );
        // m74ds8 #4: `(P * 16) / P` wraps to `0` at `P = 2^28` in emitted u32,
        // so `static_loop_iters` must NOT simplify it to `Some(16)`.
        let p = SymExpr::Param(seismic_loop_ir::ValId(0));
        let wrapped_end = SymExpr::FloorDiv(
            Box::new(SymExpr::Mul(Box::new(p.clone()), Box::new(SymExpr::Const(16)))),
            Box::new(p),
        );
        assert_eq!(
            static_loop_iters(&SymExpr::Const(0), &wrapped_end, &SymExpr::Const(1)),
            None
        );
        assert_eq!(
            static_loop_iters(&SymExpr::Const(0), &SymExpr::Const(64), &SymExpr::Const(1)),
            Some(64)
        );

        // 2. Partial `OnlineSoftmaxSplit` on a cooperative `0..64` loop with 2 equal splits
        //    and stride 16 (`block_dim_x = 16`): partition 1 (`ctaid_z = 1`) must visit
        //    strictly `32..63` (2 trips/lane), NOT `32..95` (4 trips/lane OOB!).
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use seismic_loop_ir::{ControlScopeId, StmtId, WorkDomainId};
        use seismic_schedule::{OnlineSoftmaxExpBase, OnlineSoftmaxSplitRole, OnlineSoftmaxSplitSpec};

        let out_tid = TensorId(0);
        let tok_ax = AxisId(0);
        let for_stmt = Stmt::For {
            domain: WorkDomainId(1),
            axis: tok_ax,
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::Store {
                        scope: ControlScopeId(1),
                        tensor: out_tid,
                        indices: vec![PureExpr::Axis(tok_ax)],
                        value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(out_tid, 0);
        ctx.abi.tensor_elem_bytes.insert(out_tid, 4);
        ctx.abi.tensor_dtypes.insert(out_tid, DType::F32);
        ctx.abi
            .tensor_strides
            .insert(out_tid, vec![SymExpr::Const(1)]);

        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "mrnxrn2_split_partial");
        let env = LowerEnv::with_block_dim_x(&ctx, Some(16));
        env.state.borrow_mut().cta_coop_mode = true;
        env.state.borrow_mut().last_stmt_was_barrier = true;
        env.set_online_softmax_split(Some(OnlineSoftmaxSplitSpec {
            role: OnlineSoftmaxSplitRole::Partial,
            exp_base: OnlineSoftmaxExpBase::Exp,
            split_count: SymExpr::Const(2),
            outer0_extent: SymExpr::Const(1),
            outer1_extent: SymExpr::Const(1),
            split_token_axis: tok_ax,
            m_tensor: TensorId(1),
            l_tensor: TensorId(2),
            acc_tensor: TensorId(3),
            g_extent: SymExpr::Const(1),
            w_extent: SymExpr::Const(1),
            neg_inf_nan_finalizer_stmts: Vec::new(),
            split0_only_stmts: Vec::new(),
            implementation: seismic_schedule::OnlineSoftmaxSplitImpl::Cooperative,
        }));

        super::super::expr::lower_stmt(&emitter, &for_stmt, &env)
            .expect("lower partial OnlineSoftmaxSplit cooperative For");

        // Allocate 96 f32s so any OOB writes in 64..95 are caught instead of faulting.
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, vec![0u8; 96 * 4]);
        for lane in 0..16u32 {
            emitter
                .execute(
                    &mut mem,
                    &CpuExecParams {
                        tid_base: lane,
                        ctaid: [0, 0, 1],
                        max_loop_iters: 16,
                        ..Default::default()
                    },
                )
                .expect("execute lane");
        }
        let raw = mem.bytes(0).unwrap();
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for i in 0..32 {
            assert_eq!(vals[i], 0.0, "partition 1 must not touch index {i}");
        }
        for i in 32..64 {
            assert_eq!(vals[i], 1.0, "partition 1 must visit index {i}");
        }
        for i in 64..96 {
            assert_eq!(
                vals[i], 0.0,
                "mrnxrn #2: partition 1 must NOT write OOB index {i} (would happen with 4 trips/lane)"
            );
        }
    }

    #[test]
    fn as58_rejects_loop_local_load_base_and_lossy_strided_block_casts() {
        use seismic_loop_ir::{ControlScopeId, StmtId, WorkDomainId};

        let g_ax = AxisId(0);
        let offsets_tid = TensorId(0);
        let y_tid = TensorId(1);
        let bias_val = ValId(10);
        let idx_val = ValId(11);
        let old_val = ValId(12);
        let new_val = ValId(13);

        // Witness 1: `for g in 0..2 { let bias = offsets[g]; y[g + bias] += 1; }`
        // `bias` is defined inside the loop by `Stmt::Load`, so it is NOT loop-invariant.
        let body_loop_local_load = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![
                (
                    StmtId(0),
                    Stmt::Load {
                        scope: ControlScopeId(0),
                        dst: bias_val,
                        tensor: offsets_tid,
                        indices: vec![PureExpr::Axis(g_ax)],
                        dtype: DType::I32,
                        component: None,
                    },
                ),
                (
                    StmtId(1),
                    Stmt::Let {
                        dst: idx_val,
                        dtype: DType::I32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Axis(g_ax)),
                            rhs: Box::new(PureExpr::Val(bias_val)),
                            dtype: DType::I32,
                        },
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Load {
                        scope: ControlScopeId(0),
                        dst: old_val,
                        tensor: y_tid,
                        indices: vec![PureExpr::Val(idx_val)],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                (
                    StmtId(3),
                    Stmt::Let {
                        dst: new_val,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(old_val)),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                            dtype: DType::F32,
                        },
                    },
                ),
                (
                    StmtId(4),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: y_tid,
                        indices: vec![PureExpr::Val(idx_val)],
                        value: PureExpr::Val(new_val),
                    },
                ),
            ],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };
        assert!(
            !block_stores_disjoint_along_axis_with_end(
                &body_loop_local_load,
                g_ax,
                Some(&SymExpr::Const(2)),
            ),
            "AS-58: loop-local Load `bias = offsets[g]` in `y[g + bias] += 1` must be rejected"
        );

        // Witness 2: Narrowing (`U64 -> U32`) and float (`I32 -> F32`) casts in
        // `StridedBlock` index analysis must be rejected, while lossless widening
        // (`U32 -> U64`) is preserved.
        let inner_ax = AxisId(1);
        let axis_blocks = HashMap::from([(inner_ax, 8u64)]);
        let defs = HashMap::new();
        let val_blocks = HashMap::new();

        let narrowing_cast = PureExpr::Cast {
            arg: Box::new(PureExpr::Axis(inner_ax)),
            from: DType::U64,
            to: DType::U32,
        };
        assert_eq!(
            classify_strided_block(&narrowing_cast, &defs, &axis_blocks, &val_blocks, 0),
            None,
            "AS-58: narrowing U64 -> U32 cast must be rejected in StridedBlock"
        );

        let float_cast = PureExpr::Cast {
            arg: Box::new(PureExpr::Axis(inner_ax)),
            from: DType::I32,
            to: DType::F32,
        };
        assert_eq!(
            classify_strided_block(&float_cast, &defs, &axis_blocks, &val_blocks, 0),
            None,
            "AS-58: floating-point I32 -> F32 cast must be rejected in StridedBlock"
        );

        let widening_cast = PureExpr::Cast {
            arg: Box::new(PureExpr::Axis(inner_ax)),
            from: DType::U32,
            to: DType::U64,
        };
        assert_eq!(
            classify_strided_block(&widening_cast, &defs, &axis_blocks, &val_blocks, 0),
            Some(8),
            "AS-58: lossless widening U32 -> U64 cast should be accepted in StridedBlock"
        );
    }

    /// Astra `mgh6fh`: `eval_interval_bounds` must operate in outward-rounded
    /// binary32 interval arithmetic. In unrounded `f64`,
    /// `d = (16777216f + f32(u & 3)) - 16777216f` appears bounded by `3.0`,
    /// but in IEEE-754 binary32 at `u = 3`, `fl(16777216f + 3f) = 16777220f`,
    /// so `d = 4.0 > 3.25`. `detect_argmax_pair` MUST reject the guard
    /// `base + 3.25 >= maximum`.
    #[test]
    fn mgh6fh_binary32_outward_interval_rejects_f32_rounding_overflow_counterexample() {
        // Verify the binary32 arithmetic fact directly.
        let rounded_sum: f32 = 16_777_216.0f32 + 3.0f32;
        assert_eq!(rounded_sum, 16_777_220.0f32);
        assert_eq!(rounded_sum - 16_777_216.0f32, 4.0f32);

        // Verify `eval_interval_bounds` directly on `d = (16777216f + f32(u & 3)) - 16777216f`.
        let u_val = PureExpr::Val(ValId(0));
        let u_and_3 = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(u_val),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(3))),
            dtype: DType::U32,
        };
        let u_f32 = PureExpr::Cast {
            arg: Box::new(u_and_3),
            from: DType::U32,
            to: DType::F32,
        };
        let c_2p24 = PureExpr::Const(ReferenceScalar::F32(16_777_216.0f32.to_bits()));
        let sum = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(c_2p24.clone()),
            rhs: Box::new(u_f32),
            dtype: DType::F32,
        };
        let d_expr = PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(sum),
            rhs: Box::new(c_2p24),
            dtype: DType::F32,
        };
        let empty_defs = HashMap::new();
        let std_profile = FoldMathProfile::from_reduction_order(ReductionOrder::AssociativeTree);
        let bounds = eval_interval_bounds(&d_expr, &empty_defs, std_profile, 0)
            .expect("d_expr must have finite binary32 interval bounds");
        assert_eq!(bounds, (0.0f32, 4.0f32));
    }

    /// Astra `m7bh9q #1` FTZ / denormal soundness: `eval_interval_bounds` MUST
    /// widen any subnormal binary32 interval to include `0.0` so targets with
    /// flush-to-zero (FTZ) cannot violate `cand <= bound`. For
    /// `d = ((1 + f32(u & 1)) * (-2^-100) * 2^-30) * 2^127`, gradual underflow
    /// yields `[-0.25, -0.125]`, but under FTZ the subnormal intermediate
    /// flushes to `0.0`, so `d = 0.0 > -0.125`. `detect_argmax_pair` MUST reject
    /// `bound = base - 0.125`.
    #[test]
    fn m7bh9q_1_ftz_subnormal_interval_widening_rejects_counterexample() {
        // Direct unit check on `eval_interval_bounds`:
        // `d = (((1.0 + f32(u & 1)) * (-2^-100)) * 2^-30) * 2^127`
        let u_masked = PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs: Box::new(PureExpr::Val(ValId(0))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
            dtype: DType::U32,
        };
        let one_plus_u = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
            rhs: Box::new(PureExpr::Cast {
                arg: Box::new(u_masked),
                from: DType::U32,
                to: DType::F32,
            }),
            dtype: DType::F32,
        };
        let neg_2m100 = PureExpr::Const(ReferenceScalar::F32((-2.0f32.powi(-100)).to_bits()));
        let pos_2m30 = PureExpr::Const(ReferenceScalar::F32(2.0f32.powi(-30).to_bits()));
        let pos_2p127 = PureExpr::Const(ReferenceScalar::F32(2.0f32.powi(127).to_bits()));
        let step1 = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(one_plus_u),
            rhs: Box::new(neg_2m100),
            dtype: DType::F32,
        };
        let step2 = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(step1),
            rhs: Box::new(pos_2m30),
            dtype: DType::F32,
        };
        let d_expr = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(step2),
            rhs: Box::new(pos_2p127),
            dtype: DType::F32,
        };
        let empty_defs = HashMap::new();
        let std_profile = FoldMathProfile::from_reduction_order(ReductionOrder::AssociativeTree);
        let (lo, hi) = eval_interval_bounds(&d_expr, &empty_defs, std_profile, 0)
            .expect("eval_interval_bounds must return a finite interval");
        assert!(
            lo <= -0.25 && hi >= 0.0,
            "m7bh9q #1: FTZ-widened interval for `d` must contain [-0.25, 0.0], got [{lo}, {hi}]"
        );
    }

    #[test]
    fn md548w4_cross_warp_argmax_preserves_signed_zero_bits_and_unsigned_u32_tie_break() {
        // 1. Semantic check of the exact `combine_argmax_pair` rule used by both
        //    intra-warp butterfly and cross-warp SMEM reduction:
        //    `take_b = (b_val > a_val) || (b_val == a_val && b_idx < a_idx)` (unsigned u32).
        let combine = |a: (f32, u32), b: (f32, u32)| -> (f32, u32) {
            let take_b = (b.0 > a.0) || (b.0 == a.0 && b.1 < a.1);
            if take_b { b } else { a }
        };
        let reduce_warps = |warps: &[(f32, u32)]| -> (f32, u32) {
            warps.iter().copied().reduce(combine).unwrap()
        };

        // Warp 0 winner: (-0.0, 0), Warp 1 winner: (+0.0, 32), rest: (-1.0, 64/96).
        // Serial strict `>` produces (-0.0, 0) with exact negative-zero bits 0x8000_0000!
        let (v0, i0) = reduce_warps(&[(-0.0f32, 0), (0.0f32, 32), (-1.0f32, 64), (-1.0f32, 96)]);
        assert_eq!(i0, 0);
        assert_eq!(
            v0.to_bits(),
            (-0.0f32).to_bits(),
            "md548w #4: (-0.0, 0) vs (+0.0, 32) must preserve (-0.0, 0) bits (0x8000_0000), not +0.0!"
        );
        // Reversed warp order must still select (-0.0, 0) with exact -0.0 bits.
        let (v1, i1) = reduce_warps(&[(0.0f32, 32), (-0.0f32, 0), (-1.0f32, 64), (-1.0f32, 96)]);
        assert_eq!(i1, 0);
        assert_eq!(v1.to_bits(), (-0.0f32).to_bits());

        // Unsigned U32 tie-break across 2^31: 0x7FFF_FFFF precedes 0x8000_0000.
        let (vu, iu) = reduce_warps(&[(1.0f32, 0x8000_0000), (1.0f32, 0x7FFF_FFFF)]);
        assert_eq!(vu, 1.0f32);
        assert_eq!(
            iu, 0x7FFF_FFFF,
            "md548w #4: unsigned U32 tie-break must pick 0x7FFF_FFFF over 0x8000_0000"
        );
    }

    /// True multi-warp native execution oracle for cross-warp CTA-coop ArgMax
    /// (`block_dim_x = 64` across multiple subgroups/warps with real SMEM Pass 1,
    /// `barrier_shared()`, SMEM Pass 2, and atomic `combine_argmax_pair`):
    /// verifies exact signed-zero bit preservation for `(-0.0, 0)` vs `(+0.0, 32)`
    /// and reversed / boundary-crossing cases against the serial semantic oracle.
    #[test]
    fn s2_cross_warp_argmax_signed_zero_bit_preservation_oracle() {
        use crate::cpu::{CpuIsa, CpuSimdEmitter};
        use seismic_schedule::{GlobalSlot, ScratchValueKey, ValueReplicationScope};

        let host_isa = if cfg!(target_arch = "aarch64") {
            CpuIsa::ArmNeonSdot
        } else {
            CpuIsa::X86Avx512Vnni
        };
        let block_dim_x = 64u32;
        let subgroup = host_isa.native_simd_lanes();
        assert!(
            block_dim_x > subgroup && block_dim_x % subgroup == 0,
            "oracle test requires multi-warp/multi-subgroup CTA (block_dim_x={block_dim_x}, subgroup={subgroup})"
        );
        let num_warps = block_dim_x / subgroup;

        let loop_ax = AxisId(0);
        let max_val_carry = ValId(1);
        let max_idx_carry = ValId(2);
        let cand_val = ValId(3);
        let cmp = ValId(4);
        let next_max_val = ValId(5);
        let next_max_idx = ValId(6);

        let mut body = make_argmax_block(
            loop_ax,
            max_val_carry,
            max_idx_carry,
            cand_val,
            cmp,
            next_max_val,
            next_max_idx,
            PureExpr::Cast {
                arg: Box::new(PureExpr::Axis(loop_ax)),
                from: DType::U32,
                to: DType::I32,
            },
            vec![],
        );
        body.yields.clear();

        let carries = vec![
            (
                max_val_carry,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())),
                PureExpr::Val(next_max_val),
            ),
            (
                max_idx_carry,
                DType::I32,
                PureExpr::Const(ReferenceScalar::I32(-1)),
                PureExpr::Val(next_max_idx),
            ),
        ];

        let mut allocations = HashMap::new();
        for (vid, byte_off) in [(max_val_carry, 0u64), (max_idx_carry, 4u64)] {
            let key = ScratchValueKey::Ssa(vid);
            allocations.insert(
                key,
                super::test_device::make_val_alloc(
                    key,
                    0,
                    None,
                    None,
                    Some(GlobalSlot::static_slot(byte_off, 4, 4)),
                    ValueReplicationScope::Invocation,
                ),
            );
        }
        let dag_plan = super::test_device::make_dag_plan(allocations, HashMap::new(), vec![0]);

        let mut ctx = LoweringContext::default().with_dag_scratch_plan(0, Some(1), dag_plan);
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi
            .tensor_strides
            .insert(TensorId(0), vec![SymExpr::Const(1)]);
        ctx.index = std::mem::take(&mut ctx.index)
            .into_builder()
            .val_dtype(max_val_carry, DType::F32)
            .val_dtype(max_idx_carry, DType::I32)
            .build();

        let emitter = CpuSimdEmitter::new(host_isa, "s2_cross_warp_argmax_signed_zero");
        let env = LowerEnv::with_block_dim_x(&ctx, Some(block_dim_x));
        env.state.borrow_mut().root_execution_mode =
            seismic_schedule::RootExecutionMode::ParallelGrid;
        env.ensure_cta_reduce_smem_base(&emitter, num_warps);

        let lowered = try_lower_cta_coop_carry_for(
            &emitter,
            loop_ax,
            &SymExpr::Const(0),
            emitter.const_u32(0),
            emitter.const_u32(block_dim_x),
            &SymExpr::Const(i64::from(block_dim_x)),
            &SymExpr::Const(1),
            &carries,
            &body,
            &env,
        )
        .expect("try_lower_cta_coop_carry_for must succeed");
        assert!(lowered, "S2 multi-warp ArgMax must lower");

        let compiled = emitter
            .compile_native()
            .expect("compile native multi-warp ArgMax oracle");

        let run_oracle = |xs: &[f32; 64]| -> (f32, i32) {
            let mut ws = [0u32; 2];
            let bufs = [xs.as_ptr() as u64, ws.as_mut_ptr() as u64];
            unsafe {
                compiled.call(&bufs, &[], [0, 0, 0], block_dim_x);
            }
            (f32::from_bits(ws[0]), ws[1] as i32)
        };

        // Case 1: (-0.0, 0) in warp 0 vs (+0.0, 32) in second half -> must keep (-0.0, 0) bits!
        let mut xs1 = [-1.0f32; 64];
        xs1[0] = -0.0f32;
        xs1[32] = 0.0f32;
        let (v1, i1) = run_oracle(&xs1);
        assert_eq!(i1, 0, "S2 oracle case 1: earliest tie index must be 0");
        assert_eq!(
            v1.to_bits(),
            (-0.0f32).to_bits(),
            "S2 oracle case 1: (-0.0, 0) vs (+0.0, 32) MUST preserve -0.0 bits (0x8000_0000), got {:#010x}",
            v1.to_bits()
        );

        // Case 2: (+0.0, 0) vs (-0.0, 32) -> must keep (+0.0, 0) bits (0x0000_0000).
        let mut xs2 = [-1.0f32; 64];
        xs2[0] = 0.0f32;
        xs2[32] = -0.0f32;
        let (v2, i2) = run_oracle(&xs2);
        assert_eq!(i2, 0, "S2 oracle case 2: earliest tie index must be 0");
        assert_eq!(
            v2.to_bits(),
            0.0f32.to_bits(),
            "S2 oracle case 2: (+0.0, 0) vs (-0.0, 32) MUST preserve +0.0 bits (0x0000_0000), got {:#010x}",
            v2.to_bits()
        );

        // Case 3: cross-warp boundary (-0.0, 31) vs (+0.0, 32) -> must keep (-0.0, 31) bits!
        let mut xs3 = [-1.0f32; 64];
        xs3[31] = -0.0f32;
        xs3[32] = 0.0f32;
        let (v3, i3) = run_oracle(&xs3);
        assert_eq!(i3, 31, "S2 oracle case 3: earliest tie index must be 31");
        assert_eq!(
            v3.to_bits(),
            (-0.0f32).to_bits(),
            "S2 oracle case 3: (-0.0, 31) vs (+0.0, 32) MUST preserve -0.0 bits, got {:#010x}",
            v3.to_bits()
        );

        // Case 4: (-0.0, 32) vs (+0.0, 33) -> must keep (-0.0, 32) bits!
        let mut xs4 = [-1.0f32; 64];
        xs4[32] = -0.0f32;
        xs4[33] = 0.0f32;
        let (v4, i4) = run_oracle(&xs4);
        assert_eq!(i4, 32, "S2 oracle case 4: earliest tie index must be 32");
        assert_eq!(
            v4.to_bits(),
            (-0.0f32).to_bits(),
            "S2 oracle case 4: (-0.0, 32) vs (+0.0, 33) MUST preserve -0.0 bits, got {:#010x}",
            v4.to_bits()
        );
    }

}
