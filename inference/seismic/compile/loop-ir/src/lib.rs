//! Layer 1: Computation IR (`seismic-loop-ir`).
//!
//! Depends ONLY on `seismic-lang` — zero hardware, zero schedule, zero backend
//! dependencies by construction.
//!
//! Core type-level invariants:
//! - `PureExpr` cannot contain `Load`, `Store`, `Atomic`, `Div`, or `Rem`:
//!   `PureExpr::Select` can never eagerly evaluate a guarded memory read or trap.
//! - Control flow (`Stmt::If`, `Stmt::For`, `Stmt::While`) stays structured:
//!   host-device acquire/failure wait loops lift directly to `Stmt::While` with
//!   `Stmt::Atomic { op: AtomicOp::LoadAcquireU64, .. }`.
//! - `PureExpr::Fma` is distinct from `PureExpr::Binary(Add, Mul(..), ..)`:
//!   exact rounding boundaries are preserved without op-name dispatch.

use std::collections::{BTreeMap, HashMap, HashSet};

use seismic_lang::syntax::ast::{BinaryOp, UnaryOp};
use seismic_lang::ids::{RepresentationConversionId, RepresentationId};
use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::{ConversionLayout, Layout};
use seismic_lang::types::DType;

pub mod analysis;
pub(crate) mod bounds;
pub mod interp;
pub mod lift;
pub mod v2;
pub(crate) mod opt;
#[cfg(test)]
mod boundary_oracle;
pub(crate) mod opt_deforest;
pub(crate) mod opt_recurrence;

pub use analysis::{
    collect_used_vals_in_expr, collect_used_vals_in_region_value, collect_used_vals_in_stmt,
    AccessKind, AccessSummary, AliasTable, EffectMask, IrVisitor, ProgramAnalysis, TensorAccess,
};
pub use interp::{
    eval_program, eval_program_with_hook, AtomicAcquireHook, InterpArg, InterpOutcome,
    InterpTensor, InterpValue,
};
pub use seismic_lang::registry::QuantizedComponent;
pub use lift::lift_entry;
pub use opt::RangeFacts;

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct ValId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StorageId(pub u32);

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct TensorId(pub u32);

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct AxisId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct WorkDomainId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct StmtId(pub u32);

/// Transitional 2-state projection of [`seismic_lang::precision::PrecisionContract`]
/// carried on [`LoopProgram`].
///
/// [`seismic_lang::precision::PrecisionContract`] is the single owner of
/// precision semantics across all crates; `AdmitContract` exists only as a
/// thin bridge for existing `LoopIR` call sites and is derived mechanically
/// from `PrecisionContract` (EP2: zero competing precision authorities).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum AdmitContract {
    /// Preserves exact operation order, rounding points, and exceptional values.
    Exact,
    /// Permits associative reassociation and hardware-native operand views within
    /// the model's admitted precision budget.
    Standard,
}

impl From<&seismic_lang::precision::PrecisionContract> for AdmitContract {
    fn from(contract: &seismic_lang::precision::PrecisionContract) -> Self {
        if contract.is_exact() {
            Self::Exact
        } else {
            Self::Standard
        }
    }
}

impl From<seismic_lang::precision::PrecisionContract> for AdmitContract {
    fn from(contract: seismic_lang::precision::PrecisionContract) -> Self {
        Self::from(&contract)
    }
}

impl From<AdmitContract> for seismic_lang::precision::PrecisionContract {
    fn from(admit: AdmitContract) -> Self {
        match admit {
            AdmitContract::Exact => Self::Exact,
            AdmitContract::Standard => Self::default_fidelity_margin(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageAccess {
    DeviceRead,
    DeviceReadWrite,
    HostRead,
    HostWrite,
    Awaited,
    Slab { writable: bool },
}

impl StorageAccess {
    pub const fn is_mutable(self) -> bool {
        matches!(
            self,
            Self::DeviceReadWrite | Self::HostWrite | Self::Awaited | Self::Slab { writable: true }
        )
    }

    pub const fn is_host_visible(self) -> bool {
        matches!(self, Self::HostRead | Self::HostWrite | Self::Awaited)
    }

    /// Monotonic coherence rank: `DeviceLocal (0) < HostVisible (1) < Awaited (2)`.
    pub const fn coherence_rank(self) -> u8 {
        match self {
            Self::Awaited => 2,
            Self::HostRead | Self::HostWrite => 1,
            Self::DeviceRead | Self::DeviceReadWrite | Self::Slab { .. } => 0,
        }
    }

    /// Monotonically promote this access's coherence class to at least
    /// `required` while preserving read-only vs mutable distinction and
    /// `Slab` identity.
    pub const fn promote_coherence(self, required: Self) -> Self {
        match (self, required) {
            (
                Self::DeviceRead | Self::DeviceReadWrite | Self::HostRead | Self::HostWrite,
                Self::Awaited,
            ) => Self::Awaited,
            (Self::DeviceRead, Self::HostRead | Self::HostWrite) => Self::HostRead,
            (Self::DeviceReadWrite, Self::HostRead | Self::HostWrite) => Self::HostWrite,
            _ => self,
        }
    }
}

/// Symbolic integer expression for tensor extents, strides, and loop bounds.
#[derive(
    Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum SymExpr {
    Const(i64),
    Param(ValId),
    Axis(AxisId),
    Extent { tensor: TensorId, axis: usize },
    Add(Box<SymExpr>, Box<SymExpr>),
    Sub(Box<SymExpr>, Box<SymExpr>),
    Mul(Box<SymExpr>, Box<SymExpr>),
    FloorDiv(Box<SymExpr>, Box<SymExpr>),
    CeilDiv(Box<SymExpr>, Box<SymExpr>),
    Max(Box<SymExpr>, Box<SymExpr>),
    Min(Box<SymExpr>, Box<SymExpr>),
}

/// Hard cap on polynomial terms during `SymExpr::simplify()` to guarantee
/// bounded-time, total termination on deeply factored expressions.
const MAX_SIMPLIFY_POLY_TERMS: usize = 64;

type Poly = BTreeMap<Vec<SymExpr>, i64>;

fn poly_add(mut a: Poly, b: Poly, sign: i64) -> Option<Poly> {
    for (mono, coeff) in b {
        let delta = coeff.checked_mul(sign)?;
        let next = a.get(&mono).copied().unwrap_or(0).checked_add(delta)?;
        if next == 0 {
            a.remove(&mono);
        } else {
            a.insert(mono, next);
            if a.len() > MAX_SIMPLIFY_POLY_TERMS {
                return None;
            }
        }
    }
    Some(a)
}

fn poly_mul(a: Poly, b: Poly) -> Option<Poly> {
    if a.is_empty() || b.is_empty() {
        return Some(BTreeMap::new());
    }
    if a.len().saturating_mul(b.len()) > MAX_SIMPLIFY_POLY_TERMS * 4 {
        return None;
    }
    let mut out: Poly = BTreeMap::new();
    for (ma, ca) in &a {
        for (mb, cb) in &b {
            let prod_c = ca.checked_mul(*cb)?;
            let mut m = Vec::with_capacity(ma.len() + mb.len());
            m.extend(ma.iter().cloned());
            m.extend(mb.iter().cloned());
            m.sort();
            let next = out.get(&m).copied().unwrap_or(0).checked_add(prod_c)?;
            if next == 0 {
                out.remove(&m);
            } else {
                out.insert(m, next);
                if out.len() > MAX_SIMPLIFY_POLY_TERMS {
                    return None;
                }
            }
        }
    }
    Some(out)
}

fn sym_to_poly(expr: &SymExpr) -> Option<Poly> {
    match expr {
        SymExpr::Const(0) => Some(BTreeMap::new()),
        SymExpr::Const(c) => Some(BTreeMap::from([(Vec::new(), *c)])),
        SymExpr::Add(a, b) => poly_add(sym_to_poly(a)?, sym_to_poly(b)?, 1),
        SymExpr::Sub(a, b) => poly_add(sym_to_poly(a)?, sym_to_poly(b)?, -1),
        SymExpr::Mul(a, b) => {
            if let Some(p) = sym_to_poly(a).and_then(|pa| sym_to_poly(b).and_then(|pb| poly_mul(pa, pb))) {
                Some(p)
            } else {
                Some(BTreeMap::from([(vec![expr.clone()], 1)]))
            }
        }
        other => Some(BTreeMap::from([(vec![other.clone()], 1)])),
    }
}

fn poly_to_sym(poly: &Poly) -> Option<SymExpr> {
    if poly.is_empty() {
        return Some(SymExpr::Const(0));
    }
    let monomial_term = |mono: &[SymExpr], abs_coeff: i64| -> SymExpr {
        let prod = mono
            .iter()
            .cloned()
            .reduce(|a, b| SymExpr::Mul(Box::new(a), Box::new(b)))
            .expect("non-empty monomial");
        if abs_coeff == 1 {
            prod
        } else {
            SymExpr::Mul(Box::new(SymExpr::Const(abs_coeff)), Box::new(prod))
        }
    };

    let mut pos_terms = Vec::new();
    let mut neg_terms = Vec::new();
    let mut const_coeff = 0i64;
    for (mono, &coeff) in poly {
        if mono.is_empty() {
            const_coeff = coeff;
            continue;
        }
        if coeff > 0 {
            pos_terms.push(monomial_term(mono, coeff));
        } else {
            neg_terms.push(monomial_term(mono, coeff.checked_neg()?));
        }
    }
    if const_coeff > 0 {
        pos_terms.push(SymExpr::Const(const_coeff));
    } else if const_coeff < 0 {
        if pos_terms.is_empty() && neg_terms.is_empty() {
            return Some(SymExpr::Const(const_coeff));
        }
        neg_terms.push(SymExpr::Const(const_coeff.checked_neg()?));
    }

    if let Some(mut acc) = pos_terms
        .into_iter()
        .reduce(|a, b| SymExpr::Add(Box::new(a), Box::new(b)))
    {
        for neg in neg_terms {
            acc = SymExpr::Sub(Box::new(acc), Box::new(neg));
        }
        Some(acc)
    } else {
        let mut acc = SymExpr::Const(0);
        for neg in neg_terms {
            acc = SymExpr::Sub(Box::new(acc), Box::new(neg));
        }
        Some(acc)
    }
}

fn sym_axis_and_node_count(expr: &SymExpr) -> (usize, usize) {
    match expr {
        SymExpr::Axis(_) => (1, 1),
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => (0, 1),
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            let (aa, na) = sym_axis_and_node_count(a);
            let (ab, nb) = sym_axis_and_node_count(b);
            (aa + ab, 1 + na + nb)
        }
    }
}

fn simplify_additive(local: SymExpr) -> SymExpr {
    if matches!(
        local,
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Axis(_) | SymExpr::Extent { .. }
    ) {
        return local;
    }
    if let Some(candidate) = sym_to_poly(&local).and_then(|p| poly_to_sym(&p)) {
        if sym_axis_and_node_count(&candidate) < sym_axis_and_node_count(&local) {
            return candidate;
        }
    }
    local
}

impl SymExpr {
    /// Returns `true` if `self` contains `SymExpr::Extent { tensor: target_tensor, axis: target_axis }`
    /// anywhere in its expression tree.
    pub fn mentions_extent(&self, target_tensor: TensorId, target_axis: usize) -> bool {
        match self {
            SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Axis(_) => false,
            SymExpr::Extent { tensor, axis } => *tensor == target_tensor && *axis == target_axis,
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                a.mentions_extent(target_tensor, target_axis)
                    || b.mentions_extent(target_tensor, target_axis)
            }
        }
    }

    /// Total, terminating algebraic simplification for symbolic integer expressions.
    ///
    /// Performs bottom-up constant folding, identity elimination (`+0`, `-0`,
    /// `*0`, `*1`, `/1`), exact factor cancellation in divisions, and bounded
    /// affine/polynomial distribution with linear-term cancellation so loop
    /// axes that cancel out (e.g. `(axis + 1) * stride - axis * stride`)
    /// collapse to loop-invariant expressions.
    pub fn simplify(&self) -> SymExpr {
        match self {
            SymExpr::Add(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                let local = match (a, b) {
                    (SymExpr::Const(x), SymExpr::Const(y)) => SymExpr::Const(x.saturating_add(y)),
                    (SymExpr::Const(0), b) => b,
                    (a, SymExpr::Const(0)) => a,
                    (a, b) => SymExpr::Add(Box::new(a), Box::new(b)),
                };
                simplify_additive(local)
            }
            SymExpr::Sub(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                let local = match (a, b) {
                    (SymExpr::Const(x), SymExpr::Const(y)) => SymExpr::Const(x.saturating_sub(y)),
                    (a, SymExpr::Const(0)) => a,
                    (a, b) if a == b => SymExpr::Const(0),
                    (a, b) => SymExpr::Sub(Box::new(a), Box::new(b)),
                };
                simplify_additive(local)
            }
            SymExpr::Mul(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (a, b) {
                    (SymExpr::Const(x), SymExpr::Const(y)) => SymExpr::Const(x.saturating_mul(y)),
                    (SymExpr::Const(0), _) | (_, SymExpr::Const(0)) => SymExpr::Const(0),
                    (SymExpr::Const(1), x) | (x, SymExpr::Const(1)) => x,
                    (SymExpr::Mul(x, y), SymExpr::Const(c2)) => match (*x, *y) {
                        (SymExpr::Const(c1), other) | (other, SymExpr::Const(c1)) => {
                            match c1.checked_mul(c2) {
                                Some(0) => SymExpr::Const(0),
                                Some(1) => other,
                                Some(c) => SymExpr::Mul(Box::new(SymExpr::Const(c)), Box::new(other)),
                                None => SymExpr::Mul(
                                    Box::new(SymExpr::Mul(
                                        Box::new(SymExpr::Const(c1)),
                                        Box::new(other),
                                    )),
                                    Box::new(SymExpr::Const(c2)),
                                ),
                            }
                        }
                        (x, y) => SymExpr::Mul(
                            Box::new(SymExpr::Mul(Box::new(x), Box::new(y))),
                            Box::new(SymExpr::Const(c2)),
                        ),
                    },
                    (SymExpr::Const(c1), SymExpr::Mul(x, y)) => match (*x, *y) {
                        (SymExpr::Const(c2), other) | (other, SymExpr::Const(c2)) => {
                            match c1.checked_mul(c2) {
                                Some(0) => SymExpr::Const(0),
                                Some(1) => other,
                                Some(c) => SymExpr::Mul(Box::new(SymExpr::Const(c)), Box::new(other)),
                                None => SymExpr::Mul(
                                    Box::new(SymExpr::Const(c1)),
                                    Box::new(SymExpr::Mul(
                                        Box::new(SymExpr::Const(c2)),
                                        Box::new(other),
                                    )),
                                ),
                            }
                        }
                        (x, y) => SymExpr::Mul(
                            Box::new(SymExpr::Const(c1)),
                            Box::new(SymExpr::Mul(Box::new(x), Box::new(y))),
                        ),
                    },
                    (a, b) => SymExpr::Mul(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::FloorDiv(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (_, SymExpr::Const(1)) => a,
                    (SymExpr::Const(0), SymExpr::Const(y)) if *y > 0 => SymExpr::Const(0),
                    (SymExpr::Const(x), SymExpr::Const(y)) if *y > 0 => {
                        SymExpr::Const(x.div_euclid(*y))
                    }
                    // (b * x) / b == x, (x * b) / b == x
                    (SymExpr::Mul(x, y), _) if b != SymExpr::Const(0) && *x.as_ref() == b => {
                        y.as_ref().clone()
                    }
                    (SymExpr::Mul(x, y), _) if b != SymExpr::Const(0) && *y.as_ref() == b => {
                        x.as_ref().clone()
                    }
                    (SymExpr::Mul(x, y), SymExpr::Const(c2)) if *c2 > 0 => match (x.as_ref(), y.as_ref()) {
                        (SymExpr::Const(c1), other) | (other, SymExpr::Const(c1))
                            if *c1 % *c2 == 0 =>
                        {
                            match c1 / c2 {
                                0 => SymExpr::Const(0),
                                1 => other.clone(),
                                q => SymExpr::Mul(
                                    Box::new(SymExpr::Const(q)),
                                    Box::new(other.clone()),
                                ),
                            }
                        }
                        _ => SymExpr::FloorDiv(Box::new(a), Box::new(b)),
                    },
                    _ => SymExpr::FloorDiv(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::CeilDiv(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (_, SymExpr::Const(1)) => a,
                    (SymExpr::Const(0), SymExpr::Const(y)) if *y > 0 => SymExpr::Const(0),
                    (SymExpr::Const(x), SymExpr::Const(y)) if *x >= 0 && *y > 0 => {
                        let q = (i128::from(*x) + i128::from(*y) - 1) / i128::from(*y);
                        SymExpr::Const(q as i64)
                    }
                    (SymExpr::Mul(x, y), SymExpr::Const(c2)) if *c2 > 0 => match (x.as_ref(), y.as_ref()) {
                        (SymExpr::Const(c1), other) | (other, SymExpr::Const(c1))
                            if *c1 % *c2 == 0 =>
                        {
                            match c1 / c2 {
                                0 => SymExpr::Const(0),
                                1 => other.clone(),
                                q => SymExpr::Mul(
                                    Box::new(SymExpr::Const(q)),
                                    Box::new(other.clone()),
                                ),
                            }
                        }
                        _ => SymExpr::CeilDiv(Box::new(a), Box::new(b)),
                    },
                    _ => SymExpr::CeilDiv(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::Max(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (SymExpr::Const(x), SymExpr::Const(y)) => SymExpr::Const((*x).max(*y)),
                    _ if a == b => a,
                    _ => SymExpr::Max(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::Min(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (SymExpr::Const(x), SymExpr::Const(y)) => SymExpr::Const((*x).min(*y)),
                    _ if a == b => a,
                    _ => SymExpr::Min(Box::new(a), Box::new(b)),
                }
            }
            other => other.clone(),
        }
    }

    /// Simplify a `SymExpr` using ONLY rewrites that are exact in emitted
    /// modular `u32` arithmetic (no unbounded algebraic cancellation across
    /// division).
    ///
    /// In particular, `FloorDiv(Mul(P, 16), P)` is NOT simplified to `16`
    /// because at `P = 2^28` the emitted `u32` product `P * 16` wraps to `0`
    /// (so `(P * 16) / P == 0`, not `16`), and at `P = 0` it divides by zero.
    /// Division cancellation is only permitted when the intermediate product
    /// is provably within `0..=u32::MAX` without wrapping and the divisor is
    /// provably `>= 1` and `<= u32::MAX`.
    pub fn simplify_u32_exact(&self) -> SymExpr {
        const U32_MAX_I64: i64 = u32::MAX as i64;
        let in_u32 = |v: i64| (0..=U32_MAX_I64).contains(&v);
        match self {
            SymExpr::Add(a, b) => {
                let a = a.simplify_u32_exact();
                let b = b.simplify_u32_exact();
                match (a, b) {
                    (SymExpr::Const(x), SymExpr::Const(y))
                        if in_u32(x) && in_u32(y) && x.checked_add(y).is_some_and(in_u32) =>
                    {
                        SymExpr::Const(x + y)
                    }
                    (SymExpr::Const(0), b) => b,
                    (a, SymExpr::Const(0)) => a,
                    (a, b) => SymExpr::Add(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::Sub(a, b) => {
                let a = a.simplify_u32_exact();
                let b = b.simplify_u32_exact();
                match (a, b) {
                    (SymExpr::Const(x), SymExpr::Const(y))
                        if in_u32(x) && in_u32(y) && x >= y =>
                    {
                        SymExpr::Const(x - y)
                    }
                    (a, SymExpr::Const(0)) => a,
                    (a, b) if a == b => SymExpr::Const(0),
                    (SymExpr::Add(x, y), b) if *x == b => *y,
                    (SymExpr::Add(x, y), b) if *y == b => *x,
                    (a, b) => SymExpr::Sub(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::Mul(a, b) => {
                let a = a.simplify_u32_exact();
                let b = b.simplify_u32_exact();
                match (a, b) {
                    (SymExpr::Const(x), SymExpr::Const(y))
                        if in_u32(x) && in_u32(y) && x.checked_mul(y).is_some_and(in_u32) =>
                    {
                        SymExpr::Const(x * y)
                    }
                    (SymExpr::Const(0), _) | (_, SymExpr::Const(0)) => SymExpr::Const(0),
                    (SymExpr::Const(1), x) | (x, SymExpr::Const(1)) => x,
                    (a, b) => SymExpr::Mul(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::FloorDiv(a, b) => {
                let a = a.simplify_u32_exact();
                let b = b.simplify_u32_exact();
                match (&a, &b) {
                    (_, SymExpr::Const(1)) => a,
                    (SymExpr::Const(0), SymExpr::Const(y)) if *y >= 1 && *y <= U32_MAX_I64 => {
                        SymExpr::Const(0)
                    }
                    (SymExpr::Const(x), SymExpr::Const(y))
                        if in_u32(*x) && *y >= 1 && *y <= U32_MAX_I64 =>
                    {
                        SymExpr::Const(*x / *y)
                    }
                    _ => SymExpr::FloorDiv(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::CeilDiv(a, b) => {
                let a = a.simplify_u32_exact();
                let b = b.simplify_u32_exact();
                match (&a, &b) {
                    (_, SymExpr::Const(1)) => a,
                    (SymExpr::Const(0), SymExpr::Const(y)) if *y >= 1 && *y <= U32_MAX_I64 => {
                        SymExpr::Const(0)
                    }
                    (SymExpr::Const(x), SymExpr::Const(y))
                        if in_u32(*x) && *y >= 1 && *y <= U32_MAX_I64 =>
                    {
                        let q = (u64::try_from(*x).unwrap()).div_ceil(u64::try_from(*y).unwrap());
                        SymExpr::Const(q as i64)
                    }
                    _ => SymExpr::CeilDiv(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::Max(a, b) => {
                let a = a.simplify_u32_exact();
                let b = b.simplify_u32_exact();
                match (&a, &b) {
                    (SymExpr::Const(x), SymExpr::Const(y)) if in_u32(*x) && in_u32(*y) => {
                        SymExpr::Const((*x).max(*y))
                    }
                    _ if a == b => a,
                    _ => SymExpr::Max(Box::new(a), Box::new(b)),
                }
            }
            SymExpr::Min(a, b) => {
                let a = a.simplify_u32_exact();
                let b = b.simplify_u32_exact();
                match (&a, &b) {
                    (SymExpr::Const(x), SymExpr::Const(y)) if in_u32(*x) && in_u32(*y) => {
                        SymExpr::Const((*x).min(*y))
                    }
                    _ if a == b => a,
                    _ => SymExpr::Min(Box::new(a), Box::new(b)),
                }
            }
            other => other.clone(),
        }
    }
}

/// Physical slab-table resolution for noncontiguous expert/cache lenders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlabBacking {
    pub table_storage: StorageId,
    pub page_bytes: SymExpr,
    pub writable: bool,
}

/// Physical view metadata attached directly to a tensor binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalView {
    pub storage: StorageId,
    pub repr: RepresentationId,
    pub decoded_dtype: DType,
    pub extents: Vec<SymExpr>,
    pub strides: Vec<SymExpr>,
    pub byte_offset: SymExpr,
    pub generation: u64,
    pub access: StorageAccess,
    pub slab: Option<SlabBacking>,
}

/// Per-use precision/alias authority attached to each specific operand site
/// `(consumer, operand_idx)` — distinguishing two uses of the same `ValId` at
/// different operand positions (e.g. `streams.seismic` dual uses, MLA `AB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UseEdge {
    pub consumer: StmtId,
    pub operand_idx: u16,
    pub val: ValId,
    pub rounded_repr: Option<RepresentationId>,
    pub exact_required: bool,
}

/// Unified typed value yielded by any region (`Block`, `If` join, `Return`, or entry).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum RegionValue {
    Scalar(PureExpr, DType),
    Tensor(TensorId),
    Tuple(Vec<RegionValue>),
}

/// Unified typed parameter accepted by a region (`Block`, `If`, `For`, `While`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RegionParam {
    Scalar(ValId, DType),
    Tensor(TensorId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorRole {
    Input,
    Output,
    InOut,
    Scratch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDecl {
    pub id: TensorId,
    pub view: PhysicalView,
    pub role: TensorRole,
}

/// Pure, total, side-effect-free scalar expression.
///
/// By construction, `PureExpr` CANNOT contain `Load`, `Store`, `Atomic`, `Div`,
/// or `Rem`. Any memory access or potentially trapping op is a `Stmt` inside a
/// structured `Block`, making speculative OOB reads through `Select` impossible.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PureExpr {
    Const(ReferenceScalar),
    Val(ValId),
    Axis(AxisId),
    Extent { tensor: TensorId, axis: usize },
    Unary { op: UnaryOp, arg: Box<PureExpr>, dtype: DType },
    /// Pure math intrinsic (exp, log, sqrt, rsqrt, sin, cos, rint, abs, min, max).
    Math { op: PureMathOp, args: Vec<PureExpr>, dtype: DType },
    /// Pure binary op (never `Div`/`Rem` — those are `Stmt::DivRem`).
    Binary { op: PureBinaryOp, lhs: Box<PureExpr>, rhs: Box<PureExpr>, dtype: DType },
    /// Explicit fused multiply-add `a * b + c`, distinct from `Add(Mul(a, b), c)`.
    Fma { a: Box<PureExpr>, b: Box<PureExpr>, c: Box<PureExpr>, dtype: DType },
    /// Explicit representation rounding boundary (e.g. `streams.seismic` dual uses,
    /// fresh KV cache rounding) preserved before DCE.
    RoundTo { arg: Box<PureExpr>, repr: RepresentationId, dtype: DType },
    Cast { arg: Box<PureExpr>, from: DType, to: DType },
    Bitcast { arg: Box<PureExpr>, to: DType },
    /// Total select over pure sub-expressions only.
    Select {
        cond: Box<PureExpr>,
        then_val: Box<PureExpr>,
        else_val: Box<PureExpr>,
        dtype: DType,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PureMathOp {
    Abs,
    Min,
    Max,
    Sqrt,
    Rsqrt,
    Exp,
    Exp2,
    Log,
    Sin,
    Cos,
    Tanh,
    Rint,
}

/// Side-effect-free, non-trapping binary operators permitted inside `PureExpr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PureBinaryOp {
    Add,
    Sub,
    Mul,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    LogicalAnd,
    LogicalOr,
}

impl PureBinaryOp {
    /// Rejects trapping integer division/remainder from entering `PureExpr`.
    pub const fn from_lang(op: BinaryOp) -> Option<Self> {
        match op {
            BinaryOp::Add => Some(Self::Add),
            BinaryOp::Sub => Some(Self::Sub),
            BinaryOp::Mul => Some(Self::Mul),
            BinaryOp::BitAnd => Some(Self::BitAnd),
            BinaryOp::BitOr => Some(Self::BitOr),
            BinaryOp::BitXor => Some(Self::BitXor),
            BinaryOp::Shl => Some(Self::Shl),
            BinaryOp::Shr => Some(Self::Shr),
            BinaryOp::Eq => Some(Self::Eq),
            BinaryOp::Ne => Some(Self::Ne),
            BinaryOp::Lt => Some(Self::Lt),
            BinaryOp::Le => Some(Self::Le),
            BinaryOp::Gt => Some(Self::Gt),
            BinaryOp::Ge => Some(Self::Ge),
            BinaryOp::And => Some(Self::LogicalAnd),
            BinaryOp::Or => Some(Self::LogicalOr),
            BinaryOp::Div | BinaryOp::Rem => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MemoryOrdering {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SyncScope {
    Workgroup,
    Device,
    System,
}

/// Control-flow scope token tying effectful statements (`Load`, `Store`,
/// `Atomic`, `DivRem`, `Check`) to the exact `Block` whose guards authorize them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ControlScopeId(pub u32);

/// Structured, ordered block of statements with its own work-domain ID,
/// control-scope authority, and typed region parameters/yields.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Block {
    pub scope: ControlScopeId,
    pub domain: WorkDomainId,
    pub params: Vec<RegionParam>,
    pub stmts: Vec<(StmtId, Stmt)>,
    pub yields: Vec<RegionValue>,
    /// Scratch tensors lexically declared in this block's scope.
    #[serde(default)]
    pub local_scratches: Vec<TensorId>,
}

/// Typed logical ring-slot reference and record footprint owned by `loop-ir` lift.
///
/// Captures the proven slot identity, generation stamp, contiguous record
/// footprint (`16` bytes for mandatory `(SLOT_REQUEST, SLOT_ANSWER)`, `32` bytes
/// when watchdog `(SLOT_PULSE, SLOT_EXPIRED)` words are also statically proven
/// in bounds), required tensor origin byte alignment (`8` or `16`), write
/// permission, and minimum bound physical tensor byte length.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RingSlotRef {
    /// Base physical tensor holding the slot ring.
    pub tensor: TensorId,
    /// Logical innermost slot coordinate expression.
    pub slot_expr: PureExpr,
    /// Generation / step sequence expression (`q`).
    pub gen_expr: PureExpr,
    /// Proven contiguous record footprint in bytes (`16` or `32`).
    pub record_bytes: u32,
    /// Minimum required tensor origin byte alignment (`8` or `16`).
    pub origin_align_bytes: u32,
    /// Whether the underlying slot tensor permits watchdog writes (`&await mut` / mutable).
    pub writable: bool,
    /// Minimum total byte length required on the bound physical tensor view.
    #[serde(default)]
    pub min_bytes: u64,
}

/// Logical view bound preserved across view resolution for `AtomicOp::AwaitSlot`.
///
/// Resolving a subview (e.g. `sub = x[0..4]` of `[8] i32`) to base physical
/// tensor `x` would otherwise drop `sub`'s narrower extent `4`, allowing a
/// watchdog write to escape into neighboring words `x[4..8]`. Preserving this
/// bound ensures codegen intersects BOTH the physical tensor's remaining
/// elements and the logical view's remaining elements.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SlotViewBound {
    /// The logical view's innermost axis maps contiguously (unit-stride) onto
    /// the base physical tensor's innermost axis, with logical extent
    /// `last_extent` and logical index `last_index`.
    Contiguous {
        last_extent: SymExpr,
        last_index: PureExpr,
        /// Domain-proven positive constant divisors (`d > 1`) bound to their exact
        /// simplified `SymExpr` (e.g. `(SymExpr::Extent { tensor, axis }, 2)` from
        /// `where FW % 2 == 0` or `(Extent(1, 1), 10)` from `SCRATCH_SLOT * LANES`).
        /// Codegen checks stride parity and block alignment strictly against the
        /// ACTUAL ABI stride/extent `SymExpr`, never a blind axis-index bitmask.
        #[serde(default)]
        proven_divisors: Vec<(SymExpr, i64)>,
        /// Statically proven lower bound on the PHYSICAL tensor's innermost extent
        /// ONLY (never applied to a narrower or unknown logical view).
        #[serde(default)]
        phys_proven_min_extent: Option<i64>,
        /// Statically proven lower bound on the LOGICAL view's innermost extent
        /// ONLY (never substituted with the physical extent or applied to physical
        /// indices).
        #[serde(default)]
        view_proven_min_extent: Option<i64>,
        /// Typed ring-slot proof owned by `loop-ir` lift (when statically proven).
        #[serde(default)]
        ring_slot: Option<RingSlotRef>,
    },
    /// The logical view transformed the innermost axis non-contiguously
    /// (e.g. transpose swapping the last axis, column slice with `Point` on
    /// the last axis, or reshape), so multi-word slot access is invalid.
    NonContiguous,
}

/// Effectful or structured control-flow statement.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Stmt {
    /// Bind a pure expression to an SSA value.
    Let { dst: ValId, dtype: DType, expr: PureExpr },
    /// Checked division/remainder (kept as a `Stmt` so it never speculates across guards).
    DivRem {
        dst: ValId,
        is_rem: bool,
        lhs: PureExpr,
        rhs: PureExpr,
        dtype: DType,
    },
    /// Element load from a tensor, explicitly scoped to `scope` (never hoistable
    /// past its enclosing `If`/`While` control boundary).
    ///
    /// When `component` is `None`, reads the decoded logical element value.
    /// When `component` is `Some(role)`, reads that quantized component
    /// (`QuantizedComponentRead`) at `indices`.
    Load {
        scope: ControlScopeId,
        dst: ValId,
        tensor: TensorId,
        indices: Vec<PureExpr>,
        dtype: DType,
        #[serde(default)]
        component: Option<QuantizedComponent>,
    },
    /// Element store into a mutable tensor.
    Store {
        scope: ControlScopeId,
        tensor: TensorId,
        indices: Vec<PureExpr>,
        value: PureExpr,
    },
    /// Exact byte-level packed representation transfer: either a registered
    /// cross-representation conversion (`repack[U = U](source)`) or a
    /// same-representation byte copy (`dst[to, :, :] = src[from, :, :]`).
    ///
    /// Operates on one disjoint output work unit `(batch_indices, row_unit, k_unit)`
    /// of `src` into `dst`.
    Repack {
        scope: ControlScopeId,
        op: RepackOp,
        src: TensorId,
        dst: TensorId,
        /// Leading batch coordinates `0..src_rank-2` into `src` (empty for rank <= 2).
        src_batch_indices: Vec<PureExpr>,
        /// Optional dynamic byte offset added to `src`'s selected record base before
        /// reading stored packets (e.g., `LANDING_LEAD_*` for page-aligned `pread` staging).
        src_byte_offset: Option<PureExpr>,
        /// Leading batch coordinates `0..dst_rank-2` into `dst` (empty for rank <= 2).
        dst_batch_indices: Vec<PureExpr>,
        /// Row-unit coordinate (`None` for rank 1).
        row_unit: Option<PureExpr>,
        /// K-unit coordinate along the packing axis (or 16-byte chunk index for
        /// `RepackOp::Identity` on `PackedRows`).
        k_unit: PureExpr,
    },
    /// Atomic memory operation with explicit ordering and scope.
    Atomic {
        scope_id: ControlScopeId,
        dst_val: ValId,
        op: AtomicOp,
        tensor: TensorId,
        indices: Vec<PureExpr>,
        args: Vec<PureExpr>,
        ordering: MemoryOrdering,
        scope: SyncScope,
        dtype: DType,
        /// Preserved logical view extent/index bound for `AtomicOp::AwaitSlot`.
        #[serde(default)]
        slot_view: Option<SlotViewBound>,
    },
    /// Structured branch — neither arm executes unless `cond` holds.
    /// Joins carry unified `RegionValue` (scalars, tensors, or tuples).
    If {
        cond: PureExpr,
        then_block: Block,
        else_block: Block,
        /// `(result_param, then_yield, else_yield)`
        joins: Vec<(RegionParam, RegionValue, RegionValue)>,
    },
    /// Structured counted loop (parallel or sequential).
    For {
        domain: WorkDomainId,
        axis: AxisId,
        start: SymExpr,
        end: SymExpr,
        step: SymExpr,
        parallel: bool,
        /// `(carry_val, dtype, init_expr, next_expr)`
        carries: Vec<(ValId, DType, PureExpr, PureExpr)>,
        body: Block,
    },
    /// Structured condition-checked loop (e.g., host-device acquire/failure wait loops).
    While {
        domain: WorkDomainId,
        /// Statements evaluated each iteration before checking `cond`.
        cond_block: Block,
        cond: PureExpr,
        carries: Vec<(ValId, DType, PureExpr, PureExpr)>,
        body: Block,
    },
    /// Runtime invariant / bounds / alignment check (`MayFail` event).
    Check { cond: PureExpr, code: u32 },
    /// Early or terminal return from the entry function (unified `RegionValue`).
    Return { value: RegionValue },
}

/// Structural classification of a work domain derived purely from loop/dataflow
/// structure (zero op names or family switches).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkDomainKind {
    StraightLine,
    Parallel,
    Contraction,
    AssociativeReduce,
    SequentialCarry,
    ControlLoop,
}

/// Work-domain classification tracked mechanically from lift to submit/retire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkDomainStatus {
    Unassigned,
    Realized { node_idx: usize, unit: String },
    ProvenEliminated { reason: String },
    OrderedOrControl { reason: String },
    Unsupported { reason: String },
}

/// Source-derived record for every work domain in a [`LoopProgram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkDomainRecord {
    pub id: WorkDomainId,
    pub kind: WorkDomainKind,
    pub has_observable_side_effect: bool,
    pub status: WorkDomainStatus,
}

/// Operation performed by [`Stmt::Repack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RepackOp {
    /// Registered exact cross-representation conversion (`src_repr` -> `dst_repr`).
    Convert(RepresentationConversionId),
    /// Same-representation byte-for-byte copy (`src_repr == dst_repr`, non-dense).
    Identity(RepresentationId),
}

/// Exact number of 16-byte chunks in one row of a [`seismic_lang::registry::PackedRowLayout`]
/// (whose `row_stride_bytes` is always 16-byte aligned).
///
/// Single-owner symbolic counterpart of `PackedRowLayout::row_stride_bytes / 16`
/// shared between `seismic-loop-ir` loop bounds and `seismic-codegen` lowering.
pub fn packed_row_stride_chunks_sym(
    row_layout: &seismic_lang::registry::PackedRowLayout,
    k_ext: &SymExpr,
) -> SymExpr {
    let packets = SymExpr::CeilDiv(
        Box::new(k_ext.clone()),
        Box::new(SymExpr::Const(i64::from(row_layout.packet.group))),
    );
    let row_groups = if row_layout.group_multiple <= 1 {
        packets
    } else {
        let gm = i64::from(row_layout.group_multiple);
        SymExpr::Mul(
            Box::new(SymExpr::CeilDiv(
                Box::new(packets),
                Box::new(SymExpr::Const(gm)),
            )),
            Box::new(SymExpr::Const(gm)),
        )
    };
    let align16 = |e: SymExpr| {
        SymExpr::Mul(
            Box::new(SymExpr::CeilDiv(Box::new(e), Box::new(SymExpr::Const(16)))),
            Box::new(SymExpr::Const(16)),
        )
    };
    let mut cur_off: Option<SymExpr> = None;
    let mut last_bytes = SymExpr::Const(0);
    for plane in &row_layout.planes {
        let plane_bytes = SymExpr::Mul(
            Box::new(row_groups.clone()),
            Box::new(SymExpr::Const(i64::from(plane.bytes_per_group))),
        );
        cur_off = Some(match cur_off {
            None => SymExpr::Const(0),
            Some(prev_off) => align16(SymExpr::Add(Box::new(prev_off), Box::new(last_bytes))),
        });
        last_bytes = plane_bytes;
    }
    let end = match cur_off {
        None => SymExpr::Const(0),
        Some(off) => SymExpr::Add(Box::new(off), Box::new(last_bytes)),
    };
    SymExpr::CeilDiv(Box::new(end), Box::new(SymExpr::Const(16))).simplify()
}

/// Single-owner work-unit geometry for [`Stmt::Repack`].
///
/// Both `seismic-loop-ir` (parallel loop bounds) and `seismic-codegen` (byte
/// placement) derive their tiling from this descriptor so they can never disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepackUnitGeometry {
    /// Rows per tile in the destination layout (1 for `Packet`/`Rows16`,
    /// 8/16/32 for `Rows8`/`Mma16`/`Rows32`).
    pub tile_rows: u64,
    /// Rows converted by a single `row_unit` work item: 1 when rows never share
    /// destination bytes (`Packet`, `Rows16`, `Rows32`), or `tile_rows` when rows
    /// within a tile share bytes or lanes (`Rows8`, `Mma16`).
    pub rows_per_unit: u64,
    /// Storage-group packets converted by a single `k_unit` work item so adjacent
    /// work items never share destination bytes.
    pub k_unit_packets: u64,
    /// Logical values per storage group (packet) along the packing axis.
    pub group: u64,
}

/// Derive the exact disjoint work-unit geometry for a registered representation
/// conversion purely from its registry layout metadata.
pub fn repack_unit_geometry(conversion: RepresentationConversionId) -> RepackUnitGeometry {
    let info = seismic_lang::registry::representation_conversion_info(conversion);
    match info.destination_layout {
        ConversionLayout::Packet(packet) => RepackUnitGeometry {
            tile_rows: 1,
            rows_per_unit: 1,
            k_unit_packets: 1,
            group: u64::from(packet.group),
        },
        ConversionLayout::Rows(rows) => {
            let tile_rows = rows.tile_rows();
            let group = u64::from(rows.packet.group);
            let rows_per_unit = match rows.layout {
                Layout::Rows16 | Layout::Rows32 => 1,
                Layout::Rows8 | Layout::Mma16 => tile_rows,
                Layout::Packet => 1,
            };
            let chunk_packets = if rows.layout == Layout::Rows32 {
                32u64.div_ceil(group).max(1)
            } else {
                1
            };
            let k_unit_packets = u64::from(rows.group_multiple).max(chunk_packets);
            RepackUnitGeometry {
                tile_rows,
                rows_per_unit,
                k_unit_packets,
                group,
            }
        }
    }
}

/// Whole linked program lifted into unscheduled structured `LoopIR`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopProgram {
    pub source_hash: u64,
    pub params: Vec<RegionParam>,
    pub tensors: Vec<TensorDecl>,
    pub body: Block,
    pub result: RegionValue,
    pub use_edges: Vec<UseEdge>,
    pub admit: AdmitContract,
    pub work_domains: Vec<WorkDomainRecord>,
}

/// Lexical parent-child tree over [`ControlScopeId`]s in a [`Block`] hierarchy.
pub struct ScopeTree {
    parent: HashMap<ControlScopeId, Option<ControlScopeId>>,
    depth: HashMap<ControlScopeId, u32>,
}

impl ScopeTree {
    pub fn build(root: &Block) -> Self {
        let mut tree = Self {
            parent: HashMap::new(),
            depth: HashMap::new(),
        };
        tree.visit_block(root, None, 0);
        tree
    }

    fn visit_block(&mut self, block: &Block, parent: Option<ControlScopeId>, depth: u32) {
        self.parent.insert(block.scope, parent);
        self.depth.insert(block.scope, depth);
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    self.visit_block(then_block, Some(block.scope), depth + 1);
                    self.visit_block(else_block, Some(block.scope), depth + 1);
                }
                Stmt::For { body, .. } => {
                    self.visit_block(body, Some(block.scope), depth + 1);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    self.visit_block(cond_block, Some(block.scope), depth + 1);
                    self.visit_block(body, Some(block.scope), depth + 1);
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
    }

    /// Returns `true` iff `child` is `ancestor` or a lexical descendant of `ancestor`.
    pub fn is_inside(&self, mut child: ControlScopeId, ancestor: ControlScopeId) -> bool {
        loop {
            if child == ancestor {
                return true;
            }
            match self.parent.get(&child).copied().flatten() {
                Some(p) => child = p,
                None => return false,
            }
        }
    }

    /// Lowest common ancestor of two scopes in the lexical tree.
    pub fn lca(&self, mut a: ControlScopeId, mut b: ControlScopeId) -> ControlScopeId {
        let mut da = self.depth.get(&a).copied().unwrap_or(0);
        let mut db = self.depth.get(&b).copied().unwrap_or(0);
        while da > db {
            if let Some(p) = self.parent.get(&a).copied().flatten() {
                a = p;
                da -= 1;
            } else {
                break;
            }
        }
        while db > da {
            if let Some(p) = self.parent.get(&b).copied().flatten() {
                b = p;
                db -= 1;
            } else {
                break;
            }
        }
        while a != b {
            match (
                self.parent.get(&a).copied().flatten(),
                self.parent.get(&b).copied().flatten(),
            ) {
                (Some(pa), Some(pb)) => {
                    a = pa;
                    b = pb;
                }
                _ => break,
            }
        }
        a
    }
}

pub(crate) fn collect_tensor_access_scopes(
    block: &Block,
    out: &mut HashMap<TensorId, Vec<ControlScopeId>>,
) {
    fn record_rv(
        rv: &RegionValue,
        scope: ControlScopeId,
        out: &mut HashMap<TensorId, Vec<ControlScopeId>>,
    ) {
        match rv {
            RegionValue::Tensor(tid) => out.entry(*tid).or_default().push(scope),
            RegionValue::Tuple(items) => {
                for item in items {
                    record_rv(item, scope, out);
                }
            }
            RegionValue::Scalar(_, _) => {}
        }
    }

    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { scope, tensor, .. } | Stmt::Store { scope, tensor, .. } => {
                out.entry(*tensor).or_default().push(*scope);
            }
            Stmt::Repack { scope, src, dst, .. } => {
                out.entry(*src).or_default().push(*scope);
                out.entry(*dst).or_default().push(*scope);
            }
            Stmt::Atomic {
                scope_id, tensor, ..
            } => {
                out.entry(*tensor).or_default().push(*scope_id);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                collect_tensor_access_scopes(then_block, out);
                collect_tensor_access_scopes(else_block, out);
                for (param, tv, ev) in joins {
                    if let RegionParam::Tensor(tid) = param {
                        out.entry(*tid).or_default().push(block.scope);
                    }
                    record_rv(tv, then_block.scope, out);
                    record_rv(ev, else_block.scope, out);
                }
            }
            Stmt::For { body, .. } => {
                collect_tensor_access_scopes(body, out);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_tensor_access_scopes(cond_block, out);
                collect_tensor_access_scopes(body, out);
            }
            Stmt::Return { value } => {
                record_rv(value, block.scope, out);
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } => {}
        }
    }
    for rv in &block.yields {
        record_rv(rv, block.scope, out);
    }
}

impl LoopProgram {
    /// Compute the tightest enclosing lexical [`ControlScopeId`] for every
    /// [`TensorRole::Scratch`] tensor in this program (the lowest common
    /// ancestor of all scopes in which the tensor is accessed or yielded).
    ///
    /// Unaccessed scratch tensors default to `self.body.scope`.
    pub fn scratch_owner_scopes(&self) -> HashMap<TensorId, ControlScopeId> {
        let scratch_ids: HashSet<TensorId> = self
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .map(|d| d.id)
            .collect();
        if scratch_ids.is_empty() {
            return HashMap::new();
        }
        let tree = ScopeTree::build(&self.body);
        let mut accesses: HashMap<TensorId, Vec<ControlScopeId>> = HashMap::new();
        collect_tensor_access_scopes(&self.body, &mut accesses);

        let mut owners = HashMap::with_capacity(scratch_ids.len());
        for tid in scratch_ids {
            let owner = match accesses.get(&tid) {
                Some(scopes) if !scopes.is_empty() => scopes
                    .iter()
                    .copied()
                    .reduce(|acc, s| tree.lca(acc, s))
                    .unwrap_or(self.body.scope),
                _ => self.body.scope,
            };
            owners.insert(tid, owner);
        }
        owners
    }

    /// Finalize memory coherence across every tensor declaration and physical
    /// `StorageId` alias in this program BEFORE Layer 3 scheduling.
    ///
    /// Computes the monotonic coherence join (`DeviceLocal < HostVisible < Awaited`)
    /// per `StorageId` from:
    /// 1. Existing `decl.view.access` on every declaration;
    /// 2. Caller/ABI `external_promotions` (e.g. record ports, explicit
    ///    `tensor_coherence`, and caller-supplied `awaited_tensors`);
    /// 3. Static system-scope sync tensor discovery (every tensor touched by a
    ///    `SyncScope::System` atomic, plus co-located tensors in system-scope
    ///    wait loops and system-scope write/RMW atomic blocks — without
    ///    contaminating parallel compute loops that only execute read-only
    ///    `LoadAcquireU64` residency checks).
    ///
    /// Updates `decl.view.access` on every alias sharing a `StorageId` so
    /// scheduler and codegen share ONE single coherence authority.
    pub fn finalize_coherence(
        &mut self,
        external_promotions: impl IntoIterator<Item = (TensorId, StorageAccess)>,
    ) {
        let tid_to_storage: HashMap<TensorId, StorageId> = self
            .tensors
            .iter()
            .map(|d| (d.id, d.view.storage))
            .collect();
        let mut storage_access: HashMap<StorageId, StorageAccess> = HashMap::new();
        let mut promote_storage = |sid: StorageId, access: StorageAccess| {
            storage_access
                .entry(sid)
                .and_modify(|cur| {
                    if access.coherence_rank() > cur.coherence_rank() {
                        *cur = access;
                    }
                })
                .or_insert(access);
        };

        for decl in &self.tensors {
            promote_storage(decl.view.storage, decl.view.access);
        }
        for (tid, access) in external_promotions {
            if let Some(&sid) = tid_to_storage.get(&tid) {
                promote_storage(sid, access);
            }
        }

        // Plain system-scope atomics and co-located wait-loop payloads require
        // system-coherent visibility (`HostRead` / `HostWrite`), NOT the
        // explicit slot-polling protocol (`StorageAccess::Awaited`). `Awaited`
        // is ONLY set by explicit declarations or caller/protocol promotions.
        let mut sync_tensors: HashSet<TensorId> = HashSet::new();
        collect_program_system_scope_sync_tensors(&self.body, &mut sync_tensors);
        for tid in sync_tensors {
            if let Some(&sid) = tid_to_storage.get(&tid) {
                promote_storage(sid, StorageAccess::HostRead);
            }
        }

        for decl in &mut self.tensors {
            if let Some(&required) = storage_access.get(&decl.view.storage) {
                decl.view.access = decl.view.access.promote_coherence(required);
            }
        }
    }
}

fn collect_block_accessed_tensors_ir(block: &Block, out: &mut HashSet<TensorId>) {
    for (_, stmt) in &block.stmts {
        collect_stmt_accessed_tensors_ir(stmt, out);
    }
}

fn collect_stmt_accessed_tensors_ir(stmt: &Stmt, out: &mut HashSet<TensorId>) {
    match stmt {
        Stmt::Load { tensor, .. }
        | Stmt::Store { tensor, .. }
        | Stmt::Atomic { tensor, .. } => {
            out.insert(*tensor);
        }
        Stmt::Repack { src, dst, .. } => {
            out.insert(*src);
            out.insert(*dst);
        }
        Stmt::For { body, .. } => collect_block_accessed_tensors_ir(body, out),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            collect_block_accessed_tensors_ir(then_block, out);
            collect_block_accessed_tensors_ir(else_block, out);
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            collect_block_accessed_tensors_ir(cond_block, out);
            collect_block_accessed_tensors_ir(body, out);
        }
        _ => {}
    }
}

fn scan_block_system_atomics_ir(
    block: &Block,
    out: &mut HashSet<TensorId>,
    has_any_sync: &mut bool,
    has_write_sync: &mut bool,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Atomic {
                op, scope, tensor, ..
            } if matches!(scope, SyncScope::System) => {
                out.insert(*tensor);
                *has_any_sync = true;
                if !matches!(op, AtomicOp::LoadAcquireU64) {
                    *has_write_sync = true;
                }
            }
            Stmt::For { body, .. } => {
                scan_block_system_atomics_ir(body, out, has_any_sync, has_write_sync);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                scan_block_system_atomics_ir(then_block, out, has_any_sync, has_write_sync);
                scan_block_system_atomics_ir(else_block, out, has_any_sync, has_write_sync);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                scan_block_system_atomics_ir(cond_block, out, has_any_sync, has_write_sync);
                scan_block_system_atomics_ir(body, out, has_any_sync, has_write_sync);
            }
            _ => {}
        }
    }
}

fn collect_program_system_scope_sync_tensors(block: &Block, out: &mut HashSet<TensorId>) {
    let mut direct_write_sync = false;
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Atomic {
                op, scope, tensor, ..
            } if matches!(scope, SyncScope::System) => {
                out.insert(*tensor);
                if !matches!(op, AtomicOp::LoadAcquireU64) {
                    direct_write_sync = true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                let mut has_any = false;
                let mut has_write = false;
                scan_block_system_atomics_ir(cond_block, out, &mut has_any, &mut has_write);
                scan_block_system_atomics_ir(body, out, &mut has_any, &mut has_write);
                if has_any || has_write {
                    collect_block_accessed_tensors_ir(cond_block, out);
                    collect_block_accessed_tensors_ir(body, out);
                }
            }
            Stmt::For { parallel, body, .. } => {
                if *parallel {
                    let mut has_any = false;
                    let mut has_write = false;
                    scan_block_system_atomics_ir(body, out, &mut has_any, &mut has_write);
                    // Parallel compute kernels with read-only `LoadAcquireU64`
                    // (e.g. `held(map, ...)`) keep ordinary cached access for
                    // resident weights/activations; only system-scope write/RMW
                    // atomics promote co-located payload buffers.
                    if has_write {
                        collect_block_accessed_tensors_ir(body, out);
                    }
                } else {
                    collect_program_system_scope_sync_tensors(body, out);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_program_system_scope_sync_tensors(then_block, out);
                collect_program_system_scope_sync_tensors(else_block, out);
            }
            _ => {}
        }
    }
    if direct_write_sync {
        for (_, stmt) in &block.stmts {
            // Promote co-located non-parallel payload accesses in the same block
            // as a direct system-scope write/RMW atomic without contaminating
            // sibling parallel compute loops.
            if !matches!(stmt, Stmt::For { parallel: true, .. }) {
                collect_stmt_accessed_tensors_ir(stmt, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_binary_op_forbids_trapping_div_and_rem() {
        assert_eq!(PureBinaryOp::from_lang(BinaryOp::Div), None);
        assert_eq!(PureBinaryOp::from_lang(BinaryOp::Rem), None);
        assert_eq!(PureBinaryOp::from_lang(BinaryOp::Add), Some(PureBinaryOp::Add));
    }

    #[test]
    fn sym_expr_simplify_affine_axis_cancellation_const_stride() {
        // (Axis(2) + 1) * 256 - Axis(2) * 256 -> Const(256)
        let ax = SymExpr::Axis(AxisId(2));
        let expr = SymExpr::Sub(
            Box::new(SymExpr::Mul(
                Box::new(SymExpr::Add(Box::new(ax.clone()), Box::new(SymExpr::Const(1)))),
                Box::new(SymExpr::Const(256)),
            )),
            Box::new(SymExpr::Mul(
                Box::new(ax),
                Box::new(SymExpr::Const(256)),
            )),
        );
        let simplified = expr.simplify();
        assert_eq!(simplified, SymExpr::Const(256));
        assert_eq!(sym_axis_and_node_count(&simplified).0, 0);
    }

    #[test]
    fn sym_expr_simplify_affine_axis_cancellation_param_stride() {
        // (Axis(2) + 1) * Param(W) - Axis(2) * Param(W) -> Param(W)
        let ax = SymExpr::Axis(AxisId(2));
        let w = SymExpr::Param(ValId(7));
        let expr = SymExpr::Sub(
            Box::new(SymExpr::Mul(
                Box::new(SymExpr::Add(Box::new(ax.clone()), Box::new(SymExpr::Const(1)))),
                Box::new(w.clone()),
            )),
            Box::new(SymExpr::Mul(Box::new(ax), Box::new(w.clone()))),
        );
        let simplified = expr.simplify();
        assert_eq!(simplified, w);
        assert_eq!(sym_axis_and_node_count(&simplified).0, 0);
    }

    #[test]
    fn sym_expr_simplify_affine_axis_cancellation_composite_stride() {
        // (Axis(2) + 1) * (2 * P + S) - Axis(2) * (2 * P + S) -> 2 * P + S
        let ax = SymExpr::Axis(AxisId(2));
        let p = SymExpr::Param(ValId(1));
        let s = SymExpr::Param(ValId(2));
        let stride = SymExpr::Add(
            Box::new(SymExpr::Mul(Box::new(SymExpr::Const(2)), Box::new(p.clone()))),
            Box::new(s.clone()),
        );
        let expr = SymExpr::Sub(
            Box::new(SymExpr::Mul(
                Box::new(SymExpr::Add(Box::new(ax.clone()), Box::new(SymExpr::Const(1)))),
                Box::new(stride.clone()),
            )),
            Box::new(SymExpr::Mul(Box::new(ax), Box::new(stride.clone()))),
        );
        let simplified = expr.simplify();
        assert_eq!(simplified, stride);
        assert_eq!(sym_axis_and_node_count(&simplified).0, 0);
    }

    #[test]
    fn sym_expr_simplify_linear_offset_and_identities() {
        // (Axis(0) + 4) - Axis(0) -> Const(4)
        let ax = SymExpr::Axis(AxisId(0));
        let expr = SymExpr::Sub(
            Box::new(SymExpr::Add(Box::new(ax.clone()), Box::new(SymExpr::Const(4)))),
            Box::new(ax.clone()),
        );
        assert_eq!(expr.simplify(), SymExpr::Const(4));

        // a - a -> 0
        let w = SymExpr::Param(ValId(3));
        assert_eq!(
            SymExpr::Sub(Box::new(w.clone()), Box::new(w.clone())).simplify(),
            SymExpr::Const(0)
        );

        // (a + b) - a -> b
        let b = SymExpr::Param(ValId(4));
        assert_eq!(
            SymExpr::Sub(
                Box::new(SymExpr::Add(Box::new(w.clone()), Box::new(b.clone()))),
                Box::new(w.clone()),
            )
            .simplify(),
            b
        );

        // +0, -0, *1, *0, /1
        assert_eq!(
            SymExpr::Add(Box::new(w.clone()), Box::new(SymExpr::Const(0))).simplify(),
            w
        );
        assert_eq!(
            SymExpr::Sub(Box::new(w.clone()), Box::new(SymExpr::Const(0))).simplify(),
            w
        );
        assert_eq!(
            SymExpr::Mul(Box::new(w.clone()), Box::new(SymExpr::Const(1))).simplify(),
            w
        );
        assert_eq!(
            SymExpr::Mul(Box::new(w.clone()), Box::new(SymExpr::Const(0))).simplify(),
            SymExpr::Const(0)
        );
        assert_eq!(
            SymExpr::FloorDiv(Box::new(w.clone()), Box::new(SymExpr::Const(1))).simplify(),
            w
        );
        assert_eq!(
            SymExpr::CeilDiv(Box::new(w.clone()), Box::new(SymExpr::Const(1))).simplify(),
            w
        );
    }

    #[test]
    fn finalize_coherence_joins_storage_aliases_and_discovers_system_sync_tensors() {
        let f32_repr = seismic_lang::registry::dense(DType::F32);
        let u64_repr = seismic_lang::registry::dense(DType::U64);
        let mk_decl = |id: u32, sid: u32, access: StorageAccess, dtype: DType, repr| TensorDecl {
            id: TensorId(id),
            role: TensorRole::Input,
            view: PhysicalView {
                storage: StorageId(sid),
                generation: 0,
                extents: vec![SymExpr::Const(16)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                decoded_dtype: dtype,
                repr,
                access,
                slab: None,
            },
        };
        let mk_block = |scope: u32, domain: u32, stmts: Vec<(StmtId, Stmt)>| Block {
            scope: ControlScopeId(scope),
            domain: WorkDomainId(domain),
            params: vec![],
            stmts,
            yields: vec![],
            local_scratches: vec![],
        };

        let mut program = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            params: vec![],
            tensors: vec![
                // t0 and t1 alias StorageId(0): t0 gets HostRead external promotion -> t1 (DeviceReadWrite) must become HostWrite.
                mk_decl(0, 0, StorageAccess::DeviceRead, DType::F32, f32_repr),
                mk_decl(1, 0, StorageAccess::DeviceReadWrite, DType::F32, f32_repr),
                // t2 is polled by a system-scope LoadAcquireU64 inside a While loop alongside payload t3 -> both become HostVisible (HostWrite / HostRead), NOT Awaited!
                mk_decl(2, 2, StorageAccess::DeviceReadWrite, DType::U64, u64_repr),
                mk_decl(3, 3, StorageAccess::DeviceRead, DType::F32, f32_repr),
                // t4 is resident weight read inside a parallel For loop that only does a read-only LoadAcquireU64 on t5 -> t5 becomes HostRead (HostVisible, NOT Awaited), t4 stays DeviceRead!
                mk_decl(4, 4, StorageAccess::DeviceRead, DType::F32, f32_repr),
                mk_decl(5, 5, StorageAccess::DeviceRead, DType::U64, u64_repr),
                // t6 is an explicit slot-wait protocol tensor promoted via external_promotions -> becomes Awaited!
                mk_decl(6, 6, StorageAccess::DeviceReadWrite, DType::U64, u64_repr),
            ],
            body: mk_block(
                0,
                0,
                vec![
                    (
                        StmtId(0),
                        Stmt::While {
                            domain: WorkDomainId(0),
                            cond_block: mk_block(
                                1,
                                0,
                                vec![(
                                    StmtId(1),
                                    Stmt::Atomic {
                                        scope_id: ControlScopeId(1),
                                        dst_val: ValId(0),
                                        op: AtomicOp::LoadAcquireU64,
                                        tensor: TensorId(2),
                                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                        args: vec![],
                                        ordering: MemoryOrdering::Acquire,
                                        scope: SyncScope::System,
                                        dtype: DType::U64,
                                        slot_view: None,
                                    },
                                )],
                            ),
                            cond: PureExpr::Const(ReferenceScalar::Bool(false)),
                            carries: vec![],
                            body: mk_block(
                                2,
                                0,
                                vec![(
                                    StmtId(2),
                                    Stmt::Load {
                                        scope: ControlScopeId(2),
                                        dst: ValId(1),
                                        tensor: TensorId(3),
                                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                        dtype: DType::F32,
                                        component: None,
                                    },
                                )],
                            ),
                        },
                    ),
                    (
                        StmtId(3),
                        Stmt::For {
                            domain: WorkDomainId(1),
                            axis: AxisId(0),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(16),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: mk_block(
                                3,
                                1,
                                vec![
                                    (
                                        StmtId(4),
                                        Stmt::Atomic {
                                            scope_id: ControlScopeId(3),
                                            dst_val: ValId(2),
                                            op: AtomicOp::LoadAcquireU64,
                                            tensor: TensorId(5),
                                            indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                            args: vec![],
                                            ordering: MemoryOrdering::Acquire,
                                            scope: SyncScope::System,
                                            dtype: DType::U64,
                                            slot_view: None,
                                        },
                                    ),
                                    (
                                        StmtId(5),
                                        Stmt::Load {
                                            scope: ControlScopeId(3),
                                            dst: ValId(3),
                                            tensor: TensorId(4),
                                            indices: vec![PureExpr::Axis(AxisId(0))],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                ],
                            ),
                        },
                    ),
                ],
            ),
            result: RegionValue::Tuple(vec![]),
            use_edges: vec![],
            work_domains: vec![],
        };

        program.finalize_coherence([
            (TensorId(0), StorageAccess::HostRead),
            (TensorId(6), StorageAccess::Awaited),
        ]);

        let access_of = |id: u32| {
            program
                .tensors
                .iter()
                .find(|d| d.id == TensorId(id))
                .unwrap()
                .view
                .access
        };
        assert_eq!(access_of(0), StorageAccess::HostRead);
        assert_eq!(
            access_of(1),
            StorageAccess::HostWrite,
            "StorageId(0) alias must inherit HostVisible while preserving mutability"
        );
        assert_eq!(
            access_of(2),
            StorageAccess::HostWrite,
            "plain system-scope LoadAcquireU64 on mutable tensor must promote to HostWrite (HostVisible), never Awaited"
        );
        assert_eq!(
            access_of(3),
            StorageAccess::HostRead,
            "payload accessed inside system-scope While wait loop must promote to HostRead (HostVisible), never Awaited"
        );
        assert_eq!(
            access_of(4),
            StorageAccess::DeviceRead,
            "resident weight in parallel loop with read-only LoadAcquireU64 must stay DeviceRead"
        );
        assert_eq!(
            access_of(5),
            StorageAccess::HostRead,
            "plain read-only LoadAcquireU64 must promote to HostRead (HostVisible), never Awaited"
        );
        assert_eq!(
            access_of(6),
            StorageAccess::Awaited,
            "explicitly promoted slot-wait protocol tensor must become Awaited"
        );
    }
}
