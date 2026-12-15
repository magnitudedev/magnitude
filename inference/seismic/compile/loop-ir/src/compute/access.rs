//! Single-owner Guarded Access Relation over Seismic Computation IR.
//!
//! Models every tensor access site as a guarded relation from dynamic iteration
//! events `(domain_point)` to storage locations `(StorageId, PhysicalView, coords)`.
//!
//! Consumers in `seismic-schedule` (`Map`, `Reduce`, `IndexedAccess`) share this
//! single semantic representation instead of maintaining parallel syntactic
//! index-matching cascades. The relation separates:
//! - `requested_events`: dynamic access count across the active domain;
//! - `distinct_elements`: exact image cardinality in scope when provable
//!   (`None` for value-dependent or non-injective images);
//! - `injective` / `surjective`: coordinate bijectivity distinct from cost;
//! - `guarded` / `AccessUncertainty`: scoped uncertainty preserving finite-width
//!   integer semantics via [`crate::analysis::IntRange`].

use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::syntax::ast::UnaryOp;
use seismic_lang::types::DType;

use crate::analysis::IntRange;
use crate::compute::{Computation, MemoryEffect, Statement, ViewDecl};
use crate::{
    AxisId, PhysicalView, PureBinaryOp, PureExpr, RegionParam, RegionValue, Stmt, StmtId,
    StorageId, SymExpr, TensorId, ValId,
};

/// Symbolic & constant fact oracle supplied by the scheduler/planner.
///
/// Separates three distinct quantities by construction:
/// - `static_sym_u64`: statically proven exact constant (for structural
///   singleton/extent proofs — never conflated with a serving point);
/// - `eval_sym_u64`: concrete serving point (static constant OR bound serving
///   extent such as `M = 32` in prefill, used for event counts and footprints);
/// - `sym_upper_u64` / `sym_lower_u64`: proven domain bounds for finite-width
///   non-wrapping integer arithmetic proofs.
pub trait SymFactOracle {
    fn eval_sym_u64(&self, expr: &SymExpr) -> Option<u64>;
    fn known_val_u64(&self, val: ValId) -> Option<u64>;
    fn sym_equal(&self, lhs: &SymExpr, rhs: &SymExpr) -> bool;

    /// Statically proven exact value of `expr` across ALL executions (never
    /// merely a serving-point hint). Defaults to `eval_sym_u64` for purely
    /// static oracles.
    fn static_sym_u64(&self, expr: &SymExpr) -> Option<u64> {
        self.eval_sym_u64(expr)
    }

    fn sym_upper_u64(&self, expr: &SymExpr) -> Option<u64> {
        self.static_sym_u64(expr)
    }

    fn sym_lower_u64(&self, expr: &SymExpr) -> u64 {
        self.static_sym_u64(expr).unwrap_or(0)
    }

    fn sym_extent_equal(&self, lhs: &SymExpr, rhs: &SymExpr) -> bool {
        self.sym_equal(lhs, rhs)
            || self
                .static_sym_u64(lhs)
                .is_some_and(|v| self.static_sym_u64(rhs) == Some(v))
    }
}

/// Purely syntactic/constant oracle requiring no external `ValEquiv` table.
#[derive(Clone, Copy, Debug, Default)]
pub struct StaticOracle;

impl SymFactOracle for StaticOracle {
    fn eval_sym_u64(&self, expr: &SymExpr) -> Option<u64> {
        match expr.simplify() {
            SymExpr::Const(c) => u64::try_from(c).ok(),
            _ => None,
        }
    }

    fn known_val_u64(&self, _val: ValId) -> Option<u64> {
        None
    }

    fn sym_equal(&self, lhs: &SymExpr, rhs: &SymExpr) -> bool {
        lhs.simplify() == rhs.simplify()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisRole {
    ParallelOuter,
    ParallelInner,
    Sequential,
    Reduce,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainAxis {
    pub axis: AxisId,
    pub role: AxisRole,
    pub extent_sym: SymExpr,
    /// Concrete serving extent (`None` if genuinely symbolic/unbound).
    pub extent: Option<u64>,
    /// Upper bound of the symbolic domain for finite-width arithmetic proofs.
    pub upper: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
pub struct LexicalScope<'a> {
    pub stmts: &'a [(StmtId, Statement)],
    /// Number of leading `AccessDomain::axes` already active in this scope.
    pub active_axes: usize,
}

/// Iteration domain, lexical bindings, and guard state at an access site.
#[derive(Clone, Debug)]
pub struct AccessDomain<'a> {
    pub axes: Vec<DomainAxis>,
    /// Enclosing lexical scopes from outermost to innermost (the last scope
    /// holds the statements preceding the access in the innermost block).
    pub scopes: Vec<LexicalScope<'a>>,
    pub guarded: bool,
}

impl<'a> AccessDomain<'a> {
    /// Restrict this domain to the enclosing scope at `scope_idx` (inclusive).
    pub fn prefix_at(&self, scope_idx: usize) -> Self {
        let active_axes = self
            .scopes
            .get(scope_idx)
            .map_or(0, |s| s.active_axes.min(self.axes.len()));
        Self {
            axes: self.axes[..active_axes].to_vec(),
            scopes: self.scopes[..=scope_idx].to_vec(),
            guarded: self.guarded,
        }
    }

    /// Restrict this domain to statements strictly preceding `stmt_pos` inside
    /// `scopes[scope_idx]`.
    pub fn prefix_before_stmt(&self, scope_idx: usize, stmt_pos: usize) -> Self {
        let active_axes = self
            .scopes
            .get(scope_idx)
            .map_or(0, |s| s.active_axes.min(self.axes.len()));
        let mut scopes = self.scopes[..=scope_idx].to_vec();
        if let Some(last) = scopes.last_mut() {
            let capped = stmt_pos.min(last.stmts.len());
            last.stmts = &last.stmts[..capped];
        }
        Self {
            axes: self.axes[..active_axes].to_vec(),
            scopes,
            guarded: self.guarded,
        }
    }

    pub fn axis_index(&self, axis: AxisId) -> Option<usize> {
        self.axes.iter().position(|a| a.axis == axis)
    }

    pub fn requested_events(&self) -> Result<u64, AccessUncertainty> {
        let mut total = 1u64;
        for ax in &self.axes {
            let n = ax.extent.ok_or(AccessUncertainty::SymbolicDomain)?;
            total = total.checked_mul(n).ok_or(AccessUncertainty::Overflow)?;
        }
        Ok(total)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessEffect {
    Read,
    Write,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessUncertainty {
    SymbolicDomain,
    Overflow,
}

/// One term `stride * axis` inside [`CoordRelation::Affine`].
///
/// `stride` is `Some(s)` when concrete (`s > 0` for forward, `s < 0` for
/// reversed e.g. `C - 1 - tap`), or `None` for a proven positive symbolic
/// mixed-radix stride (e.g. `s * H + col` when `H` is symbolic).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineTerm {
    pub axis_index: usize,
    pub stride: Option<i64>,
}

/// Witness of an outer `Statement::Load` producing an indirect index value,
/// together with that selector load's own analyzed [`AccessRelation`].
#[derive(Clone, Debug)]
pub struct SelectorWitness {
    pub load_stmt_id: StmtId,
    pub tensor: TensorId,
    pub dtype: DType,
    pub scope_idx: usize,
    pub access: Box<AccessRelation>,
}

/// Witness of an optional-sentinel guard (`val != -1` / `val != u32::MAX` or
/// `val == -1` / `val == u32::MAX`) traced through `Let`, integer `Cast`, and
/// sentinel-preserving `If` joins back to a selector `Statement::Load`.
#[derive(Clone, Debug)]
pub struct SentinelGuardWitness {
    /// True iff `then_block` is the present (`!= sentinel`) arm;
    /// false iff `then_block` is the absent (`== sentinel`) arm.
    pub then_is_present: bool,
    /// Scalar `ValId` tested in the guard condition.
    pub tested_val: ValId,
    /// Outer selector load and its analyzed access relation.
    pub selector: SelectorWitness,
}

/// Lightweight sentinel-guard witness over lowered `LoopProgram` (`crate::Stmt`),
/// sharing the exact same sentinel-absent and `If`-join preservation rules as
/// [`SentinelGuardWitness`].
#[derive(Clone, Debug, PartialEq)]
pub struct LoopIrSentinelGuard {
    pub then_is_present: bool,
    pub tested_val: ValId,
    pub load_stmt_id: StmtId,
    pub tensor: TensorId,
    pub dtype: DType,
    pub indices: Vec<PureExpr>,
}

/// Semantic meaning of one coordinate `indices[d]` mapped onto a view extent.
#[derive(Clone, Debug)]
pub enum CoordRelation {
    /// Constant non-negative coordinate (including singleton `0` on `view_ext == 1`,
    /// whether literal or specialized through `Let`/`Cast`).
    Const {
        value: u64,
        in_bounds: bool,
        singleton_extent: bool,
    },
    /// Finite-width-proven non-wrapping affine form `base + sum_i stride_i * axis_i`.
    Affine {
        base: u64,
        /// Ordered minor-to-major (innermost stride first; `.iter().rev()` is row-major).
        terms: Vec<AffineTerm>,
        /// True iff distinct tuples of covered axes map to distinct coordinates.
        injective: bool,
        /// Maximum coordinate attained when domain is nonempty (`None` if symbolic).
        max_coord: Option<u64>,
        /// True iff every attained coordinate is in `[0, view_ext)`.
        in_bounds: bool,
        /// True iff the coordinate bijects onto `[0, view_ext)`.
        surjective: bool,
    },
    /// Floor division `axis / divisor` via `Statement::DivRem` or `PureBinaryOp::Shr`
    /// with finite-width-proven non-negative operand.
    FloorDiv {
        axis_index: usize,
        divisor: u64,
        matches_extent: bool,
        in_bounds: bool,
        /// True iff the axis extent is statically proven an exact multiple of `divisor`.
        exact_multiple: bool,
    },
    /// Remainder `axis % modulus` via `Statement::DivRem { is_rem: true }` or
    /// power-of-two `BitAnd` mask with finite-width-proven non-negative operand.
    Rem {
        axis_index: usize,
        modulus: u64,
        matches_extent: bool,
        in_bounds: bool,
    },
    /// Value-dependent coordinate traced back through `Let`, integer `Cast`, and
    /// sentinel-preserving `If` joins to an outer `Load` in an enclosing scope.
    Indirect {
        root_val: ValId,
        selector: Option<SelectorWitness>,
    },
    /// Non-affine expression mentioning a single domain axis whose exact
    /// finite-width [`IntRange`] is proven within `[0, view_ext)` (e.g.
    /// `w + (c % I)` where `w + min(axis_hi, I - 1) < view_ext`).
    BoundedSlice {
        axis_index: usize,
        in_bounds: bool,
    },
    /// Coordinate could not be proven within the supported semantic domain.
    Unknown,
}

/// Analyzed guarded relation from dynamic events to a physical view.
#[derive(Clone, Debug)]
pub struct AccessRelation {
    pub tensor: TensorId,
    pub storage: StorageId,
    pub effect: AccessEffect,
    pub coords: Vec<CoordRelation>,
    pub guarded: bool,
}

#[derive(Clone, Copy, Debug)]
struct DivRemPairInfo {
    div_coord: usize,
    rem_coord: usize,
    surjective: bool,
}

impl AccessRelation {
    /// Slice trailing coordinates `start..` into a sub-relation sharing the same
    /// tensor, storage, effect, and guard state.
    pub fn suffix_relation(&self, start: usize) -> Self {
        Self {
            tensor: self.tensor,
            storage: self.storage,
            effect: self.effect,
            coords: self.coords.get(start..).unwrap_or(&[]).to_vec(),
            guarded: self.guarded,
        }
    }

    /// Detect exact `(axis / D, axis % D)` pairs on the same axis where both
    /// coordinates are proven in-bounds with matching `D > 0`.
    fn div_rem_pairs(&self) -> HashMap<usize, DivRemPairInfo> {
        let mut divs: HashMap<usize, Vec<(usize, u64, bool, bool)>> = HashMap::new();
        let mut rems: HashMap<usize, Vec<(usize, u64, bool)>> = HashMap::new();
        for (idx, coord) in self.coords.iter().enumerate() {
            match coord {
                CoordRelation::FloorDiv {
                    axis_index,
                    divisor,
                    matches_extent,
                    in_bounds: true,
                    exact_multiple,
                } if *divisor > 0 => {
                    divs.entry(*axis_index).or_default().push((
                        idx,
                        *divisor,
                        *matches_extent,
                        *exact_multiple,
                    ));
                }
                CoordRelation::Rem {
                    axis_index,
                    modulus,
                    matches_extent,
                    in_bounds: true,
                } if *modulus > 0 => {
                    rems.entry(*axis_index)
                        .or_default()
                        .push((idx, *modulus, *matches_extent));
                }
                _ => {}
            }
        }
        let mut pairs = HashMap::new();
        for (axis_index, d_list) in divs {
            if let Some(r_list) = rems.get(&axis_index) {
                if d_list.len() == 1 && r_list.len() == 1 {
                    let (div_coord, d, d_matches, exact_multiple) = d_list[0];
                    let (rem_coord, m, r_matches) = r_list[0];
                    if d == m {
                        let surjective = d_matches && r_matches && exact_multiple;
                        pairs.insert(
                            axis_index,
                            DivRemPairInfo {
                                div_coord,
                                rem_coord,
                                surjective,
                            },
                        );
                    }
                }
            }
        }
        pairs
    }

    /// Exact number of distinct logical elements touched across `domain`, or
    /// `Ok(None)` when value-dependent (`Indirect`) or non-injective/unknown.
    ///
    /// Distinct elements are strictly separated from `requested_events` (so
    /// broadcasts report `distinct_elements < requested_events` cleanly) and
    /// never assume residency or reuse across memory boundaries.
    pub fn distinct_elements(
        &self,
        domain: &AccessDomain<'_>,
    ) -> Result<Option<u64>, AccessUncertainty> {
        let pairs = self.div_rem_pairs();
        let mut seen_axes = HashSet::new();
        let mut distinct = 1u64;
        for (coord_idx, coord) in self.coords.iter().enumerate() {
            match coord {
                CoordRelation::Const { in_bounds, .. } => {
                    if !in_bounds {
                        return Ok(None);
                    }
                }
                CoordRelation::Affine {
                    terms,
                    injective,
                    in_bounds,
                    ..
                } => {
                    if !injective || !in_bounds {
                        return Ok(None);
                    }
                    for term in terms {
                        if !seen_axes.insert(term.axis_index) {
                            return Ok(None);
                        }
                        let ext = domain.axes[term.axis_index]
                            .extent
                            .ok_or(AccessUncertainty::SymbolicDomain)?;
                        distinct = distinct
                            .checked_mul(ext)
                            .ok_or(AccessUncertainty::Overflow)?;
                    }
                }
                CoordRelation::FloorDiv {
                    axis_index,
                    divisor,
                    in_bounds,
                    ..
                } => {
                    if !in_bounds || *divisor == 0 {
                        return Ok(None);
                    }
                    if let Some(pair) = pairs.get(axis_index) {
                        if pair.div_coord == coord_idx {
                            if !seen_axes.insert(*axis_index) {
                                return Ok(None);
                            }
                            let ext = domain.axes[*axis_index]
                                .extent
                                .ok_or(AccessUncertainty::SymbolicDomain)?;
                            distinct = distinct
                                .checked_mul(ext)
                                .ok_or(AccessUncertainty::Overflow)?;
                        }
                    } else {
                        if !seen_axes.insert(*axis_index) {
                            return Ok(None);
                        }
                        let ext = domain.axes[*axis_index]
                            .extent
                            .ok_or(AccessUncertainty::SymbolicDomain)?;
                        distinct = distinct
                            .checked_mul(ext.div_ceil(*divisor))
                            .ok_or(AccessUncertainty::Overflow)?;
                    }
                }
                CoordRelation::Rem {
                    axis_index,
                    modulus,
                    in_bounds,
                    ..
                } => {
                    if !in_bounds || *modulus == 0 {
                        return Ok(None);
                    }
                    if let Some(pair) = pairs.get(axis_index) {
                        if pair.rem_coord == coord_idx {
                            // Counted once at `pair.div_coord`.
                            continue;
                        }
                    }
                    if !seen_axes.insert(*axis_index) {
                        return Ok(None);
                    }
                    let ext = domain.axes[*axis_index]
                        .extent
                        .ok_or(AccessUncertainty::SymbolicDomain)?;
                    distinct = distinct
                        .checked_mul(ext.min(*modulus))
                        .ok_or(AccessUncertainty::Overflow)?;
                }
                CoordRelation::Indirect { .. }
                | CoordRelation::BoundedSlice { .. }
                | CoordRelation::Unknown => return Ok(None),
            }
        }
        Ok(Some(distinct))
    }

    /// Collect all domain axis indices participating in injective/affine,
    /// `(FloorDiv, Rem)` pair, or standalone `FloorDiv`/`Rem` coordinates,
    /// preserving coordinate order. Returns `None` if any coordinate is
    /// `Unknown`, `Indirect`, `BoundedSlice`, out of bounds, non-injective,
    /// or reuses an axis incompatibly across multiple coordinates.
    pub fn covered_axes_in_order(&self) -> Option<Vec<usize>> {
        let pairs = self.div_rem_pairs();
        let mut out = Vec::new();
        for (coord_idx, coord) in self.coords.iter().enumerate() {
            match coord {
                CoordRelation::Const {
                    in_bounds: true, ..
                } => {}
                CoordRelation::Affine {
                    terms,
                    injective: true,
                    in_bounds: true,
                    ..
                } => {
                    // Emit major-to-minor (descending stride) to preserve row-major order.
                    for term in terms.iter().rev() {
                        if out.contains(&term.axis_index) {
                            return None;
                        }
                        out.push(term.axis_index);
                    }
                }
                CoordRelation::FloorDiv {
                    axis_index,
                    in_bounds: true,
                    ..
                } => {
                    if let Some(pair) = pairs.get(axis_index) {
                        if pair.div_coord == coord_idx {
                            if out.contains(axis_index) {
                                return None;
                            }
                            out.push(*axis_index);
                        }
                    } else {
                        if out.contains(axis_index) {
                            return None;
                        }
                        out.push(*axis_index);
                    }
                }
                CoordRelation::Rem {
                    axis_index,
                    in_bounds: true,
                    ..
                } => {
                    if let Some(pair) = pairs.get(axis_index) {
                        if pair.rem_coord == coord_idx {
                            continue;
                        }
                    }
                    if out.contains(axis_index) {
                        return None;
                    }
                    out.push(*axis_index);
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// True iff `coords` form an exact surjection onto the view's extents over
    /// the exact axis subset `axis_subset` (skipping singleton `view_ext == 1`
    /// coordinates and supporting bijective `(FloorDiv, Rem)` pairs). Any axis
    /// in `axis_subset` not explicitly indexed must itself be statically proven
    /// unit-extent (`extent == Some(1) && upper == Some(1)`).
    /// Returns the matched axis indices in coordinate order.
    pub fn full_surjection_over(
        &self,
        domain: &AccessDomain<'_>,
        axis_subset: &[usize],
    ) -> Option<Vec<usize>> {
        let pairs = self.div_rem_pairs();
        let mut matched = Vec::with_capacity(axis_subset.len());
        for (coord_idx, coord) in self.coords.iter().enumerate() {
            match coord {
                CoordRelation::Const {
                    value: 0,
                    singleton_extent: true,
                    ..
                } => {}
                CoordRelation::Affine {
                    terms,
                    surjective: true,
                    ..
                } => {
                    for term in terms.iter().rev() {
                        if !axis_subset.contains(&term.axis_index)
                            || matched.contains(&term.axis_index)
                        {
                            return None;
                        }
                        matched.push(term.axis_index);
                    }
                }
                CoordRelation::FloorDiv { axis_index, .. } => {
                    let pair = pairs.get(axis_index)?;
                    if !pair.surjective
                        || pair.div_coord != coord_idx
                        || !axis_subset.contains(axis_index)
                        || matched.contains(axis_index)
                    {
                        return None;
                    }
                    matched.push(*axis_index);
                }
                CoordRelation::Rem { axis_index, .. } => {
                    let pair = pairs.get(axis_index)?;
                    if !pair.surjective || pair.rem_coord != coord_idx {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        let all_covered = axis_subset.iter().all(|ax| {
            matched.contains(ax)
                || domain
                    .axes
                    .get(*ax)
                    .is_some_and(|a| a.extent == Some(1) && a.upper == Some(1))
        });
        all_covered.then_some(matched)
    }

    /// True iff `coords` are a proven in-bounds, conflict-free projection over
    /// a subset (possibly empty for constant broadcasts) of `axis_subset`
    /// (covering broadcasts, `FloorDiv`, `Rem`, `(FloorDiv, Rem)` pairs, and
    /// injective affine slices).
    pub fn is_broadcast_over(&self, axis_subset: &[usize]) -> bool {
        if self.coords.is_empty() {
            return false;
        }
        let pairs = self.div_rem_pairs();
        let mut seen = HashSet::new();
        for (coord_idx, coord) in self.coords.iter().enumerate() {
            match coord {
                CoordRelation::Const {
                    in_bounds: true, ..
                } => {}
                CoordRelation::Affine {
                    terms,
                    injective: true,
                    in_bounds: true,
                    ..
                } => {
                    for term in terms {
                        if !axis_subset.contains(&term.axis_index) || !seen.insert(term.axis_index)
                        {
                            return false;
                        }
                    }
                }
                CoordRelation::FloorDiv {
                    axis_index,
                    in_bounds: true,
                    ..
                } => {
                    if !axis_subset.contains(axis_index) {
                        return false;
                    }
                    if let Some(pair) = pairs.get(axis_index) {
                        if pair.div_coord == coord_idx && !seen.insert(*axis_index) {
                            return false;
                        }
                    } else if !seen.insert(*axis_index) {
                        return false;
                    }
                }
                CoordRelation::Rem {
                    axis_index,
                    in_bounds: true,
                    ..
                } => {
                    if !axis_subset.contains(axis_index) {
                        return false;
                    }
                    if let Some(pair) = pairs.get(axis_index) {
                        if pair.rem_coord == coord_idx {
                            continue;
                        }
                    }
                    if !seen.insert(*axis_index) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    /// True iff every coordinate is proven in-bounds over `axis_subset` and at
    /// least one coordinate is a proven [`CoordRelation::BoundedSlice`] (e.g.
    /// `q[row, kv, g, w + (c % I)]`).
    pub fn is_bounded_slice_over(&self, axis_subset: &[usize]) -> bool {
        if self.coords.is_empty() {
            return false;
        }
        let mut saw_bounded = false;
        let mut seen = HashSet::new();
        for coord in &self.coords {
            match coord {
                CoordRelation::Const {
                    in_bounds: true, ..
                } => {}
                CoordRelation::Affine {
                    terms,
                    injective: true,
                    in_bounds: true,
                    ..
                } => {
                    for term in terms {
                        if !axis_subset.contains(&term.axis_index) || !seen.insert(term.axis_index)
                        {
                            return false;
                        }
                    }
                }
                CoordRelation::BoundedSlice {
                    axis_index,
                    in_bounds: true,
                } => {
                    if !axis_subset.contains(axis_index) || !seen.insert(*axis_index) {
                        return false;
                    }
                    saw_bounded = true;
                }
                CoordRelation::FloorDiv {
                    axis_index,
                    in_bounds: true,
                    ..
                }
                | CoordRelation::Rem {
                    axis_index,
                    in_bounds: true,
                    ..
                } => {
                    if !axis_subset.contains(axis_index) || !seen.insert(*axis_index) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        saw_bounded
    }

    /// True iff leading coordinates `0..coords.len()-1` form a full surjection
    /// onto `outer_axes` and the trailing coordinate is an injective in-bounds
    /// affine map over `inner_axes` (covering all `inner_axes`, e.g. quantized
    /// multi-plane `coeffs[row, kv, grp * 2 + slot]`).
    pub fn is_affine_trailing_slice(
        &self,
        domain: &AccessDomain<'_>,
        outer_axes: &[usize],
        inner_axes: &[usize],
    ) -> bool {
        if self.coords.len() < 2 || outer_axes.is_empty() || inner_axes.is_empty() {
            return false;
        }
        let prefix_rel = AccessRelation {
            tensor: self.tensor,
            storage: self.storage,
            effect: self.effect,
            coords: self.coords[..self.coords.len() - 1].to_vec(),
            guarded: self.guarded,
        };
        if prefix_rel.full_surjection_over(domain, outer_axes).is_none() {
            return false;
        }
        match self.coords.last().expect("coords.len() >= 2") {
            CoordRelation::Affine {
                terms,
                injective: true,
                in_bounds: true,
                ..
            } => {
                terms.len() == inner_axes.len()
                    && inner_axes
                        .iter()
                        .all(|ax| terms.iter().any(|t| t.axis_index == *ax))
            }
            _ => false,
        }
    }

    /// Leading indirect row access `(root_val, selector_witness, suffix_coords)`
    /// for both gather (`table[idx, ...]`) and scatter (`history[dst, ...]`).
    pub fn leading_indirect(&self) -> Option<(ValId, Option<&SelectorWitness>, &[CoordRelation])> {
        let (first, suffix) = self.coords.split_first()?;
        match first {
            CoordRelation::Indirect { root_val, selector } => {
                Some((*root_val, selector.as_ref(), suffix))
            }
            _ => None,
        }
    }
}

/// Analyze one tensor access site (`Load` or `Store`) into its guarded
/// [`AccessRelation`].
pub fn analyze_access<O: SymFactOracle>(
    program: &Computation,
    domain: &AccessDomain<'_>,
    oracle: &O,
    tensor: TensorId,
    indices: &[PureExpr],
    effect: AccessEffect,
) -> Option<AccessRelation> {
    let view = find_physical_view(program, tensor)?;
    if indices.len() != view.extents.len() {
        return None;
    }
    let coords = indices
        .iter()
        .zip(&view.extents)
        .map(|(idx, ext)| analyze_coord(idx, ext, domain, program, oracle))
        .collect();
    Some(AccessRelation {
        tensor,
        storage: view.storage,
        effect,
        coords,
        guarded: domain.guarded,
    })
}

/// True iff `expr` is the canonical absent-option sentinel (`-1i32` or `u32::MAX`).
pub fn is_sentinel_absent(expr: &PureExpr) -> bool {
    matches!(
        expr,
        PureExpr::Const(ReferenceScalar::I32(-1) | ReferenceScalar::U32(u32::MAX))
    )
}

/// Strip integer-to-integer `Cast` wrappers from a scalar `ValId` reference.
pub fn unwrap_int_val(expr: &PureExpr) -> Option<ValId> {
    match expr {
        PureExpr::Val(v) => Some(*v),
        PureExpr::Cast {
            arg,
            from: DType::I32 | DType::U32 | DType::U64,
            to: DType::I32 | DType::U32 | DType::U64,
        } => unwrap_int_val(arg),
        _ => None,
    }
}

fn find_physical_view(program: &Computation, tensor: TensorId) -> Option<&PhysicalView> {
    program.views.iter().find_map(|decl| match decl {
        ViewDecl::Physical { id, view, .. } if *id == tensor => Some(view),
        _ => None,
    })
}

fn int_dtype_range(dtype: DType) -> Option<IntRange> {
    match dtype {
        DType::I32 => Some(IntRange {
            lo: i128::from(i32::MIN),
            hi: i128::from(i32::MAX),
        }),
        DType::U32 => Some(IntRange {
            lo: 0,
            hi: i128::from(u32::MAX),
        }),
        DType::U64 => Some(IntRange {
            lo: 0,
            hi: i128::from(u64::MAX),
        }),
        _ => None,
    }
}

fn dtype_bit_width(dtype: DType) -> Option<u64> {
    match dtype {
        DType::I32 | DType::U32 => Some(32),
        DType::U64 => Some(64),
        _ => None,
    }
}

#[derive(Clone, Debug)]
struct AffineForm {
    base: i128,
    /// `(axis_idx, non_zero_coeff)` — each `axis_idx` appears at most once.
    coeffs: Vec<(usize, i128)>,
    /// Proven exact integer interval across the full symbolic domain.
    /// `None` when an axis or extent lacks a proven upper bound; any `Cast` or
    /// binary arithmetic operation MUST fail closed when `range` is `None`.
    range: Option<IntRange>,
}

impl AffineForm {
    fn constant(v: i128, range: Option<IntRange>) -> Self {
        Self {
            base: v,
            coeffs: Vec::new(),
            range,
        }
    }
}

fn lookup_let<'a>(
    domain: &AccessDomain<'a>,
    val: ValId,
) -> Option<(usize, usize, DType, &'a PureExpr)> {
    for (scope_idx, scope) in domain.scopes.iter().enumerate().rev() {
        for (stmt_pos, (_, stmt)) in scope.stmts.iter().enumerate().rev() {
            if let Statement::Let {
                dst, dtype, expr, ..
            } = stmt
            {
                if *dst == val {
                    return Some((scope_idx, stmt_pos, *dtype, expr));
                }
            }
        }
    }
    None
}

/// Finite-width-sound affine evaluator over `domain`.
///
/// Every `Cast`, `Add`, `Sub`, and `Mul` requires a proven [`IntRange`] fitting
/// the operand and result dtypes via [`IntRange::fits_dtype`] and
/// [`IntRange::combine_pure_binary`]. Bare `Axis(ax)` with unknown upper bound
/// is permitted only when no arithmetic or cast acts on it.
fn eval_affine_expr<O: SymFactOracle>(
    expr: &PureExpr,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
    depth: usize,
) -> Option<AffineForm> {
    if depth > 24 {
        return None;
    }
    match expr {
        PureExpr::Const(c) => {
            let v = match c {
                ReferenceScalar::I32(n) => i128::from(*n),
                ReferenceScalar::U32(n) => i128::from(*n),
                ReferenceScalar::U64(n) => i128::from(*n),
                _ => return None,
            };
            Some(AffineForm::constant(v, Some(IntRange::exact(v))))
        }
        PureExpr::Axis(ax) => {
            let idx = domain.axis_index(*ax)?;
            let range = domain.axes[idx].upper.map(|u| IntRange {
                lo: 0,
                hi: i128::from(u.saturating_sub(1)),
            });
            Some(AffineForm {
                base: 0,
                coeffs: vec![(idx, 1)],
                range,
            })
        }
        PureExpr::Extent { tensor, axis } => {
            let view = find_physical_view(program, *tensor)?;
            let ext = view.extents.get(*axis)?;
            let val = oracle.static_sym_u64(ext)?;
            let range = oracle.sym_upper_u64(ext).map(|hi| {
                let lo = oracle.sym_lower_u64(ext).min(hi);
                IntRange {
                    lo: i128::from(lo),
                    hi: i128::from(hi),
                }
            });
            Some(AffineForm::constant(i128::from(val), range))
        }
        PureExpr::Val(v) => {
            if let Some((scope_idx, stmt_pos, let_dtype, rhs)) = lookup_let(domain, *v) {
                let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                let inner = eval_affine_expr(rhs, &sub, program, oracle, depth + 1)?;
                if let Some(r) = inner.range {
                    if int_dtype_range(let_dtype).is_some() && !r.fits_dtype(let_dtype) {
                        return None;
                    }
                }
                return Some(inner);
            }
            let c = oracle.known_val_u64(*v)?;
            let ci = i128::from(c);
            Some(AffineForm::constant(ci, Some(IntRange::exact(ci))))
        }
        PureExpr::Cast { arg, from, to } => {
            let _ = int_dtype_range(*from)?;
            let _ = int_dtype_range(*to)?;
            let inner = eval_affine_expr(arg, domain, program, oracle, depth + 1)?;
            let range = inner.range?;
            if !range.fits_dtype(*from) || !range.fits_dtype(*to) {
                return None;
            }
            Some(inner)
        }
        PureExpr::Binary {
            op: op @ (PureBinaryOp::Add | PureBinaryOp::Sub | PureBinaryOp::Mul),
            lhs,
            rhs,
            dtype,
        } => {
            let _ = int_dtype_range(*dtype)?;
            let l = eval_affine_expr(lhs, domain, program, oracle, depth + 1)?;
            let r = eval_affine_expr(rhs, domain, program, oracle, depth + 1)?;
            let l_range = l.range?;
            let r_range = r.range?;
            if !l_range.fits_dtype(*dtype) || !r_range.fits_dtype(*dtype) {
                return None;
            }
            let range = l_range.combine_pure_binary(*op, r_range)?;
            if !range.fits_dtype(*dtype) {
                return None;
            }
            match op {
                PureBinaryOp::Add | PureBinaryOp::Sub => {
                    let sign = if *op == PureBinaryOp::Add { 1i128 } else { -1i128 };
                    let base = l.base.checked_add(r.base.checked_mul(sign)?)?;
                    let mut coeffs = l.coeffs;
                    for (ax, c) in r.coeffs {
                        let delta = c.checked_mul(sign)?;
                        if let Some((_, existing)) = coeffs.iter_mut().find(|(a, _)| *a == ax) {
                            *existing = existing.checked_add(delta)?;
                        } else {
                            coeffs.push((ax, delta));
                        }
                    }
                    coeffs.retain(|(_, c)| *c != 0);
                    Some(AffineForm {
                        base,
                        coeffs,
                        range: Some(range),
                    })
                }
                PureBinaryOp::Mul => {
                    let (scale, mut other) = if l.coeffs.is_empty() {
                        (l.base, r)
                    } else if r.coeffs.is_empty() {
                        (r.base, l)
                    } else {
                        return None;
                    };
                    other.base = other.base.checked_mul(scale)?;
                    for (_, c) in &mut other.coeffs {
                        *c = c.checked_mul(scale)?;
                    }
                    other.coeffs.retain(|(_, c)| *c != 0);
                    other.range = Some(range);
                    Some(other)
                }
                _ => unreachable!(),
            }
        }
        _ => None,
    }
}

/// Finite-width-sound interval evaluator over `domain` for proving non-affine
/// bounded slices (such as `w + (c % I)` or `c % U`) strictly within `[0, view_ext)`.
fn eval_int_range_expr<O: SymFactOracle>(
    expr: &PureExpr,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
    depth: usize,
) -> Option<IntRange> {
    if depth > 24 {
        return None;
    }
    match expr {
        PureExpr::Const(c) => {
            let v = match c {
                ReferenceScalar::I32(n) => i128::from(*n),
                ReferenceScalar::U32(n) => i128::from(*n),
                ReferenceScalar::U64(n) => i128::from(*n),
                _ => return None,
            };
            Some(IntRange::exact(v))
        }
        PureExpr::Axis(ax) => {
            let idx = domain.axis_index(*ax)?;
            let u = domain.axes[idx].upper?;
            Some(IntRange {
                lo: 0,
                hi: i128::from(u.saturating_sub(1)),
            })
        }
        PureExpr::Extent { tensor, axis } => {
            let view = find_physical_view(program, *tensor)?;
            let ext = view.extents.get(*axis)?;
            let hi = oracle.sym_upper_u64(ext)?;
            let lo = oracle.sym_lower_u64(ext).min(hi);
            IntRange::new(i128::from(lo), i128::from(hi))
        }
        PureExpr::Val(v) => {
            for (scope_idx, scope) in domain.scopes.iter().enumerate().rev() {
                for (stmt_pos, (_, stmt)) in scope.stmts.iter().enumerate().rev() {
                    match stmt {
                        Statement::Let {
                            dst, dtype, expr, ..
                        } if *dst == *v => {
                            let _ = int_dtype_range(*dtype)?;
                            let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                            let r = eval_int_range_expr(expr, &sub, program, oracle, depth + 1)?;
                            return r.fits_dtype(*dtype).then_some(r);
                        }
                        Statement::DivRem {
                            dst,
                            is_rem,
                            lhs,
                            rhs,
                            dtype,
                        } if *dst == *v => {
                            let _ = int_dtype_range(*dtype)?;
                            let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                            let lr = eval_int_range_expr(lhs, &sub, program, oracle, depth + 1)?;
                            let rr = eval_int_range_expr(rhs, &sub, program, oracle, depth + 1)?;
                            if lr.lo < 0
                                || !lr.fits_dtype(*dtype)
                                || rr.lo <= 0
                                || !rr.fits_dtype(*dtype)
                            {
                                return None;
                            }
                            let res = if *is_rem {
                                IntRange::new(0, lr.hi.min(rr.hi - 1))?
                            } else {
                                IntRange::new(lr.lo / rr.hi, lr.hi / rr.lo)?
                            };
                            return res.fits_dtype(*dtype).then_some(res);
                        }
                        _ => {}
                    }
                }
            }
            if let Some(c) = oracle.known_val_u64(*v) {
                return Some(IntRange::exact(i128::from(c)));
            }
            let hi = oracle.sym_upper_u64(&SymExpr::Param(*v))?;
            let lo = oracle.sym_lower_u64(&SymExpr::Param(*v)).min(hi);
            IntRange::new(i128::from(lo), i128::from(hi))
        }
        PureExpr::Cast { arg, from, to } => {
            let _ = int_dtype_range(*from)?;
            let _ = int_dtype_range(*to)?;
            let r = eval_int_range_expr(arg, domain, program, oracle, depth + 1)?;
            (r.fits_dtype(*from) && r.fits_dtype(*to)).then_some(r)
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            let _ = int_dtype_range(*dtype)?;
            let lr = eval_int_range_expr(lhs, domain, program, oracle, depth + 1)?;
            let rr = eval_int_range_expr(rhs, domain, program, oracle, depth + 1)?;
            if !lr.fits_dtype(*dtype) || !rr.fits_dtype(*dtype) {
                return None;
            }
            let res = match op {
                PureBinaryOp::Add
                | PureBinaryOp::Sub
                | PureBinaryOp::Mul
                | PureBinaryOp::Min
                | PureBinaryOp::Max => lr.combine_pure_binary(*op, rr)?,
                PureBinaryOp::Shr => {
                    let bits = i128::from(dtype_bit_width(*dtype)?);
                    if lr.lo < 0 || rr.lo < 0 || rr.hi >= bits {
                        return None;
                    }
                    IntRange::new(lr.lo >> (rr.hi as u32), lr.hi >> (rr.lo as u32))?
                }
                PureBinaryOp::BitAnd => {
                    if lr.lo < 0 || rr.lo < 0 {
                        return None;
                    }
                    IntRange::new(0, lr.hi.min(rr.hi))?
                }
                _ => return None,
            };
            res.fits_dtype(*dtype).then_some(res)
        }
        _ => None,
    }
}

/// Convert a domain-invariant stride expression to `(SymExpr, IntRange)` with
/// strict finite-width proof on every sub-operation.
fn eval_symbolic_stride<O: SymFactOracle>(
    expr: &PureExpr,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
    depth: usize,
) -> Option<(SymExpr, IntRange)> {
    if depth > 16 {
        return None;
    }
    match expr {
        PureExpr::Const(c) => {
            let v = match c {
                ReferenceScalar::I32(n) if *n > 0 => i64::from(*n),
                ReferenceScalar::U32(n) if *n > 0 => i64::from(*n),
                ReferenceScalar::U64(n) if *n > 0 => i64::try_from(*n).ok()?,
                _ => return None,
            };
            Some((SymExpr::Const(v), IntRange::exact(i128::from(v))))
        }
        PureExpr::Extent { tensor, axis } => {
            let view = find_physical_view(program, *tensor)?;
            let ext = view.extents.get(*axis)?;
            let hi = oracle.sym_upper_u64(ext)?;
            let lo = oracle.sym_lower_u64(ext).min(hi);
            Some((ext.clone(), IntRange::new(i128::from(lo), i128::from(hi))?))
        }
        PureExpr::Val(v) => {
            if let Some((scope_idx, stmt_pos, let_dtype, rhs)) = lookup_let(domain, *v) {
                let _ = int_dtype_range(let_dtype)?;
                let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                let (sym, r) = eval_symbolic_stride(rhs, &sub, program, oracle, depth + 1)?;
                return r.fits_dtype(let_dtype).then_some((sym, r));
            }
            if let Some(c) = oracle.known_val_u64(*v) {
                let ci = i64::try_from(c).ok()?;
                return Some((SymExpr::Const(ci), IntRange::exact(i128::from(c))));
            }
            let sym = SymExpr::Param(*v);
            let hi = oracle.sym_upper_u64(&sym)?;
            let lo = oracle.sym_lower_u64(&sym).min(hi);
            Some((sym, IntRange::new(i128::from(lo), i128::from(hi))?))
        }
        PureExpr::Cast { arg, from, to } => {
            let _ = int_dtype_range(*from)?;
            let _ = int_dtype_range(*to)?;
            let (sym, r) = eval_symbolic_stride(arg, domain, program, oracle, depth + 1)?;
            (r.fits_dtype(*from) && r.fits_dtype(*to)).then_some((sym, r))
        }
        PureExpr::Binary {
            op: op @ (PureBinaryOp::Add | PureBinaryOp::Sub | PureBinaryOp::Mul),
            lhs,
            rhs,
            dtype,
        } => {
            let _ = int_dtype_range(*dtype)?;
            let (ls, lr) = eval_symbolic_stride(lhs, domain, program, oracle, depth + 1)?;
            let (rs, rr) = eval_symbolic_stride(rhs, domain, program, oracle, depth + 1)?;
            if !lr.fits_dtype(*dtype) || !rr.fits_dtype(*dtype) {
                return None;
            }
            let r = lr.combine_pure_binary(*op, rr)?;
            if !r.fits_dtype(*dtype) {
                return None;
            }
            let sym = match op {
                PureBinaryOp::Add => SymExpr::Add(Box::new(ls), Box::new(rs)).simplify(),
                PureBinaryOp::Sub => SymExpr::Sub(Box::new(ls), Box::new(rs)).simplify(),
                PureBinaryOp::Mul => SymExpr::Mul(Box::new(ls), Box::new(rs)).simplify(),
                _ => unreachable!(),
            };
            Some((sym, r))
        }
        _ => None,
    }
}

/// Unpack a symbolic mixed-radix coordinate like `s * H + col` or
/// `(g * U + local) * P + ch` where strides or extents may be symbolic,
/// proving finite-width non-wrapping arithmetic on every `Mul`, `Add`, and `Cast`.
fn try_symbolic_mixed_radix_coord<O: SymFactOracle>(
    expr: &PureExpr,
    view_ext_sym: &SymExpr,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
) -> Option<CoordRelation> {
    /// Returns `(terms_minor_to_major, prod_extent_sym, proven_range)`.
    fn unpack<O: SymFactOracle>(
        expr: &PureExpr,
        domain: &AccessDomain<'_>,
        program: &Computation,
        oracle: &O,
        depth: usize,
    ) -> Option<(Vec<AffineTerm>, SymExpr, IntRange)> {
        if depth > 12 {
            return None;
        }
        match expr {
            PureExpr::Axis(ax) => {
                let idx = domain.axis_index(*ax)?;
                let u = domain.axes[idx].upper?;
                let range = IntRange {
                    lo: 0,
                    hi: i128::from(u.saturating_sub(1)),
                };
                Some((
                    vec![AffineTerm {
                        axis_index: idx,
                        stride: Some(1),
                    }],
                    domain.axes[idx].extent_sym.clone(),
                    range,
                ))
            }
            PureExpr::Val(v) => {
                let (scope_idx, stmt_pos, let_dtype, rhs) = lookup_let(domain, *v)?;
                let _ = int_dtype_range(let_dtype)?;
                let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                let (terms, prod, r) = unpack(rhs, &sub, program, oracle, depth + 1)?;
                r.fits_dtype(let_dtype).then_some((terms, prod, r))
            }
            PureExpr::Cast { arg, from, to } => {
                let _ = int_dtype_range(*from)?;
                let _ = int_dtype_range(*to)?;
                let (terms, prod, r) = unpack(arg, domain, program, oracle, depth + 1)?;
                (r.fits_dtype(*from) && r.fits_dtype(*to)).then_some((terms, prod, r))
            }
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs,
                rhs,
                dtype: add_dtype,
            } => {
                let _ = int_dtype_range(*add_dtype)?;
                let try_pair = |mul_side: &PureExpr,
                                minor_side: &PureExpr|
                 -> Option<(Vec<AffineTerm>, SymExpr, IntRange)> {
                    let (minor_terms, minor_ext, minor_range) =
                        unpack(minor_side, domain, program, oracle, depth + 1)?;
                    if minor_terms.len() != 1 || !minor_range.fits_dtype(*add_dtype) {
                        return None;
                    }
                    let minor_ax_idx = minor_terms[0].axis_index;

                    // Unwrap Let / lossless Cast on `mul_side` to find `Mul`.
                    let (ml, mr, mul_dtype, mul_domain, cast_dtypes) =
                        find_mul_expr(mul_side, domain, depth + 1)?;
                    let _ = int_dtype_range(mul_dtype)?;

                    let try_mul = |major_expr: &PureExpr,
                                   stride_expr: &PureExpr|
                     -> Option<(Vec<AffineTerm>, SymExpr, IntRange)> {
                        let (stride_sym, stride_range) = eval_symbolic_stride(
                            stride_expr,
                            &mul_domain,
                            program,
                            oracle,
                            0,
                        )?;
                        if !oracle.sym_extent_equal(&stride_sym, &minor_ext) {
                            return None;
                        }
                        let (mut major_terms, major_ext, major_range) =
                            unpack(major_expr, &mul_domain, program, oracle, depth + 1)?;
                        if major_terms.iter().any(|t| t.axis_index == minor_ax_idx) {
                            return None;
                        }
                        if !major_range.fits_dtype(mul_dtype) || !stride_range.fits_dtype(mul_dtype)
                        {
                            return None;
                        }
                        let mul_range =
                            major_range.combine_pure_binary(PureBinaryOp::Mul, stride_range)?;
                        if !mul_range.fits_dtype(mul_dtype) {
                            return None;
                        }
                        for dt in &cast_dtypes {
                            if !mul_range.fits_dtype(*dt) {
                                return None;
                            }
                        }
                        if !mul_range.fits_dtype(*add_dtype) {
                            return None;
                        }
                        let total_range =
                            mul_range.combine_pure_binary(PureBinaryOp::Add, minor_range)?;
                        if !total_range.fits_dtype(*add_dtype) {
                            return None;
                        }
                        // Scale all major terms by stride (if concrete; otherwise None).
                        let stride_i64 = oracle
                            .static_sym_u64(&stride_sym)
                            .and_then(|v| i64::try_from(v).ok());
                        for t in &mut major_terms {
                            t.stride = t.stride.zip(stride_i64).and_then(|(a, b)| a.checked_mul(b));
                        }
                        let mut out_terms = Vec::with_capacity(major_terms.len() + 1);
                        out_terms.push(AffineTerm {
                            axis_index: minor_ax_idx,
                            stride: Some(1),
                        });
                        out_terms.extend(major_terms);
                        let prod =
                            SymExpr::Mul(Box::new(major_ext), Box::new(minor_ext.clone()))
                                .simplify();
                        Some((out_terms, prod, total_range))
                    };
                    try_mul(&ml, &mr).or_else(|| try_mul(&mr, &ml))
                };
                try_pair(lhs, rhs).or_else(|| try_pair(rhs, lhs))
            }
            _ => None,
        }
    }

    fn find_mul_expr<'s>(
        expr: &PureExpr,
        domain: &AccessDomain<'s>,
        depth: usize,
    ) -> Option<(PureExpr, PureExpr, DType, AccessDomain<'s>, Vec<DType>)> {
        if depth > 12 {
            return None;
        }
        match expr {
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs,
                rhs,
                dtype,
            } => Some((
                (**lhs).clone(),
                (**rhs).clone(),
                *dtype,
                domain.clone(),
                Vec::new(),
            )),
            PureExpr::Val(v) => {
                let (scope_idx, stmt_pos, let_dtype, rhs) = lookup_let(domain, *v)?;
                let _ = int_dtype_range(let_dtype)?;
                let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                let (ml, mr, dt, d, mut casts) = find_mul_expr(rhs, &sub, depth + 1)?;
                casts.push(let_dtype);
                Some((ml, mr, dt, d, casts))
            }
            PureExpr::Cast { arg, from, to } => {
                let _ = int_dtype_range(*from)?;
                let _ = int_dtype_range(*to)?;
                let (ml, mr, dt, d, mut casts) = find_mul_expr(arg, domain, depth + 1)?;
                casts.push(*from);
                casts.push(*to);
                Some((ml, mr, dt, d, casts))
            }
            _ => None,
        }
    }

    let (terms, prod_ext, range) = unpack(expr, domain, program, oracle, 0)?;
    if terms.len() < 2 {
        return None;
    }
    let surjective = oracle.sym_extent_equal(&prod_ext, view_ext_sym);
    let view_ext_static = oracle.static_sym_u64(view_ext_sym);
    let in_bounds = surjective
        || view_ext_static.is_some_and(|v| range.lo >= 0 && range.hi < i128::from(v));
    if !in_bounds {
        return None;
    }
    let max_coord = u64::try_from(range.hi).ok();
    Some(CoordRelation::Affine {
        base: 0,
        terms,
        injective: true,
        max_coord,
        in_bounds,
        surjective,
    })
}

// ============================================================================
// Sentinel-Preserving Selector & Guard Witnesses (Computation + LoopIR)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JoinedWord {
    Val(ValId),
    Absent,
}

fn canonical_int_val_in_scopes(mut val: ValId, scopes: &[LexicalScope<'_>]) -> ValId {
    for scope in scopes.iter().rev() {
        for (_, stmt) in scope.stmts.iter().rev() {
            if let Statement::Let { dst, expr, .. } = stmt {
                if *dst == val {
                    if let Some(prev) = unwrap_int_val(expr) {
                        val = prev;
                    } else {
                        return val;
                    }
                }
            }
        }
    }
    val
}

fn match_sentinel_cond_pure(
    expr: &PureExpr,
    scopes: &[LexicalScope<'_>],
    depth: usize,
) -> Option<(ValId, bool)> {
    if depth > 16 {
        return None;
    }
    match expr {
        PureExpr::Val(v) => {
            for scope in scopes.iter().rev() {
                for (_, stmt) in scope.stmts.iter().rev() {
                    if let Statement::Let { dst, expr: rhs, .. } = stmt {
                        if dst == v {
                            return match_sentinel_cond_pure(rhs, scopes, depth + 1);
                        }
                    }
                }
            }
            None
        }
        PureExpr::Unary {
            op: UnaryOp::Not,
            arg,
            ..
        } => {
            let (v, present) = match_sentinel_cond_pure(arg, scopes, depth + 1)?;
            Some((v, !present))
        }
        PureExpr::Binary {
            op: op @ (PureBinaryOp::Ne | PureBinaryOp::Eq),
            lhs,
            rhs,
            ..
        } => {
            let present = *op == PureBinaryOp::Ne;
            if is_sentinel_absent(rhs) {
                return unwrap_int_val(lhs).map(|v| (v, present));
            }
            if is_sentinel_absent(lhs) {
                return unwrap_int_val(rhs).map(|v| (v, present));
            }
            None
        }
        _ => None,
    }
}

fn block_stmts_are_pure(stmts: &[(StmtId, Statement)]) -> bool {
    stmts.iter().all(|(_, s)| match s {
        Statement::Let { .. } => true,
        Statement::If {
            then_block,
            else_block,
            ..
        } => block_stmts_are_pure(&then_block.stmts) && block_stmts_are_pure(&else_block.stmts),
        _ => s.side_effect() == MemoryEffect::Pure,
    })
}

/// Resolve a scalar `If`-join arm expression through pure `Let`, integer `Cast`,
/// and nested sentinel-preserving `If` joins inside `arm_stmts`.
fn resolve_arm_word<'a>(
    expr: &PureExpr,
    arm_stmts: &'a [(StmtId, Statement)],
    enclosing_scopes: &[LexicalScope<'a>],
    depth: usize,
) -> Option<JoinedWord> {
    if depth > 16 {
        return None;
    }
    if is_sentinel_absent(expr) {
        return Some(JoinedWord::Absent);
    }
    let mut target = unwrap_int_val(expr)?;
    for (pos, (_, stmt)) in arm_stmts.iter().enumerate().rev() {
        match stmt {
            Statement::Let { dst, expr: rhs, .. } if *dst == target => {
                if is_sentinel_absent(rhs) {
                    return Some(JoinedWord::Absent);
                }
                target = unwrap_int_val(rhs)?;
            }
            Statement::If {
                cond,
                then_block,
                else_block,
                joins,
            } if joins
                .iter()
                .any(|(p, _, _)| matches!(p, RegionParam::Scalar(d, _) if *d == target)) =>
            {
                let mut prefix_scopes = enclosing_scopes.to_vec();
                prefix_scopes.push(LexicalScope {
                    stmts: &arm_stmts[..pos],
                    active_axes: 0,
                });
                let next = resolve_sentinel_if_join(
                    target,
                    cond,
                    &then_block.stmts,
                    &else_block.stmts,
                    joins,
                    &prefix_scopes,
                    depth + 1,
                )?;
                match next {
                    JoinedWord::Absent => return Some(JoinedWord::Absent),
                    JoinedWord::Val(v) => target = v,
                }
            }
            _ => {}
        }
    }
    Some(JoinedWord::Val(target))
}

/// Verify that an `If` join for `target` is sentinel-preserving: either both
/// arms resolve to the exact same canonical selector word, or the absent arm
/// yields sentinel `-1`/`u32::MAX` while `cond` tests that exact same selector
/// word against the sentinel.
fn resolve_sentinel_if_join<'a>(
    target: ValId,
    cond: &PureExpr,
    then_stmts: &'a [(StmtId, Statement)],
    else_stmts: &'a [(StmtId, Statement)],
    joins: &[(RegionParam, RegionValue, RegionValue)],
    preceding_scopes: &[LexicalScope<'a>],
    depth: usize,
) -> Option<JoinedWord> {
    if depth > 16 {
        return None;
    }
    let (_, tv, ev) = joins
        .iter()
        .find(|(p, _, _)| matches!(p, RegionParam::Scalar(d, _) if *d == target))?;
    let (RegionValue::Scalar(te, _), RegionValue::Scalar(ee, _)) = (tv, ev) else {
        return None;
    };
    let tw = resolve_arm_word(te, then_stmts, preceding_scopes, depth + 1)?;
    let ew = resolve_arm_word(ee, else_stmts, preceding_scopes, depth + 1)?;
    match (tw, ew) {
        (JoinedWord::Absent, JoinedWord::Absent) => Some(JoinedWord::Absent),
        (JoinedWord::Val(v1), JoinedWord::Val(v2)) => {
            let c1 = canonical_int_val_in_scopes(v1, preceding_scopes);
            let c2 = canonical_int_val_in_scopes(v2, preceding_scopes);
            (c1 == c2).then_some(JoinedWord::Val(v1))
        }
        (JoinedWord::Val(v), JoinedWord::Absent) => {
            if !block_stmts_are_pure(else_stmts) {
                return None;
            }
            let (cond_val, then_is_present) =
                match_sentinel_cond_pure(cond, preceding_scopes, 0)?;
            if !then_is_present {
                return None;
            }
            let cv = canonical_int_val_in_scopes(cond_val, preceding_scopes);
            let vv = canonical_int_val_in_scopes(v, preceding_scopes);
            (cv == vv).then_some(JoinedWord::Val(v))
        }
        (JoinedWord::Absent, JoinedWord::Val(v)) => {
            if !block_stmts_are_pure(then_stmts) {
                return None;
            }
            let (cond_val, then_is_present) =
                match_sentinel_cond_pure(cond, preceding_scopes, 0)?;
            if then_is_present {
                return None;
            }
            let cv = canonical_int_val_in_scopes(cond_val, preceding_scopes);
            let vv = canonical_int_val_in_scopes(v, preceding_scopes);
            (cv == vv).then_some(JoinedWord::Val(v))
        }
    }
}

/// Trace an indirect scalar `ValId` back through `Let`, integer `Cast`, and
/// sentinel-preserving `If` joins across `domain.scopes` to its originating
/// integer selector `Statement::Load`.
pub fn trace_selector_witness<O: SymFactOracle>(
    root: ValId,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
) -> Option<SelectorWitness> {
    trace_selector_witness_inner(root, domain, program, oracle, false)
}

fn trace_selector_witness_inner<O: SymFactOracle>(
    root: ValId,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
    allow_component: bool,
) -> Option<SelectorWitness> {
    let mut target = root;
    for (scope_idx, scope) in domain.scopes.iter().enumerate().rev() {
        for (stmt_pos, (stmt_id, stmt)) in scope.stmts.iter().enumerate().rev() {
            match stmt {
                Statement::Let { dst, expr, .. } if *dst == target => {
                    target = unwrap_int_val(expr)?;
                }
                Statement::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } if joins
                    .iter()
                    .any(|(p, _, _)| matches!(p, RegionParam::Scalar(d, _) if *d == target)) =>
                {
                    let prefix = domain.prefix_before_stmt(scope_idx, stmt_pos);
                    match resolve_sentinel_if_join(
                        target,
                        cond,
                        &then_block.stmts,
                        &else_block.stmts,
                        joins,
                        &prefix.scopes,
                        0,
                    )? {
                        JoinedWord::Val(v) => target = v,
                        JoinedWord::Absent => return None,
                    }
                }
                Statement::Load {
                    dst,
                    tensor,
                    indices,
                    component,
                    dtype: dtype @ (DType::I32 | DType::U32 | DType::U64),
                    ..
                } if *dst == target && (allow_component || component.is_none()) => {
                    let sub_domain = domain.prefix_before_stmt(scope_idx, stmt_pos);
                    let access = analyze_access(
                        program,
                        &sub_domain,
                        oracle,
                        *tensor,
                        indices,
                        AccessEffect::Read,
                    )?;
                    return Some(SelectorWitness {
                        load_stmt_id: *stmt_id,
                        tensor: *tensor,
                        dtype: *dtype,
                        scope_idx,
                        access: Box::new(access),
                    });
                }
                _ => {}
            }
        }
    }
    None
}

/// Recognize an optional-sentinel guard condition (`val != -1` / `val != u32::MAX`
/// or `val == -1` / `val == u32::MAX`) traced back through `Let`, integer `Cast`,
/// and sentinel-preserving `If` joins to a selector `Statement::Load`.
pub fn match_sentinel_guard<O: SymFactOracle>(
    cond: &PureExpr,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
) -> Option<SentinelGuardWitness> {
    let (tested_val, then_is_present) = match_sentinel_cond_pure(cond, &domain.scopes, 0)?;
    let selector = trace_selector_witness(tested_val, domain, program, oracle)?;
    Some(SentinelGuardWitness {
        then_is_present,
        tested_val,
        selector,
    })
}

/// Recognize an optional-sentinel guard condition over lowered `LoopProgram`
/// (`crate::Stmt`), sharing the exact same sentinel-absent and `If`-join rules
/// as [`match_sentinel_guard`].
pub fn match_sentinel_guard_loop_ir(
    cond: &PureExpr,
    val_defs: &HashMap<ValId, (StmtId, &Stmt)>,
) -> Option<LoopIrSentinelGuard> {
    fn canonical_val_loop(mut val: ValId, val_defs: &HashMap<ValId, (StmtId, &Stmt)>) -> ValId {
        for _ in 0..16 {
            match val_defs.get(&val).map(|(_, s)| *s) {
                Some(Stmt::Let { expr, .. }) => {
                    if let Some(prev) = unwrap_int_val(expr) {
                        val = prev;
                    } else {
                        return val;
                    }
                }
                _ => return val,
            }
        }
        val
    }

    fn is_sentinel_absent_loop(
        expr: &PureExpr,
        val_defs: &HashMap<ValId, (StmtId, &Stmt)>,
        depth: usize,
    ) -> bool {
        if depth > 16 {
            return false;
        }
        if is_sentinel_absent(expr) {
            return true;
        }
        if let Some(v) = unwrap_int_val(expr) {
            if let Some((_, Stmt::Let { expr: rhs, .. })) = val_defs.get(&v) {
                return is_sentinel_absent_loop(rhs, val_defs, depth + 1);
            }
        }
        false
    }

    fn match_cond_loop(
        expr: &PureExpr,
        val_defs: &HashMap<ValId, (StmtId, &Stmt)>,
        depth: usize,
    ) -> Option<(ValId, bool)> {
        if depth > 16 {
            return None;
        }
        match expr {
            PureExpr::Val(v) => match val_defs.get(v).map(|(_, s)| *s) {
                Some(Stmt::Let { expr: rhs, .. }) => match_cond_loop(rhs, val_defs, depth + 1),
                _ => None,
            },
            PureExpr::Unary {
                op: UnaryOp::Not,
                arg,
                ..
            } => {
                let (v, present) = match_cond_loop(arg, val_defs, depth + 1)?;
                Some((v, !present))
            }
            PureExpr::Binary {
                op: op @ (PureBinaryOp::Ne | PureBinaryOp::Eq),
                lhs,
                rhs,
                ..
            } => {
                let present = *op == PureBinaryOp::Ne;
                if is_sentinel_absent_loop(rhs, val_defs, depth + 1) {
                    return unwrap_int_val(lhs).map(|v| (v, present));
                }
                if is_sentinel_absent_loop(lhs, val_defs, depth + 1) {
                    return unwrap_int_val(rhs).map(|v| (v, present));
                }
                None
            }
            _ => None,
        }
    }

    fn stmts_pure_loop(stmts: &[(StmtId, Stmt)]) -> bool {
        stmts.iter().all(|(_, s)| match s {
            Stmt::Let { .. } => true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => stmts_pure_loop(&then_block.stmts) && stmts_pure_loop(&else_block.stmts),
            _ => false,
        })
    }

    fn resolve_word_loop(
        expr: &PureExpr,
        val_defs: &HashMap<ValId, (StmtId, &Stmt)>,
        depth: usize,
    ) -> Option<JoinedWord> {
        if depth > 16 {
            return None;
        }
        if is_sentinel_absent_loop(expr, val_defs, depth + 1) {
            return Some(JoinedWord::Absent);
        }
        let mut target = unwrap_int_val(expr)?;
        for _ in 0..16 {
            match val_defs.get(&target).map(|(_, s)| *s) {
                Some(Stmt::Let { expr: rhs, .. }) => {
                    if is_sentinel_absent_loop(rhs, val_defs, depth + 1) {
                        return Some(JoinedWord::Absent);
                    }
                    target = unwrap_int_val(rhs)?;
                }
                Some(Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                }) => match resolve_if_loop(
                    target,
                    cond,
                    &then_block.stmts,
                    &else_block.stmts,
                    joins,
                    val_defs,
                    depth + 1,
                )? {
                    JoinedWord::Absent => return Some(JoinedWord::Absent),
                    JoinedWord::Val(v) => target = v,
                },
                _ => return Some(JoinedWord::Val(target)),
            }
        }
        None
    }

    fn resolve_if_loop(
        target: ValId,
        cond: &PureExpr,
        then_stmts: &[(StmtId, Stmt)],
        else_stmts: &[(StmtId, Stmt)],
        joins: &[(RegionParam, RegionValue, RegionValue)],
        val_defs: &HashMap<ValId, (StmtId, &Stmt)>,
        depth: usize,
    ) -> Option<JoinedWord> {
        if depth > 16 {
            return None;
        }
        let (_, tv, ev) = joins
            .iter()
            .find(|(p, _, _)| matches!(p, RegionParam::Scalar(d, _) if *d == target))?;
        let (RegionValue::Scalar(te, _), RegionValue::Scalar(ee, _)) = (tv, ev) else {
            return None;
        };
        let tw = resolve_word_loop(te, val_defs, depth + 1)?;
        let ew = resolve_word_loop(ee, val_defs, depth + 1)?;
        match (tw, ew) {
            (JoinedWord::Absent, JoinedWord::Absent) => Some(JoinedWord::Absent),
            (JoinedWord::Val(v1), JoinedWord::Val(v2)) => {
                let c1 = canonical_val_loop(v1, val_defs);
                let c2 = canonical_val_loop(v2, val_defs);
                (c1 == c2).then_some(JoinedWord::Val(v1))
            }
            (JoinedWord::Val(v), JoinedWord::Absent) => {
                if !stmts_pure_loop(else_stmts) {
                    return None;
                }
                let (cond_val, then_is_present) = match_cond_loop(cond, val_defs, depth + 1)?;
                if !then_is_present {
                    return None;
                }
                (canonical_val_loop(cond_val, val_defs) == canonical_val_loop(v, val_defs))
                    .then_some(JoinedWord::Val(v))
            }
            (JoinedWord::Absent, JoinedWord::Val(v)) => {
                if !stmts_pure_loop(then_stmts) {
                    return None;
                }
                let (cond_val, then_is_present) = match_cond_loop(cond, val_defs, depth + 1)?;
                if then_is_present {
                    return None;
                }
                (canonical_val_loop(cond_val, val_defs) == canonical_val_loop(v, val_defs))
                    .then_some(JoinedWord::Val(v))
            }
        }
    }

    let (tested_val, then_is_present) = match_cond_loop(cond, val_defs, 0)?;
    let JoinedWord::Val(target) = resolve_word_loop(&PureExpr::Val(tested_val), val_defs, 0)?
    else {
        return None;
    };
    let (
        load_stmt_id,
        Stmt::Load {
            tensor,
            indices,
            component: None,
            dtype: dtype @ (DType::I32 | DType::U32 | DType::U64),
            ..
        },
    ) = val_defs.get(&target)?
    else {
        return None;
    };
    Some(LoopIrSentinelGuard {
        then_is_present,
        tested_val,
        load_stmt_id: *load_stmt_id,
        tensor: *tensor,
        dtype: *dtype,
        indices: indices.clone(),
    })
}

// ============================================================================
// FloorDiv & Rem Coordinate Recognizers
// ============================================================================

fn try_floor_div_coord<O: SymFactOracle>(
    expr: &PureExpr,
    view_ext_static: Option<u64>,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
    depth: usize,
) -> Option<CoordRelation> {
    if depth > 16 {
        return None;
    }
    match expr {
        PureExpr::Cast { arg, from, to } => {
            let _ = int_dtype_range(*from)?;
            let _ = int_dtype_range(*to)?;
            let inner =
                try_floor_div_coord(arg, view_ext_static, domain, program, oracle, depth + 1)?;
            if let CoordRelation::FloorDiv {
                axis_index,
                divisor,
                ..
            } = inner
            {
                let hi = domain.axes[axis_index]
                    .upper
                    .map(|u| u.saturating_sub(1) / divisor)?;
                let r = IntRange {
                    lo: 0,
                    hi: i128::from(hi),
                };
                if r.fits_dtype(*from) && r.fits_dtype(*to) {
                    return Some(inner);
                }
            }
            None
        }
        PureExpr::Val(id) => {
            if let Some((scope_idx, stmt_pos, let_dtype, rhs)) = lookup_let(domain, *id) {
                let _ = int_dtype_range(let_dtype)?;
                let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                let inner =
                    try_floor_div_coord(rhs, view_ext_static, &sub, program, oracle, depth + 1)?;
                if let CoordRelation::FloorDiv {
                    axis_index,
                    divisor,
                    ..
                } = inner
                {
                    let hi = domain.axes[axis_index]
                        .upper
                        .map(|u| u.saturating_sub(1) / divisor)?;
                    let r = IntRange {
                        lo: 0,
                        hi: i128::from(hi),
                    };
                    if r.fits_dtype(let_dtype) {
                        return Some(inner);
                    }
                }
                return None;
            }
            for (scope_idx, scope) in domain.scopes.iter().enumerate().rev() {
                for (stmt_pos, (_, st)) in scope.stmts.iter().enumerate().rev() {
                    if let Statement::DivRem {
                        dst,
                        is_rem: false,
                        lhs,
                        rhs,
                        dtype,
                    } = st
                    {
                        if dst == id && int_dtype_range(*dtype).is_some() {
                            let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                            let l = eval_affine_expr(lhs, &sub, program, oracle, 0)?;
                            let r = eval_affine_expr(rhs, &sub, program, oracle, 0)?;
                            let lr = l.range?;
                            let rr = r.range?;
                            if l.base == 0
                                && l.coeffs.len() == 1
                                && l.coeffs[0].1 == 1
                                && lr.lo >= 0
                                && lr.fits_dtype(*dtype)
                                && r.coeffs.is_empty()
                                && r.base > 0
                                && rr.fits_dtype(*dtype)
                            {
                                let axis_index = l.coeffs[0].0;
                                let divisor = u64::try_from(r.base).ok()?;
                                return Some(build_floor_div_relation(
                                    axis_index,
                                    divisor,
                                    view_ext_static,
                                    domain,
                                    oracle,
                                ));
                            }
                        }
                    }
                }
            }
            None
        }
        PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs,
            rhs,
            dtype,
        } => {
            let bits = dtype_bit_width(*dtype)?;
            let l = eval_affine_expr(lhs, domain, program, oracle, 0)?;
            let r = eval_affine_expr(rhs, domain, program, oracle, 0)?;
            let lr = l.range?;
            let rr = r.range?;
            if l.base == 0
                && l.coeffs.len() == 1
                && l.coeffs[0].1 == 1
                && lr.lo >= 0
                && lr.fits_dtype(*dtype)
                && r.coeffs.is_empty()
                && r.base >= 0
                && rr.fits_dtype(*dtype)
            {
                let shift = u64::try_from(r.base).ok()?;
                if shift >= bits {
                    return None;
                }
                let divisor = 1u64.checked_shl(shift as u32)?;
                let axis_index = l.coeffs[0].0;
                return Some(build_floor_div_relation(
                    axis_index,
                    divisor,
                    view_ext_static,
                    domain,
                    oracle,
                ));
            }
            None
        }
        _ => None,
    }
}

fn build_floor_div_relation<O: SymFactOracle>(
    axis_index: usize,
    divisor: u64,
    view_ext_static: Option<u64>,
    domain: &AccessDomain<'_>,
    oracle: &O,
) -> CoordRelation {
    let ax_static = oracle.static_sym_u64(&domain.axes[axis_index].extent_sym);
    let ax_upper = domain.axes[axis_index].upper;
    let matches_extent = match (ax_static, view_ext_static) {
        (Some(a), Some(v)) => a.div_ceil(divisor) == v,
        _ => false,
    };
    let in_bounds = matches_extent
        || match (ax_upper, view_ext_static) {
            (Some(0), _) => true,
            (Some(u), Some(v)) => (u - 1) / divisor < v,
            _ => false,
        };
    let exact_multiple = ax_static.is_some_and(|a| a % divisor == 0);
    CoordRelation::FloorDiv {
        axis_index,
        divisor,
        matches_extent,
        in_bounds,
        exact_multiple,
    }
}

fn try_rem_coord<O: SymFactOracle>(
    expr: &PureExpr,
    view_ext_sym: &SymExpr,
    view_ext_static: Option<u64>,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
    depth: usize,
) -> Option<CoordRelation> {
    if depth > 16 {
        return None;
    }
    match expr {
        PureExpr::Cast { arg, from, to } => {
            let _ = int_dtype_range(*from)?;
            let _ = int_dtype_range(*to)?;
            let inner = try_rem_coord(
                arg,
                view_ext_sym,
                view_ext_static,
                domain,
                program,
                oracle,
                depth + 1,
            )?;
            if let CoordRelation::Rem {
                axis_index,
                modulus,
                ..
            } = inner
            {
                let hi = domain.axes[axis_index]
                    .upper
                    .map(|u| u.saturating_sub(1).min(modulus - 1))?;
                let r = IntRange {
                    lo: 0,
                    hi: i128::from(hi),
                };
                if r.fits_dtype(*from) && r.fits_dtype(*to) {
                    return Some(inner);
                }
            }
            None
        }
        PureExpr::Val(id) => {
            if let Some((scope_idx, stmt_pos, let_dtype, rhs)) = lookup_let(domain, *id) {
                let _ = int_dtype_range(let_dtype)?;
                let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                let inner = try_rem_coord(
                    rhs,
                    view_ext_sym,
                    view_ext_static,
                    &sub,
                    program,
                    oracle,
                    depth + 1,
                )?;
                if let CoordRelation::Rem {
                    axis_index,
                    modulus,
                    ..
                } = inner
                {
                    let hi = domain.axes[axis_index]
                        .upper
                        .map(|u| u.saturating_sub(1).min(modulus - 1))?;
                    let r = IntRange {
                        lo: 0,
                        hi: i128::from(hi),
                    };
                    if r.fits_dtype(let_dtype) {
                        return Some(inner);
                    }
                }
                return None;
            }
            for (scope_idx, scope) in domain.scopes.iter().enumerate().rev() {
                for (stmt_pos, (_, st)) in scope.stmts.iter().enumerate().rev() {
                    if let Statement::DivRem {
                        dst,
                        is_rem: true,
                        lhs,
                        rhs,
                        dtype,
                    } = st
                    {
                        if dst == id && int_dtype_range(*dtype).is_some() {
                            let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                            let l = eval_affine_expr(lhs, &sub, program, oracle, 0)?;
                            let r = eval_affine_expr(rhs, &sub, program, oracle, 0)?;
                            let lr = l.range?;
                            let rr = r.range?;
                            if l.base == 0
                                && l.coeffs.len() == 1
                                && l.coeffs[0].1 == 1
                                && lr.lo >= 0
                                && lr.fits_dtype(*dtype)
                                && r.coeffs.is_empty()
                                && r.base > 0
                                && rr.fits_dtype(*dtype)
                            {
                                let axis_index = l.coeffs[0].0;
                                let modulus = u64::try_from(r.base).ok()?;
                                return Some(build_rem_relation(
                                    axis_index,
                                    modulus,
                                    view_ext_sym,
                                    view_ext_static,
                                    domain,
                                    oracle,
                                ));
                            }
                        }
                    }
                }
            }
            None
        }
        PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs,
            rhs,
            dtype,
        } => {
            let _ = int_dtype_range(*dtype)?;
            let l = eval_affine_expr(lhs, domain, program, oracle, 0)?;
            let r = eval_affine_expr(rhs, domain, program, oracle, 0)?;
            let lr = l.range?;
            let rr = r.range?;
            let (ax_form, mask_form) = if l.coeffs.len() == 1 && r.coeffs.is_empty() {
                (l, r)
            } else if r.coeffs.len() == 1 && l.coeffs.is_empty() {
                (r, l)
            } else {
                return None;
            };
            if ax_form.base == 0
                && ax_form.coeffs[0].1 == 1
                && lr.lo >= 0
                && rr.lo >= 0
                && lr.fits_dtype(*dtype)
                && rr.fits_dtype(*dtype)
                && mask_form.base > 0
            {
                let mask = u64::try_from(mask_form.base).ok()?;
                let modulus = mask.checked_add(1)?;
                if modulus.is_power_of_two() {
                    let axis_index = ax_form.coeffs[0].0;
                    return Some(build_rem_relation(
                        axis_index,
                        modulus,
                        view_ext_sym,
                        view_ext_static,
                        domain,
                        oracle,
                    ));
                }
            }
            None
        }
        _ => None,
    }
}

fn build_rem_relation<O: SymFactOracle>(
    axis_index: usize,
    modulus: u64,
    view_ext_sym: &SymExpr,
    view_ext_static: Option<u64>,
    domain: &AccessDomain<'_>,
    oracle: &O,
) -> CoordRelation {
    let matches_extent = view_ext_static == Some(modulus)
        || i64::try_from(modulus)
            .ok()
            .is_some_and(|m| oracle.sym_extent_equal(view_ext_sym, &SymExpr::Const(m)));
    let max_val = match domain.axes[axis_index].upper {
        Some(0) => None,
        Some(u) => Some((u - 1).min(modulus - 1)),
        None => Some(modulus - 1),
    };
    let in_bounds = matches_extent
        || match (max_val, view_ext_static) {
            (None, _) => true,
            (Some(m), Some(v)) => m < v,
            _ => false,
        };
    CoordRelation::Rem {
        axis_index,
        modulus,
        matches_extent,
        in_bounds,
    }
}

fn expr_mentioned_axes(
    expr: &PureExpr,
    domain: &AccessDomain<'_>,
    out: &mut HashSet<usize>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    match expr {
        PureExpr::Axis(ax) => {
            if let Some(i) = domain.axis_index(*ax) {
                out.insert(i);
            }
        }
        PureExpr::Val(v) => {
            for (scope_idx, scope) in domain.scopes.iter().enumerate().rev() {
                for (stmt_pos, (_, stmt)) in scope.stmts.iter().enumerate().rev() {
                    match stmt {
                        Statement::Let { dst, expr: rhs, .. } if dst == v => {
                            let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                            expr_mentioned_axes(rhs, &sub, out, depth + 1);
                            return;
                        }
                        Statement::DivRem { dst, lhs, rhs, .. } if dst == v => {
                            let sub = domain.prefix_before_stmt(scope_idx, stmt_pos);
                            expr_mentioned_axes(lhs, &sub, out, depth + 1);
                            expr_mentioned_axes(rhs, &sub, out, depth + 1);
                            return;
                        }
                        _ => {}
                    }
                }
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_mentioned_axes(lhs, domain, out, depth + 1);
            expr_mentioned_axes(rhs, domain, out, depth + 1);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => {
            expr_mentioned_axes(arg, domain, out, depth + 1);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                expr_mentioned_axes(a, domain, out, depth + 1);
            }
        }
        _ => {}
    }
}

/// Classify a pure integer coordinate expression that combines at least one
/// outer selector `Load` (e.g. `taped = previous_tape[slot]`, `seg.start =
/// segments[slot].start`, or `pub_len = min(stop[slot], seg.len())`) with
/// domain axes, constants, or other selector loads via pure integer arithmetic
/// (`+`, `-`, `*`, `min`, `max`, integer casts). Returns the primary selector
/// root `(ValId, Option<SelectorWitness>)` only when EVERY sub-expression is
/// accounted for (never accepts opaque/unknown sub-expressions).
fn find_indirect_selector_root<O: SymFactOracle>(
    expr: &PureExpr,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
    depth: usize,
) -> Option<(ValId, Option<SelectorWitness>)> {
    enum LeafStatus {
        PureIndex,
        Selector(ValId, Option<SelectorWitness>),
    }

    fn walk<O: SymFactOracle>(
        expr: &PureExpr,
        domain: &AccessDomain<'_>,
        program: &Computation,
        oracle: &O,
        depth: usize,
    ) -> Option<LeafStatus> {
        if depth > 16 {
            return None;
        }
        match expr {
            PureExpr::Const(
                ReferenceScalar::I32(_)
                | ReferenceScalar::U32(_)
                | ReferenceScalar::U64(_),
            )
            | PureExpr::Extent { .. } => Some(LeafStatus::PureIndex),
            PureExpr::Axis(ax) => domain
                .axis_index(*ax)
                .map(|_| LeafStatus::PureIndex),
            PureExpr::Cast { arg, .. } | PureExpr::Bitcast { arg, .. } => {
                walk(arg, domain, program, oracle, depth + 1)
            }
            PureExpr::Val(v) => {
                if let Some(sel) = trace_selector_witness_inner(*v, domain, program, oracle, true) {
                    return Some(LeafStatus::Selector(*v, Some(sel)));
                }
                for scope in domain.scopes.iter().rev() {
                    for (_, stmt) in scope.stmts.iter().rev() {
                        match stmt {
                            Statement::Let { dst, expr: rhs, .. } if *dst == *v => {
                                return walk(rhs, domain, program, oracle, depth + 1);
                            }
                            Statement::If { joins, .. } => {
                                if let Some((_, RegionValue::Scalar(te, _), RegionValue::Scalar(ee, _))) =
                                    joins.iter().find(|(p, _, _)| {
                                        matches!(p, RegionParam::Scalar(d, _) if *d == *v)
                                    })
                                {
                                    let t = walk(te, domain, program, oracle, depth + 1)?;
                                    let e = walk(ee, domain, program, oracle, depth + 1)?;
                                    return Some(match (t, e) {
                                        (LeafStatus::Selector(sv, s), _)
                                        | (_, LeafStatus::Selector(sv, s)) => {
                                            LeafStatus::Selector(sv, s)
                                        }
                                        (LeafStatus::PureIndex, LeafStatus::PureIndex) => {
                                            LeafStatus::PureIndex
                                        }
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if oracle.eval_sym_u64(&SymExpr::Param(*v)).is_some()
                    || oracle.sym_upper_u64(&SymExpr::Param(*v)).is_some()
                {
                    Some(LeafStatus::PureIndex)
                } else {
                    None
                }
            }
            PureExpr::Select {
                then_val, else_val, ..
            } => {
                let t = walk(then_val, domain, program, oracle, depth + 1)?;
                let e = walk(else_val, domain, program, oracle, depth + 1)?;
                Some(match (t, e) {
                    (LeafStatus::Selector(v, s), _) | (_, LeafStatus::Selector(v, s)) => {
                        LeafStatus::Selector(v, s)
                    }
                    (LeafStatus::PureIndex, LeafStatus::PureIndex) => LeafStatus::PureIndex,
                })
            }
            PureExpr::Binary {
                op:
                    PureBinaryOp::Add
                    | PureBinaryOp::Sub
                    | PureBinaryOp::Mul
                    | PureBinaryOp::Min
                    | PureBinaryOp::Max,
                lhs,
                rhs,
                ..
            } => {
                let l = walk(lhs, domain, program, oracle, depth + 1)?;
                let r = walk(rhs, domain, program, oracle, depth + 1)?;
                match (l, r) {
                    (LeafStatus::Selector(v, s), _) | (_, LeafStatus::Selector(v, s)) => {
                        Some(LeafStatus::Selector(v, s))
                    }
                    (LeafStatus::PureIndex, LeafStatus::PureIndex) => Some(LeafStatus::PureIndex),
                }
            }
            PureExpr::Math {
                op: crate::PureMathOp::Min | crate::PureMathOp::Max,
                args,
                ..
            } => {
                let mut found = None;
                for arg in args {
                    match walk(arg, domain, program, oracle, depth + 1)? {
                        LeafStatus::Selector(v, s) if found.is_none() => found = Some((v, s)),
                        LeafStatus::Selector(..) | LeafStatus::PureIndex => {}
                    }
                }
                Some(match found {
                    Some((v, s)) => LeafStatus::Selector(v, s),
                    None => LeafStatus::PureIndex,
                })
            }
            _ => None,
        }
    }

    match walk(expr, domain, program, oracle, depth)? {
        LeafStatus::Selector(v, sel) => Some((v, sel)),
        LeafStatus::PureIndex => None,
    }
}

fn analyze_coord<O: SymFactOracle>(
    expr: &PureExpr,
    view_ext_sym: &SymExpr,
    domain: &AccessDomain<'_>,
    program: &Computation,
    oracle: &O,
) -> CoordRelation {
    let view_ext_static = oracle.static_sym_u64(view_ext_sym);
    let singleton_extent = oracle.sym_equal(view_ext_sym, &SymExpr::Const(1))
        || view_ext_static == Some(1);

    // 1. Finite-width-proven concrete affine / constant coordinate.
    if let Some(affine) = eval_affine_expr(expr, domain, program, oracle, 0) {
        if affine.coeffs.is_empty() {
            if let Ok(value) = u64::try_from(affine.base) {
                let in_bounds = view_ext_static
                    .map_or(value == 0 && singleton_extent, |e| value < e);
                return CoordRelation::Const {
                    value,
                    in_bounds,
                    singleton_extent,
                };
            }
        } else if affine.base >= 0 && affine.coeffs.iter().all(|&(_, c)| c > 0) {
            if let Ok(base) = u64::try_from(affine.base) {
                let mut terms: Vec<(usize, u64)> = Vec::with_capacity(affine.coeffs.len());
                let mut ok = true;
                for &(ax_idx, c) in &affine.coeffs {
                    let Ok(stride) = u64::try_from(c) else {
                        ok = false;
                        break;
                    };
                    if i64::try_from(stride).is_err() {
                        ok = false;
                        break;
                    }
                    terms.push((ax_idx, stride));
                }
                if ok {
                    terms.sort_by_key(|&(_, stride)| stride);
                    let all_static_extents: Option<Vec<u64>> = terms
                        .iter()
                        .map(|&(ax_idx, _)| oracle.static_sym_u64(&domain.axes[ax_idx].extent_sym))
                        .collect();
                    let (injective, max_coord, in_bounds, surjective) =
                        if let Some(exts) = all_static_extents {
                            if exts.contains(&0) {
                                (
                                    true,
                                    Some(base),
                                    true,
                                    base == 0 && view_ext_static == Some(0),
                                )
                            } else {
                                let mut inj = true;
                                for pair in terms.iter().zip(&exts).collect::<Vec<_>>().windows(2) {
                                    let ((_, s0), &l0) = pair[0];
                                    let ((_, s1), _) = pair[1];
                                    if s0.checked_mul(l0).is_none_or(|span| span > *s1) {
                                        inj = false;
                                        break;
                                    }
                                }
                                let max_c = terms.iter().zip(&exts).try_fold(
                                    base,
                                    |acc, (&(_, stride), &len)| {
                                        acc.checked_add(stride.checked_mul(len - 1)?)
                                    },
                                );
                                let ib = max_c
                                    .zip(view_ext_static)
                                    .is_some_and(|(m, v)| m < v);
                                // Exact surjection: base == 0, contiguous packed strides,
                                // and total product equals view_ext.
                                let mut packed = base == 0 && inj;
                                let mut expected_stride = 1u64;
                                for (&(_, stride), &len) in terms.iter().zip(&exts) {
                                    if stride != expected_stride {
                                        packed = false;
                                        break;
                                    }
                                    match expected_stride.checked_mul(len) {
                                        Some(next) => expected_stride = next,
                                        None => {
                                            packed = false;
                                            break;
                                        }
                                    }
                                }
                                let surj = packed && view_ext_static == Some(expected_stride);
                                (inj, max_c, ib, surj)
                            }
                        } else if terms.len() == 1 && base == 0 && terms[0].1 == 1 {
                            let ax_sym = &domain.axes[terms[0].0].extent_sym;
                            let eq = oracle.sym_extent_equal(ax_sym, view_ext_sym);
                            let upper_ib = affine
                                .range
                                .zip(view_ext_static)
                                .is_some_and(|(r, v)| r.lo >= 0 && r.hi < i128::from(v));
                            (true, None, eq || upper_ib, eq)
                        } else {
                            // Partially symbolic mixed-radix (e.g. `s * 128 + col` with symbolic `S`).
                            let mut packed = base == 0 && terms[0].1 == 1;
                            let mut expected_stride = 1u64;
                            let mut prod_sym: Option<SymExpr> = None;
                            for (i, &(ax_idx, stride)) in terms.iter().enumerate() {
                                if stride != expected_stride {
                                    packed = false;
                                    break;
                                }
                                let ext_sym = &domain.axes[ax_idx].extent_sym;
                                prod_sym = Some(match prod_sym {
                                    None => ext_sym.clone(),
                                    Some(prev) => {
                                        SymExpr::Mul(Box::new(prev), Box::new(ext_sym.clone()))
                                            .simplify()
                                    }
                                });
                                if i + 1 < terms.len() {
                                    match oracle
                                        .static_sym_u64(ext_sym)
                                        .and_then(|l| expected_stride.checked_mul(l))
                                    {
                                        Some(next) => expected_stride = next,
                                        None => {
                                            packed = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            let surj = packed
                                && prod_sym.as_ref().is_some_and(|p| {
                                    oracle.sym_extent_equal(p, view_ext_sym)
                                });
                            let upper_ib = affine
                                .range
                                .zip(view_ext_static)
                                .is_some_and(|(r, v)| r.lo >= 0 && r.hi < i128::from(v));
                            let inj = terms.len() == 1 || packed;
                            (inj, None, surj || (inj && upper_ib), surj)
                        };
                    let affine_terms = terms
                        .into_iter()
                        .map(|(axis_index, s)| AffineTerm {
                            axis_index,
                            stride: Some(s as i64),
                        })
                        .collect();
                    return CoordRelation::Affine {
                        base,
                        terms: affine_terms,
                        injective,
                        max_coord,
                        in_bounds,
                        surjective,
                    };
                }
            }
        } else if affine.coeffs.len() == 1 && affine.coeffs[0].1 < 0 {
            // Reversed single-axis affine (e.g. `C - 1 - tap` in `causal_short_conv`).
            if let (Ok(base), Ok(stride), Some(range)) = (
                u64::try_from(affine.base),
                i64::try_from(affine.coeffs[0].1),
                affine.range,
            ) {
                let axis_index = affine.coeffs[0].0;
                let in_bounds = range.lo >= 0
                    && view_ext_static.is_some_and(|v| range.hi < i128::from(v));
                let ax_static = oracle.static_sym_u64(&domain.axes[axis_index].extent_sym);
                let surjective = in_bounds
                    && stride == -1
                    && range.lo == 0
                    && ax_static.is_some()
                    && ax_static == view_ext_static;
                let max_coord = u64::try_from(range.hi).ok();
                return CoordRelation::Affine {
                    base,
                    terms: vec![AffineTerm {
                        axis_index,
                        stride: Some(stride),
                    }],
                    injective: true,
                    max_coord,
                    in_bounds,
                    surjective,
                };
            }
        }
    }

    // 1b. Symbolic mixed-radix surjection (`s * H + col` where `H` is symbolic).
    if let Some(mixed) =
        try_symbolic_mixed_radix_coord(expr, view_ext_sym, domain, program, oracle)
    {
        return mixed;
    }

    // 2. Floor-divided bit-packed axis (`axis / divisor` or `axis >> shift`)
    //    and remainder coordinate (`axis % modulus` or power-of-two `axis & mask`).
    if let Some(fdiv) = try_floor_div_coord(expr, view_ext_static, domain, program, oracle, 0) {
        return fdiv;
    }
    if let Some(rem) = try_rem_coord(
        expr,
        view_ext_sym,
        view_ext_static,
        domain,
        program,
        oracle,
        0,
    ) {
        return rem;
    }

    // 3. Indirect value-dependent coordinate traced to an outer selector Load
    //    (either directly, or combined through pure integer arithmetic with
    //    domain axes / constants / other selector loads, e.g.
    //    `taped + local + tap` or `seg.start + local + tap - (C - 1)`).
    if let Some((root_val, selector)) =
        find_indirect_selector_root(expr, domain, program, oracle, 0)
    {
        return CoordRelation::Indirect { root_val, selector };
    }

    // 4. Bounded non-affine slice mentioning a single domain axis with a proven
    //    finite-width IntRange strictly within `[0, view_ext)` (e.g. `w + (c % I)`).
    let mut mentioned = HashSet::new();
    expr_mentioned_axes(expr, domain, &mut mentioned, 0);
    if mentioned.len() == 1 {
        let axis_index = *mentioned.iter().next().unwrap();
        if let (Some(range), Some(v)) = (
            eval_int_range_expr(expr, domain, program, oracle, 0),
            view_ext_static,
        ) {
            if range.lo >= 0 && range.hi < i128::from(v) {
                return CoordRelation::BoundedSlice {
                    axis_index,
                    in_bounds: true,
                };
            }
        }
    }

    CoordRelation::Unknown
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::lift::ComputationBuilder;
    use crate::{ControlScopeId, StorageAccess, TensorRole, WorkDomainId};

    struct MapOracle {
        consts: HashMap<ValId, u64>,
        uppers: HashMap<ValId, u64>,
        served: HashMap<ValId, u64>,
    }

    impl MapOracle {
        fn new() -> Self {
            Self {
                consts: HashMap::new(),
                uppers: HashMap::new(),
                served: HashMap::new(),
            }
        }
    }

    impl SymFactOracle for MapOracle {
        fn eval_sym_u64(&self, expr: &SymExpr) -> Option<u64> {
            match expr.simplify() {
                SymExpr::Const(c) => u64::try_from(c).ok(),
                SymExpr::Param(v) => self
                    .consts
                    .get(&v)
                    .copied()
                    .or_else(|| self.served.get(&v).copied()),
                SymExpr::Mul(a, b) => self.eval_sym_u64(&a)?.checked_mul(self.eval_sym_u64(&b)?),
                SymExpr::Add(a, b) => self.eval_sym_u64(&a)?.checked_add(self.eval_sym_u64(&b)?),
                _ => None,
            }
        }

        fn static_sym_u64(&self, expr: &SymExpr) -> Option<u64> {
            match expr.simplify() {
                SymExpr::Const(c) => u64::try_from(c).ok(),
                SymExpr::Param(v) => self.consts.get(&v).copied(),
                SymExpr::Mul(a, b) => {
                    self.static_sym_u64(&a)?.checked_mul(self.static_sym_u64(&b)?)
                }
                SymExpr::Add(a, b) => {
                    self.static_sym_u64(&a)?.checked_add(self.static_sym_u64(&b)?)
                }
                _ => None,
            }
        }

        fn known_val_u64(&self, val: ValId) -> Option<u64> {
            self.consts.get(&val).copied()
        }

        fn sym_equal(&self, lhs: &SymExpr, rhs: &SymExpr) -> bool {
            lhs.simplify() == rhs.simplify()
        }

        fn sym_upper_u64(&self, expr: &SymExpr) -> Option<u64> {
            match expr.simplify() {
                SymExpr::Const(c) => u64::try_from(c).ok(),
                SymExpr::Param(v) => self
                    .consts
                    .get(&v)
                    .copied()
                    .or_else(|| self.uppers.get(&v).copied()),
                SymExpr::Mul(a, b) => {
                    self.sym_upper_u64(&a)?.checked_mul(self.sym_upper_u64(&b)?)
                }
                SymExpr::Add(a, b) => {
                    self.sym_upper_u64(&a)?.checked_add(self.sym_upper_u64(&b)?)
                }
                _ => None,
            }
        }
    }

    fn build_single_tensor_program(extents: Vec<SymExpr>, dtype: DType) -> (Computation, TensorId) {
        let mut b = ComputationBuilder::new();
        let tid = b.add_physical_param(
            seismic_lang::registry::dense(dtype),
            extents,
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let body = b.new_block(WorkDomainId(0));
        let prog = b.build(body, RegionValue::Tuple(vec![]));
        (prog, tid)
    }

    fn axis_def(id: u32, ext: Option<u64>, upper: Option<u64>, sym: SymExpr) -> DomainAxis {
        DomainAxis {
            axis: AxisId(id),
            role: AxisRole::ParallelOuter,
            extent_sym: sym,
            extent: ext,
            upper,
        }
    }

    #[test]
    fn finite_width_rejects_unknown_upper_and_wrapping_arithmetic() {
        let (prog, tid) = build_single_tensor_program(vec![SymExpr::Param(ValId(0))], DType::F32);
        let oracle = StaticOracle;

        // Unknown upper bound: bare Axis(0) is allowed as exact identity,
        // but Cast or Add(Axis(0), 0) MUST fail closed.
        let domain_unknown = AccessDomain {
            axes: vec![axis_def(0, None, None, SymExpr::Param(ValId(0)))],
            scopes: vec![],
            guarded: false,
        };
        let rel_bare = analyze_access(
            &prog,
            &domain_unknown,
            &oracle,
            tid,
            &[PureExpr::Axis(AxisId(0))],
            AccessEffect::Read,
        )
        .unwrap();
        assert!(rel_bare.full_surjection_over(&domain_unknown, &[0]).is_some());

        let cast_expr = PureExpr::Cast {
            arg: Box::new(PureExpr::Axis(AxisId(0))),
            from: DType::I32,
            to: DType::U32,
        };
        let rel_cast = analyze_access(
            &prog,
            &domain_unknown,
            &oracle,
            tid,
            &[cast_expr],
            AccessEffect::Read,
        )
        .unwrap();
        assert!(matches!(rel_cast.coords[0], CoordRelation::Unknown));

        // Wrapping multiplication: 65536 * 65536 overflows I32 -> must reject.
        let (prog_big, tid_big) =
            build_single_tensor_program(vec![SymExpr::Const(65536 * 65536)], DType::F32);
        let domain_wrap = AccessDomain {
            axes: vec![
                axis_def(0, Some(65536), Some(65536), SymExpr::Const(65536)),
                axis_def(1, Some(65536), Some(65536), SymExpr::Const(65536)),
            ],
            scopes: vec![],
            guarded: false,
        };
        let wrap_idx = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Axis(AxisId(0))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(65536))),
                dtype: DType::I32,
            }),
            rhs: Box::new(PureExpr::Axis(AxisId(1))),
            dtype: DType::I32,
        };
        let rel_wrap = analyze_access(
            &prog_big,
            &domain_wrap,
            &oracle,
            tid_big,
            &[wrap_idx],
            AccessEffect::Read,
        )
        .unwrap();
        assert!(matches!(rel_wrap.coords[0], CoordRelation::Unknown));
    }

    #[test]
    fn singleton_const_zero_and_serving_point_separation() {
        // Static M=1, KV=1, W=128: Const(0) on singleton dims is surjective.
        let (prog, tid) = build_single_tensor_program(
            vec![SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(128)],
            DType::F32,
        );
        let domain = AccessDomain {
            axes: vec![axis_def(0, Some(128), Some(128), SymExpr::Const(128))],
            scopes: vec![],
            guarded: false,
        };
        let rel = analyze_access(
            &prog,
            &domain,
            &StaticOracle,
            tid,
            &[
                PureExpr::Const(ReferenceScalar::U32(0)),
                PureExpr::Const(ReferenceScalar::U32(0)),
                PureExpr::Axis(AxisId(0)),
            ],
            AccessEffect::Write,
        )
        .unwrap();
        assert_eq!(rel.full_surjection_over(&domain, &[0]), Some(vec![0]));
        assert_eq!(rel.distinct_elements(&domain), Ok(Some(128)));

        // Symbolic M served at 1 (NOT static 1): Const(0) MUST NOT be treated as singleton!
        let m_param = ValId(10);
        let (prog_sym, tid_sym) =
            build_single_tensor_program(vec![SymExpr::Param(m_param), SymExpr::Const(128)], DType::F32);
        let mut oracle = MapOracle::new();
        oracle.served.insert(m_param, 1);
        oracle.uppers.insert(m_param, 4096);
        let rel_sym = analyze_access(
            &prog_sym,
            &domain,
            &oracle,
            tid_sym,
            &[
                PureExpr::Const(ReferenceScalar::U32(0)),
                PureExpr::Axis(AxisId(0)),
            ],
            AccessEffect::Write,
        )
        .unwrap();
        assert!(rel_sym.full_surjection_over(&domain, &[0]).is_none());
    }

    #[test]
    fn multi_plane_affine_trailing_slice_and_bounded_modulo_slice() {
        // Multi-plane KV: coeffs[row, kv, grp * 2 + slot] with [4, 2, 16].
        let (prog, tid) = build_single_tensor_program(
            vec![SymExpr::Const(4), SymExpr::Const(2), SymExpr::Const(16)],
            DType::F32,
        );
        let domain = AccessDomain {
            axes: vec![
                axis_def(0, Some(4), Some(4), SymExpr::Const(4)),
                axis_def(1, Some(2), Some(2), SymExpr::Const(2)),
                axis_def(2, Some(8), Some(8), SymExpr::Const(8)),
                axis_def(3, Some(2), Some(2), SymExpr::Const(2)),
            ],
            scopes: vec![],
            guarded: false,
        };
        let trailing = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Axis(AxisId(2))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(2))),
                dtype: DType::U32,
            }),
            rhs: Box::new(PureExpr::Axis(AxisId(3))),
            dtype: DType::U32,
        };
        let rel = analyze_access(
            &prog,
            &domain,
            &StaticOracle,
            tid,
            &[
                PureExpr::Axis(AxisId(0)),
                PureExpr::Axis(AxisId(1)),
                trailing,
            ],
            AccessEffect::Write,
        )
        .unwrap();
        assert!(rel.is_affine_trailing_slice(&domain, &[0, 1], &[2, 3]));
        assert_eq!(rel.distinct_elements(&domain), Ok(Some(4 * 2 * 16)));

        // Bounded modulo slice: q[w + (c % I)] where w=128, I=16, view_ext=144 (valid) vs 128 (invalid!).
        let rem_stmt = (
            StmtId(1),
            Statement::DivRem {
                dst: ValId(1),
                is_rem: true,
                lhs: PureExpr::Axis(AxisId(0)),
                rhs: PureExpr::Const(ReferenceScalar::U32(16)),
                dtype: DType::U32,
            },
        );
        let stmts = [rem_stmt];
        let mod_domain = AccessDomain {
            axes: vec![axis_def(0, Some(128), Some(128), SymExpr::Const(128))],
            scopes: vec![LexicalScope {
                stmts: &stmts,
                active_axes: 1,
            }],
            guarded: false,
        };
        let mod_idx = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(128))),
            rhs: Box::new(PureExpr::Val(ValId(1))),
            dtype: DType::U32,
        };
        let (prog_ok, tid_ok) = build_single_tensor_program(vec![SymExpr::Const(144)], DType::F32);
        let rel_ok = analyze_access(
            &prog_ok,
            &mod_domain,
            &StaticOracle,
            tid_ok,
            &[mod_idx.clone()],
            AccessEffect::Read,
        )
        .unwrap();
        assert!(rel_ok.is_bounded_slice_over(&[0]));

        let (prog_oob, tid_oob) =
            build_single_tensor_program(vec![SymExpr::Const(128)], DType::F32);
        let rel_oob = analyze_access(
            &prog_oob,
            &mod_domain,
            &StaticOracle,
            tid_oob,
            &[mod_idx],
            AccessEffect::Read,
        )
        .unwrap();
        assert!(matches!(rel_oob.coords[0], CoordRelation::Unknown));
    }

    #[test]
    fn symbolic_mixed_radix_and_div_rem_bijection_and_broadcast_distinct_count() {
        // Symbolic mixed-radix `s * H + col` where `H` is symbolic with upper bound 4096.
        let h_val = ValId(20);
        let h_sym = SymExpr::Param(h_val);
        let sh_sym = SymExpr::Mul(Box::new(SymExpr::Const(4)), Box::new(h_sym.clone())).simplify();
        let (prog, tid) = build_single_tensor_program(vec![sh_sym], DType::F32);
        let mut oracle = MapOracle::new();
        oracle.uppers.insert(h_val, 4096);
        oracle.served.insert(h_val, 128);
        let domain = AccessDomain {
            axes: vec![
                axis_def(0, Some(4), Some(4), SymExpr::Const(4)),
                axis_def(1, Some(128), Some(4096), h_sym.clone()),
            ],
            scopes: vec![],
            guarded: false,
        };
        let mixed_idx = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Axis(AxisId(0))),
                rhs: Box::new(PureExpr::Val(h_val)),
                dtype: DType::U32,
            }),
            rhs: Box::new(PureExpr::Axis(AxisId(1))),
            dtype: DType::U32,
        };
        let rel = analyze_access(
            &prog,
            &domain,
            &oracle,
            tid,
            &[mixed_idx],
            AccessEffect::Write,
        )
        .unwrap();
        assert_eq!(rel.full_surjection_over(&domain, &[0, 1]), Some(vec![0, 1]));
        assert_eq!(rel.distinct_elements(&domain), Ok(Some(4 * 128)));

        // Bijective `(k / W, k % W)` on `[M=4, Q=8, W=64]` over `(row, k in 0..512)`.
        let (prog_dr, tid_dr) = build_single_tensor_program(
            vec![SymExpr::Const(4), SymExpr::Const(8), SymExpr::Const(64)],
            DType::F32,
        );
        let dr_stmts = [
            (
                StmtId(10),
                Statement::DivRem {
                    dst: ValId(10),
                    is_rem: false,
                    lhs: PureExpr::Axis(AxisId(1)),
                    rhs: PureExpr::Const(ReferenceScalar::U32(64)),
                    dtype: DType::U32,
                },
            ),
            (
                StmtId(11),
                Statement::DivRem {
                    dst: ValId(11),
                    is_rem: true,
                    lhs: PureExpr::Axis(AxisId(1)),
                    rhs: PureExpr::Const(ReferenceScalar::U32(64)),
                    dtype: DType::U32,
                },
            ),
        ];
        let dr_domain = AccessDomain {
            axes: vec![
                axis_def(0, Some(4), Some(4), SymExpr::Const(4)),
                axis_def(1, Some(512), Some(512), SymExpr::Const(512)),
            ],
            scopes: vec![LexicalScope {
                stmts: &dr_stmts,
                active_axes: 2,
            }],
            guarded: false,
        };
        let rel_dr = analyze_access(
            &prog_dr,
            &dr_domain,
            &StaticOracle,
            tid_dr,
            &[
                PureExpr::Axis(AxisId(0)),
                PureExpr::Val(ValId(10)),
                PureExpr::Val(ValId(11)),
            ],
            AccessEffect::Read,
        )
        .unwrap();
        assert_eq!(rel_dr.full_surjection_over(&dr_domain, &[0, 1]), Some(vec![0, 1]));
        assert_eq!(rel_dr.distinct_elements(&dr_domain), Ok(Some(4 * 512)));

        // Broadcast FloorDiv `inverse[row, k >> 6]` has distinct_elements < requested_events.
        let (prog_bc, tid_bc) =
            build_single_tensor_program(vec![SymExpr::Const(4), SymExpr::Const(8)], DType::F32);
        let shr_expr = PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs: Box::new(PureExpr::Axis(AxisId(1))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(6))),
            dtype: DType::U32,
        };
        let rel_bc = analyze_access(
            &prog_bc,
            &dr_domain,
            &StaticOracle,
            tid_bc,
            &[PureExpr::Axis(AxisId(0)), shr_expr],
            AccessEffect::Read,
        )
        .unwrap();
        assert!(rel_bc.is_broadcast_over(&[0, 1]));
        assert_eq!(dr_domain.requested_events(), Ok(4 * 512));
        assert_eq!(rel_bc.distinct_elements(&dr_domain), Ok(Some(4 * 8)));
    }

    #[test]
    fn sentinel_preserving_if_join_accepts_sound_and_rejects_mismatched_arms() {
        let mut b = ComputationBuilder::new();
        let sel_tid = b.add_physical_param(
            seismic_lang::registry::dense(DType::I32),
            vec![SymExpr::Const(4)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let tbl_tid = b.add_physical_param(
            seismic_lang::registry::dense(DType::F32),
            vec![SymExpr::Const(16), SymExpr::Const(32)],
            StorageAccess::DeviceRead,
            TensorRole::Input,
        );
        let empty_then = b.new_block(WorkDomainId(0));
        let empty_else = b.new_block(WorkDomainId(0));
        let body = b.new_block(WorkDomainId(0));
        let prog = b.build(body, RegionValue::Tuple(vec![]));

        let cond_present = PureExpr::Binary {
            op: PureBinaryOp::Ne,
            lhs: Box::new(PureExpr::Val(ValId(1))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(-1))),
            dtype: DType::Bool,
        };
        let load_sel = (
            StmtId(1),
            Statement::Load {
                scope: ControlScopeId(0),
                dst: ValId(1),
                tensor: sel_tid,
                indices: vec![PureExpr::Axis(AxisId(0))],
                dtype: DType::I32,
                component: None,
            },
        );
        let good_if = (
            StmtId(2),
            Statement::If {
                cond: cond_present.clone(),
                then_block: empty_then.clone(),
                else_block: empty_else.clone(),
                joins: vec![(
                    RegionParam::Scalar(ValId(2), DType::I32),
                    RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::I32),
                    RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(-1)), DType::I32),
                )],
            },
        );
        let good_stmts = [load_sel.clone(), good_if];
        let good_domain = AccessDomain {
            axes: vec![
                axis_def(0, Some(4), Some(4), SymExpr::Const(4)),
                axis_def(1, Some(32), Some(32), SymExpr::Const(32)),
            ],
            scopes: vec![LexicalScope {
                stmts: &good_stmts,
                active_axes: 1,
            }],
            guarded: true,
        };
        let guard_cond = PureExpr::Binary {
            op: PureBinaryOp::Ne,
            lhs: Box::new(PureExpr::Val(ValId(2))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(-1))),
            dtype: DType::Bool,
        };
        let witness = match_sentinel_guard(&guard_cond, &good_domain, &prog, &StaticOracle)
            .expect("sentinel-preserving If join must produce SentinelGuardWitness");
        assert!(witness.then_is_present);
        assert_eq!(witness.selector.tensor, sel_tid);
        assert_eq!(witness.selector.load_stmt_id, StmtId(1));

        let tbl_rel = analyze_access(
            &prog,
            &good_domain,
            &StaticOracle,
            tbl_tid,
            &[PureExpr::Val(ValId(2)), PureExpr::Axis(AxisId(1))],
            AccessEffect::Read,
        )
        .unwrap();
        assert!(tbl_rel.leading_indirect().is_some_and(|(_, s, _)| s.is_some()));

        // Unsound If join: else arm yields 0 (NOT absent sentinel) -> MUST fail closed!
        let bad_if = (
            StmtId(3),
            Statement::If {
                cond: cond_present,
                then_block: empty_then,
                else_block: empty_else,
                joins: vec![(
                    RegionParam::Scalar(ValId(2), DType::I32),
                    RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::I32),
                    RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
                )],
            },
        );
        let bad_stmts = [load_sel, bad_if];
        let bad_domain = AccessDomain {
            axes: vec![axis_def(0, Some(4), Some(4), SymExpr::Const(4))],
            scopes: vec![LexicalScope {
                stmts: &bad_stmts,
                active_axes: 1,
            }],
            guarded: true,
        };
        assert!(
            match_sentinel_guard(&guard_cond, &bad_domain, &prog, &StaticOracle).is_none(),
            "non-sentinel else arm must fail closed"
        );
    }
}
