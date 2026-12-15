//! Zero-allocation streaming [`AxisProjection`], Theorem M1f Inductive
//! Contextual Dominance, and structural [`ProjectionCache`].
//!
//! Enforces every M1f soundness rule by construction:
//! 1. **Zero-alloc streaming** over [`ParametricSplitFamily`] using
//!    [`PrecomputedLaunchContext`], [`PrecomputedLaunchContext::price_launch_direct`],
//!    and stack-local `[PhysicalCandidateSpec; 2]` scratch (ZERO per-`S` heap
//!    allocations!).
//! 2. **Inductive Contextual Dominance** — `A` subsumes `B` ONLY when:
//!    - `A.boundary == B.boundary`,
//!    - `A` transfers full completion support of `B`:
//!      - **Driver-certainty rule:** an unformed `A` NEVER eliminates a formed `B`
//!        (nor an unformed `B` of a different code family / formation geometry!),
//!      - **Coupled-refusal rule:** `A` participates in no [`CoupledRefusalKey`]
//!        or [`CouplingConstraint`] that does not equally forbid `B`,
//!    - `A` dominates `B` **pointwise** across the entire admissible joint
//!      uncertainty law (`Fast`, `Nominal`, `Slow`, all 13 `DeviceServiceLoad`
//!      coordinates, and exact piecewise-linear interior knots for `HingeCurve` —
//!      NEVER assuming equal endpoints imply interior dominance!),
//!    - **Acyclic strict tie-break** by [`CanonicalKey`], preserving compact
//!      [`TwinWitness`] provenance when full ties are requested,
//!    - **Challenger preservation:** an excluded incumbent component NEVER
//!      subsumes a non-incumbent challenger.
//! 3. **Structural [`ProjectionCache`]** keyed by ALL conclusion dependencies
//!    (`TemplateId`, `topology`, `group`, `EvidenceEpochKey`, `visibility_hash`,
//!    `ProjectionQueryMode`, `coupled_constraint_hash`) — NEVER `Arc::as_ptr`.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use seismic_operand::{
    CpuScalarOp, ExecutionPhysics, GpuPhysics, GpuUniversalScalarOp, MatrixElem, SampledRate,
};
use seismic_schedule::identity::{
    BoundaryContract, BoundExecutionKey, CodeFamilyKey, GroupExecutionKey, GroupStructuralKey,
};
use seismic_schedule::planner::{
    CandidateCostBreakdown, DeviceServiceLoad, EventDemand, FamilyLaunchInvariants,
    FormedKernelResources, GpuFma, MatrixMode, MissingServiceRates, PhysicalCandidateSpec,
    PrecomputedLaunchContext, ResidentCapacity, ResponsePoint, WorkgroupTraffic,
};
use seismic_schedule::planning::family::{LegalParamDomain, ParamBinding, RealizationFamily};
use sha2::{Digest, Sha256};

use crate::evidence::{EvidenceEnvironment, EvidenceEpochKey, EvidenceStore};
use crate::space::{FactoredSpace, ResidualAxisDomain};
use crate::template::{AxisFamily, OccurrenceBindings, TemplateId};

/// Number of service-load coordinates matching `DeviceServiceLoad`.
pub const SERVICE_COUNT: usize = 13;

/// Bitmask enabling all 13 [`DeviceServiceLoad`] service axes in
/// [`compare_projected_cost_masked`].
pub const ALL_SERVICE_AXES_MASK: u16 = (1u16 << SERVICE_COUNT) - 1;

/// Extract the exact 13 service-load components from [`DeviceServiceLoad`].
#[inline]
pub fn service_load_components(load: DeviceServiceLoad) -> [f64; SERVICE_COUNT] {
    let shared_us = if load.serialize_workgroup {
        load.smem_us
            + load
                .dram_us
                .max(load.l2_us)
                .max(load.working_set_us)
                .max(load.lsu_us)
    } else {
        0.0
    };
    [
        load.vector_fp32_us,
        load.scalar_us,
        load.matrix_fp_us,
        load.matrix_s8_us,
        load.dram_us,
        load.l2_us,
        load.working_set_us,
        load.smem_us,
        load.lsu_us,
        load.occupied_sm_us,
        shared_us,
        load.group_issue_us,
        load.fma_wave_us,
    ]
}

/// Optimistic lower-bound vector over `(span_us, services[13])`.
///
/// Used strictly to lower-bound a live [`crate::space::ResidualDomain`] or
/// accumulate continuation context (prefix + suffix) — NEVER injected as a
/// concrete feasible witness!
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowerBoundVector {
    pub span_us: f64,
    pub services: [f64; SERVICE_COUNT],
}

impl Default for LowerBoundVector {
    fn default() -> Self {
        Self::zero()
    }
}

impl LowerBoundVector {
    #[inline]
    pub const fn zero() -> Self {
        Self {
            span_us: 0.0,
            services: [0.0; SERVICE_COUNT],
        }
    }

    /// Construct a service-only `(compute_us, memory_us)` vector (matching
    /// resource-balance analysis where `compute = services[0]`, `memory = services[4]`).
    #[inline]
    pub fn from_compute_memory(compute_us: f64, memory_us: f64) -> Self {
        let mut services = [0.0; SERVICE_COUNT];
        services[0] = compute_us;
        services[4] = memory_us;
        Self {
            span_us: 0.0,
            services,
        }
    }

    #[inline]
    pub fn from_point(span_us: f64, load: DeviceServiceLoad) -> Self {
        Self {
            span_us,
            services: service_load_components(load),
        }
    }

    /// Mutually exclusive alternatives: component-wise minimum (valid lower
    /// bound over the union of two alternatives).
    #[inline]
    pub fn union(self, other: Self) -> Self {
        let mut services = [0.0; SERVICE_COUNT];
        for (dst, (&a, &b)) in services
            .iter_mut()
            .zip(self.services.iter().zip(other.services.iter()))
        {
            *dst = a.min(b);
        }
        Self {
            span_us: self.span_us.min(other.span_us),
            services,
        }
    }

    /// Disjoint parallel work: `span = max`, `services = sum`.
    #[inline]
    pub fn combine_parallel(self, other: Self) -> Self {
        let mut services = [0.0; SERVICE_COUNT];
        for (dst, (&a, &b)) in services
            .iter_mut()
            .zip(self.services.iter().zip(other.services.iter()))
        {
            *dst = a + b;
        }
        Self {
            span_us: self.span_us.max(other.span_us),
            services,
        }
    }

    /// Sequential dependent work: `span = sum`, `services = sum`.
    #[inline]
    pub fn combine_serial(self, other: Self) -> Self {
        let mut services = [0.0; SERVICE_COUNT];
        for (dst, (&a, &b)) in services
            .iter_mut()
            .zip(self.services.iter().zip(other.services.iter()))
        {
            *dst = a + b;
        }
        Self {
            span_us: self.span_us + other.span_us,
            services,
        }
    }

    /// Wall-time lower bound `max(span_us, max_i services[i])`.
    #[inline]
    pub fn wall_us(self) -> f64 {
        let max_svc = self.services.into_iter().fold(0.0, f64::max);
        self.span_us.max(max_svc)
    }
}

/// One additive piecewise-linear hinge term `max(floor, intercept + slope * x)`
/// over a shared world parameter `x in [x_min, x_max]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HingeTerm {
    pub floor: f64,
    pub intercept: f64,
    pub slope: f64,
}

impl HingeTerm {
    /// Pure affine term `intercept + slope * x`.
    #[inline]
    pub const fn affine(intercept: f64, slope: f64) -> Self {
        Self {
            floor: f64::NEG_INFINITY,
            intercept,
            slope,
        }
    }

    /// Hinge term `max(floor, intercept + slope * x)`.
    #[inline]
    pub const fn max_floor(floor: f64, intercept: f64, slope: f64) -> Self {
        Self {
            floor,
            intercept,
            slope,
        }
    }

    #[inline]
    pub fn eval(self, x: f64) -> f64 {
        self.floor.max(self.intercept + self.slope * x)
    }

    /// Internal breakpoint where `floor == intercept + slope * x`, if strictly
    /// inside `(x_min, x_max)`.
    #[inline]
    pub fn breakpoint_in(self, x_min: f64, x_max: f64) -> Option<f64> {
        if !self.floor.is_finite() || self.slope == 0.0 {
            return None;
        }
        let x = (self.floor - self.intercept) / self.slope;
        if x.is_finite() && x > x_min && x < x_max {
            Some(x)
        } else {
            None
        }
    }
}

/// Exact pointwise relation between two curves over `[x_min, x_max]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveRelation {
    /// `a(x) < b(x)` for EVERY `x in [x_min, x_max]`.
    StrictlyLess,
    /// `a(x) <= b(x)` for EVERY `x` and `<` at >= 1 point.
    WeaklyLess,
    /// `a(x) == b(x)` for EVERY `x in [x_min, x_max]`.
    Equal,
    /// `a(x) >= b(x)` for EVERY `x` and `>` at >= 1 point.
    WeaklyGreater,
    /// `a(x) > b(x)` for EVERY `x in [x_min, x_max]`.
    StrictlyGreater,
    /// Curves cross: `a(x1) < b(x1)` and `a(x2) > b(x2)` for some `x1, x2`.
    Incomparable,
}

/// Shared-world piecewise-linear uncertainty curve:
/// `T(x) = offset + sum_i max(floor_i, intercept_i + slope_i * x)` on `[x_min, x_max]`.
///
/// Exact piecewise-linear knot evaluation guarantees endpoint agreement NEVER
/// falsely eliminates an interior winner (e.g. `max(1, 2x)` vs `max(1, 1.5x + 0.5)`
/// on `[0, 1]`, or `max(1, a) + max(3, a)` vs `0.5 + 2*max(2, a)` on `[0, 4]`).
#[derive(Clone, Debug, PartialEq)]
pub struct HingeCurve {
    pub x_min: f64,
    pub x_max: f64,
    pub offset: f64,
    pub terms: Vec<HingeTerm>,
}

impl HingeCurve {
    pub fn new(x_min: f64, x_max: f64, offset: f64, terms: Vec<HingeTerm>) -> Self {
        assert!(
            x_min.is_finite() && x_max.is_finite() && x_min <= x_max,
            "HingeCurve requires finite x_min <= x_max"
        );
        Self {
            x_min,
            x_max,
            offset,
            terms,
        }
    }

    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        let mut sum = self.offset;
        for &t in &self.terms {
            sum += t.eval(x);
        }
        sum
    }

    /// Combine two curves serially (`a(x) + b(x)`) on the same shared parameter
    /// domain `[x_min, x_max]`.
    pub fn combine_same_domain(&self, other: &Self) -> Option<Self> {
        if self.x_min != other.x_min || self.x_max != other.x_max {
            return None;
        }
        let mut terms = Vec::with_capacity(self.terms.len() + other.terms.len());
        terms.extend_from_slice(&self.terms);
        terms.extend_from_slice(&other.terms);
        Some(Self {
            x_min: self.x_min,
            x_max: self.x_max,
            offset: self.offset + other.offset,
            terms,
        })
    }

    /// Combine two curves in parallel (`max(a(x), b(x))`) on the same shared
    /// parameter domain `[x_min, x_max]`.
    ///
    /// Because every `HingeCurve` is a sum of convex piecewise-linear hinges,
    /// its pointwise maximum with another `HingeCurve` on the same domain is
    /// also convex piecewise-linear and is reconstructed exactly across the
    /// union of knots and interior crossing points. Returns `None` if domains
    /// differ or numerical non-convexity occurs (falling back conservatively
    /// to the `[fast, slow]` envelope).
    pub fn combine_parallel_same_domain(&self, other: &Self) -> Option<Self> {
        if self.x_min != other.x_min || self.x_max != other.x_max {
            return None;
        }
        match self.compare_pointwise(other) {
            CurveRelation::StrictlyGreater
            | CurveRelation::WeaklyGreater
            | CurveRelation::Equal => return Some(self.clone()),
            CurveRelation::StrictlyLess | CurveRelation::WeaklyLess => {
                return Some(other.clone());
            }
            CurveRelation::Incomparable => {}
        }

        let base = self.knots(Some(other));
        let mut all_knots = base.clone();
        for w in base.windows(2) {
            let (x0, x1) = (w[0], w[1]);
            if x1 <= x0 {
                continue;
            }
            let d0 = self.eval(x0) - other.eval(x0);
            let d1 = self.eval(x1) - other.eval(x1);
            if (d0 < 0.0 && d1 > 0.0) || (d0 > 0.0 && d1 < 0.0) {
                let t = d0 / (d0 - d1);
                let x_cross = x0 + t * (x1 - x0);
                if x_cross.is_finite() && x_cross > x0 && x_cross < x1 {
                    all_knots.push(x_cross);
                }
            }
        }
        all_knots.sort_by(f64::total_cmp);
        all_knots.dedup();

        if all_knots.len() < 2 {
            let y = self.eval(self.x_min).max(other.eval(self.x_min));
            return y
                .is_finite()
                .then(|| Self::new(self.x_min, self.x_max, y, Vec::new()));
        }

        let ys: Vec<f64> = all_knots
            .iter()
            .map(|&x| self.eval(x).max(other.eval(x)))
            .collect();
        if ys.iter().any(|y| !y.is_finite()) {
            return None;
        }
        let mut slopes = Vec::with_capacity(all_knots.len() - 1);
        for i in 0..(all_knots.len() - 1) {
            let dx = all_knots[i + 1] - all_knots[i];
            if dx <= 0.0 {
                return None;
            }
            let s = (ys[i + 1] - ys[i]) / dx;
            if !s.is_finite() {
                return None;
            }
            slopes.push(s);
        }
        for w in slopes.windows(2) {
            if w[1] + 1e-12 < w[0] {
                return None;
            }
        }

        let s0 = slopes[0];
        let offset = ys[0] - s0 * all_knots[0];
        if !offset.is_finite() {
            return None;
        }
        let mut terms = Vec::with_capacity(slopes.len());
        if s0 != 0.0 {
            terms.push(HingeTerm::affine(0.0, s0));
        }
        for i in 1..slopes.len() {
            let ds = (slopes[i] - slopes[i - 1]).max(0.0);
            if ds > 1e-15 {
                terms.push(HingeTerm::max_floor(0.0, -ds * all_knots[i], ds));
            }
        }
        Some(Self::new(self.x_min, self.x_max, offset, terms))
    }

    /// Exact minimum and maximum value across `[x_min, x_max]`.
    pub fn min_max(&self) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for x in self.knots(None) {
            let v = self.eval(x);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }

    /// Exact pointwise comparison over the entire interval `[x_min, x_max]`.
    ///
    /// Because `self(x) - other(x)` is linear between consecutive knots in the
    /// finite knot union `K`, checking `self(x)` vs `other(x)` on `K` is
    /// mathematically necessary and sufficient for pointwise dominance across
    /// the entire continuum `[x_min, x_max]`.
    pub fn compare_pointwise(&self, other: &Self) -> CurveRelation {
        if self.x_min != other.x_min || self.x_max != other.x_max {
            let (a_lo, a_hi) = self.min_max();
            let (b_lo, b_hi) = other.min_max();
            return if a_hi < b_lo {
                CurveRelation::StrictlyLess
            } else if b_hi < a_lo {
                CurveRelation::StrictlyGreater
            } else {
                CurveRelation::Incomparable
            };
        }

        let knots = self.knots(Some(other));
        let mut any_lt = false;
        let mut any_gt = false;
        let mut any_eq = false;

        for x in knots {
            let a = self.eval(x);
            let b = other.eval(x);
            if a < b {
                any_lt = true;
            } else if a > b {
                any_gt = true;
            } else {
                any_eq = true;
            }
        }

        match (any_lt, any_gt, any_eq) {
            (true, false, false) => CurveRelation::StrictlyLess,
            (true, false, true) => CurveRelation::WeaklyLess,
            (false, false, _) => CurveRelation::Equal,
            (false, true, true) => CurveRelation::WeaklyGreater,
            (false, true, false) => CurveRelation::StrictlyGreater,
            (true, true, _) => CurveRelation::Incomparable,
        }
    }

    fn knots(&self, other: Option<&Self>) -> Vec<f64> {
        let cap = 2 + self.terms.len() + other.map_or(0, |o| o.terms.len());
        let mut ks = Vec::with_capacity(cap);
        ks.push(self.x_min);
        ks.push(self.x_max);
        for &t in &self.terms {
            if let Some(x) = t.breakpoint_in(self.x_min, self.x_max) {
                ks.push(x);
            }
        }
        if let Some(o) = other {
            for &t in &o.terms {
                if let Some(x) = t.breakpoint_in(self.x_min, self.x_max) {
                    ks.push(x);
                }
            }
        }
        ks.sort_by(f64::total_cmp);
        ks.dedup();
        ks
    }
}

/// Cost summary at one [`ResponsePoint`] (`Nominal`, `Fast`, or `Slow`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldPointCost {
    pub span_us: f64,
    pub service_load: DeviceServiceLoad,
    pub total_service_us: f64,
}

impl WorldPointCost {
    #[inline]
    pub fn from_breakdown(cost: &CandidateCostBreakdown) -> Self {
        Self {
            span_us: cost.predicted_critical_path_us,
            service_load: cost.service_load,
            total_service_us: cost.total_service_us,
        }
    }

    /// Combine two sequential launches (`partial -> merge`) inside one closed chain.
    #[inline]
    pub fn chain_serial(self, next: Self) -> Self {
        let mut service_load = self.service_load;
        service_load += next.service_load;
        Self {
            span_us: self.span_us + next.span_us,
            service_load,
            total_service_us: self.total_service_us + next.total_service_us,
        }
    }

    /// Combine two independent parallel launches/groups.
    #[inline]
    pub fn combine_parallel(self, other: Self) -> Self {
        let mut service_load = self.service_load;
        service_load += other.service_load;
        Self {
            span_us: self.span_us.max(other.span_us),
            service_load,
            total_service_us: self.total_service_us + other.total_service_us,
        }
    }

    #[inline]
    pub fn wall_us(self) -> f64 {
        self.span_us.max(self.service_load.bottleneck_us())
    }

    #[inline]
    pub fn lower_bound_vector(self) -> LowerBoundVector {
        LowerBoundVector::from_point(self.span_us, self.service_load)
    }
}

/// Fast deterministic zero-alloc FNV-1a 64-bit hasher for exact demand signatures.
#[derive(Clone, Copy)]
struct Fnv64(u64);

impl Fnv64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn write_f64(&mut self, v: f64) {
        self.write_u64(norm_f64_bits(v));
    }
}

impl Hasher for Fnv64 {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x0100_0000_01b3);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x0100_0000_01b3);
    }
}

#[inline]
fn norm_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
const fn mix128_pair(a: u128, b: u128, domain: u64) -> u128 {
    let lo = splitmix64((a as u64) ^ splitmix64((b as u64) ^ domain));
    let hi = splitmix64(((a >> 64) as u64) ^ splitmix64(((b >> 64) as u64) ^ domain.rotate_left(17)));
    ((hi as u128) << 64) | (lo as u128)
}

#[inline]
const fn mix128_commutative(a: u128, b: u128) -> u128 {
    let a_lo = splitmix64(a as u64);
    let a_hi = splitmix64((a >> 64) as u64);
    let b_lo = splitmix64(b as u64);
    let b_hi = splitmix64((b >> 64) as u64);
    let lo = a_lo.wrapping_add(b_lo);
    let hi = a_hi.wrapping_add(b_hi);
    ((hi as u128) << 64) | (lo as u128)
}

/// Rate-coupling identity for a service channel that may draw from zero, one,
/// or multiple calibrated hardware rates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ChannelRateKey {
    /// Zero demand on this channel across all admissible worlds.
    #[default]
    Zero,
    /// All demand scales linearly with ONE single calibrated rate (`rate_id`).
    /// For two choices sharing `SingleRate(id)`, `t(a; θ) <= t(b; θ)` for all
    /// `θ` iff `a.{fast, nominal, slow} <= b.{fast, nominal, slow}`.
    SingleRate(u64),
    /// Multi-rate or exact-profile demand: proves `t(a; θ) == t(b; θ)` for all
    /// `θ` ONLY when both choices carry the identical `ExactDemand(sig)` AND
    /// equal `(fast, nominal, slow)` timings. Inequality falls back to
    /// cross-world `a.slow <= b.fast`.
    ExactDemand(u64),
    /// Mixed / incompatible composition — always falls back to cross-world
    /// `a.slow <= b.fast`.
    Mixed,
}

impl ChannelRateKey {
    #[inline]
    pub const fn combine_additive(self, other: Self) -> Self {
        match (self, other) {
            (Self::Zero, x) | (x, Self::Zero) => x,
            (Self::SingleRate(a), Self::SingleRate(b)) if a == b => Self::SingleRate(a),
            _ => Self::Mixed,
        }
    }
}

const LAUNCH_FLAG_SERIALIZE_WORKGROUP: u8 = 1 << 0;
const LAUNCH_FLAG_UNRESOLVED_INCLUSIVE: u8 = 1 << 1;
const LAUNCH_FLAG_HAS_AMX: u8 = 1 << 2;
const LAUNCH_FLAG_AMORTIZED_LAUNCH: u8 = 1 << 3;

/// Per-launch exact demand summary for shared-world `span_us`, `occupied_sm_us`,
/// and `total_service_us` monotonicity proofs (stack-only `Copy`, zero heap allocs).
#[derive(Clone, Copy, Debug, PartialEq)]
struct SingleLaunchDemand {
    worker_eff: f64,
    vector_lane_eff: f64,
    resident: f64,
    vec_ops: f64,
    mfp_ops: f64,
    ms8_ops: f64,
    scalar_ops: f64,
    link_us: f64,
    wg_barrier_demand: f64,
    sg_barrier_demand: f64,
    dram_bytes: u64,
    l2_bytes: u64,
    working_set_bytes: u64,
    smem_bytes: u64,
    lsu_bytes: u64,
    grid_ctas: u64,
    fma_sig: u64,
    ws_curve_key: Option<u64>,
    scalar_key: ChannelRateKey,
    matrix_fp_key: ChannelRateKey,
    matrix_s8_key: ChannelRateKey,
    exact_sig: u128,
    inc_sum_slow_us: f64,
    group_issue_fast_us: f64,
    launch_count: u32,
    flags: u8,
}

#[inline]
fn linear_dur_le(wa: f64, eff_a: f64, wb: f64, eff_b: f64) -> bool {
    if wa == 0.0 {
        return true;
    }
    if wa > wb {
        return false;
    }
    if eff_a >= eff_b {
        return true;
    }
    wa / eff_a <= wb / eff_b
}

#[inline]
fn linear_dur_lt(wa: f64, eff_a: f64, wb: f64, eff_b: f64) -> bool {
    if wb == 0.0 {
        return false;
    }
    if wa == 0.0 {
        return true;
    }
    wa < wb && (wa / eff_a) < (wb / eff_b)
}

impl SingleLaunchDemand {
    #[inline]
    const fn serialize_workgroup(&self) -> bool {
        (self.flags & LAUNCH_FLAG_SERIALIZE_WORKGROUP) != 0
    }

    #[inline]
    const fn unresolved_inclusive_memory(&self) -> bool {
        (self.flags & LAUNCH_FLAG_UNRESOLVED_INCLUSIVE) != 0
    }

    #[inline]
    const fn has_amx(&self) -> bool {
        (self.flags & LAUNCH_FLAG_HAS_AMX) != 0
    }

    #[inline]
    const fn amortized_launch(&self) -> bool {
        (self.flags & LAUNCH_FLAG_AMORTIZED_LAUNCH) != 0
    }

    /// Returns `true` iff EVERY duration channel entering `span_us` and
    /// `total_service_us` of `self` is provably `<=` that of `other` in
    /// EVERY admissible world `θ ∈ Θ` on the same `DevicePhysics`.
    fn dominates_all_duration_channels(&self, other: &Self) -> bool {
        if self.exact_sig == other.exact_sig {
            return true;
        }
        if (self.serialize_workgroup() && !other.serialize_workgroup())
            || (self.unresolved_inclusive_memory() && !other.unresolved_inclusive_memory())
            || (self.has_amx() && !other.has_amx())
        {
            return false;
        }
        if self.has_amx()
            && !linear_dur_le(
                self.grid_ctas as f64,
                self.worker_eff,
                other.grid_ctas as f64,
                other.worker_eff,
            )
        {
            return false;
        }
        if self.launch_count > other.launch_count
            || self.link_us > other.link_us
            || self.wg_barrier_demand > other.wg_barrier_demand
            || self.sg_barrier_demand > other.sg_barrier_demand
            || self.grid_ctas > other.grid_ctas
        {
            return false;
        }
        if self.fma_sig != 0 && self.fma_sig != other.fma_sig {
            return false;
        }

        let vec_eff_a = self.worker_eff * self.vector_lane_eff;
        let vec_eff_b = other.worker_eff * other.vector_lane_eff;
        if !linear_dur_le(self.vec_ops, vec_eff_a, other.vec_ops, vec_eff_b)
            || !linear_dur_le(
                self.dram_bytes as f64,
                self.worker_eff,
                other.dram_bytes as f64,
                other.worker_eff,
            )
            || !linear_dur_le(
                self.l2_bytes as f64,
                self.worker_eff,
                other.l2_bytes as f64,
                other.worker_eff,
            )
            || !linear_dur_le(
                self.smem_bytes as f64,
                self.worker_eff,
                other.smem_bytes as f64,
                other.worker_eff,
            )
            || !linear_dur_le(
                self.lsu_bytes as f64,
                self.worker_eff,
                other.lsu_bytes as f64,
                other.worker_eff,
            )
        {
            return false;
        }

        // Working-set operational curve: NO same-bracket shortcut!
        // Shared-world dominance holds ONLY when `self.working_set_bytes == 0`,
        // or exact identical curve query (`ws_curve_key` & `working_set_bytes`)
        // with `self.worker_eff >= other.worker_eff`.
        if self.working_set_bytes > 0 {
            let exact_same_ws = self.ws_curve_key.is_some()
                && self.ws_curve_key == other.ws_curve_key
                && self.working_set_bytes == other.working_set_bytes
                && self.worker_eff >= other.worker_eff;
            if !exact_same_ws {
                return false;
            }
        }

        let channel_dur_le =
            |ka: ChannelRateKey, wa: f64, kb: ChannelRateKey, wb: f64| -> bool {
                match (ka, kb) {
                    (ChannelRateKey::Zero, _) => true,
                    (ChannelRateKey::SingleRate(ra), ChannelRateKey::SingleRate(rb))
                        if ra == rb =>
                    {
                        linear_dur_le(wa, self.worker_eff, wb, other.worker_eff)
                    }
                    (ChannelRateKey::ExactDemand(sa), ChannelRateKey::ExactDemand(sb))
                        if sa == sb =>
                    {
                        self.worker_eff >= other.worker_eff
                    }
                    _ => false,
                }
            };
        channel_dur_le(
            self.scalar_key,
            self.scalar_ops,
            other.scalar_key,
            other.scalar_ops,
        ) && channel_dur_le(
            self.matrix_fp_key,
            self.mfp_ops,
            other.matrix_fp_key,
            other.mfp_ops,
        ) && channel_dur_le(
            self.matrix_s8_key,
            self.ms8_ops,
            other.matrix_s8_key,
            other.ms8_ops,
        )
    }

    /// Returns `true` iff `self` is STRICTLY `<` `other` on `span_us` in EVERY
    /// admissible world `θ ∈ Θ` (proving no corner world can tie the `max(...)`
    /// inside `span_us`). Precondition: `self.dominates_all_duration_channels(other)`.
    fn strictly_dominates_span_in_all_worlds(&self, other: &Self) -> bool {
        if self.exact_sig == other.exact_sig {
            return false;
        }
        // If every active (non-zero) channel of `self` is strictly `<` the same
        // channel of `other` in every world, then whichever term wins `max(...)`
        // in `self` is strictly less than `other`'s corresponding term, and
        // `launch_count` / `barrier` are `<=` (with strict `<` on launch/barrier
        // if all inner terms are zero).
        let vec_eff_a = self.worker_eff * self.vector_lane_eff;
        let vec_eff_b = other.worker_eff * other.vector_lane_eff;
        let non_zero_strict = (self.vec_ops == 0.0
            || linear_dur_lt(self.vec_ops, vec_eff_a, other.vec_ops, vec_eff_b))
            && (self.dram_bytes == 0
                || linear_dur_lt(
                    self.dram_bytes as f64,
                    self.worker_eff,
                    other.dram_bytes as f64,
                    other.worker_eff,
                ))
            && (self.l2_bytes == 0
                || linear_dur_lt(
                    self.l2_bytes as f64,
                    self.worker_eff,
                    other.l2_bytes as f64,
                    other.worker_eff,
                ))
            && (self.smem_bytes == 0
                || linear_dur_lt(
                    self.smem_bytes as f64,
                    self.worker_eff,
                    other.smem_bytes as f64,
                    other.worker_eff,
                ))
            && (self.lsu_bytes == 0
                || linear_dur_lt(
                    self.lsu_bytes as f64,
                    self.worker_eff,
                    other.lsu_bytes as f64,
                    other.worker_eff,
                ))
            && (self.working_set_bytes == 0)
            && (self.grid_ctas == 0 || self.grid_ctas < other.grid_ctas)
            && (self.fma_sig == 0)
            && (self.link_us == 0.0 || self.link_us < other.link_us)
            && (matches!(self.scalar_key, ChannelRateKey::Zero)
                || (matches!((self.scalar_key, other.scalar_key), (ChannelRateKey::SingleRate(a), ChannelRateKey::SingleRate(b)) if a == b)
                    && linear_dur_lt(
                        self.scalar_ops,
                        self.worker_eff,
                        other.scalar_ops,
                        other.worker_eff,
                    )))
            && (matches!(self.matrix_fp_key, ChannelRateKey::Zero)
                || (matches!((self.matrix_fp_key, other.matrix_fp_key), (ChannelRateKey::SingleRate(a), ChannelRateKey::SingleRate(b)) if a == b)
                    && linear_dur_lt(
                        self.mfp_ops,
                        self.worker_eff,
                        other.mfp_ops,
                        other.worker_eff,
                    )))
            && (matches!(self.matrix_s8_key, ChannelRateKey::Zero)
                || (matches!((self.matrix_s8_key, other.matrix_s8_key), (ChannelRateKey::SingleRate(a), ChannelRateKey::SingleRate(b)) if a == b)
                    && linear_dur_lt(
                        self.ms8_ops,
                        self.worker_eff,
                        other.ms8_ops,
                        other.worker_eff,
                    )));
        let amx_strict = !self.has_amx()
            || linear_dur_lt(
                self.grid_ctas as f64,
                self.worker_eff,
                other.grid_ctas as f64,
                other.worker_eff,
            );
        let any_self_inner = self.vec_ops > 0.0
            || self.dram_bytes > 0
            || self.l2_bytes > 0
            || self.smem_bytes > 0
            || self.lsu_bytes > 0
            || self.working_set_bytes > 0
            || self.grid_ctas > 0
            || self.fma_sig != 0
            || self.link_us > 0.0
            || self.has_amx()
            || !matches!(self.scalar_key, ChannelRateKey::Zero)
            || !matches!(self.matrix_fp_key, ChannelRateKey::Zero)
            || !matches!(self.matrix_s8_key, ChannelRateKey::Zero);
        let launch_strict = self.launch_count < other.launch_count
            && !self.amortized_launch()
            && !other.amortized_launch();
        let barrier_strict = self.wg_barrier_demand < other.wg_barrier_demand
            || self.sg_barrier_demand < other.sg_barrier_demand;
        barrier_strict
            || (non_zero_strict
                && amx_strict
                && (launch_strict
                    || (any_self_inner && !self.unresolved_inclusive_memory())))
    }

    /// Returns `true` iff `serial_service_us(self; θ) < serial_service_us(other; θ)`
    /// strictly in EVERY admissible world `θ ∈ Θ`.
    /// Precondition: `self.dominates_all_duration_channels(other)`.
    fn strictly_dominates_total_service_in_all_worlds(&self, other: &Self) -> bool {
        if self.exact_sig == other.exact_sig {
            return false;
        }
        // Unconditionally additive outer terms of `serial_service_us`:
        // `link_us` and `barrier_us` (single-rate positive).
        if self.link_us < other.link_us
            || self.wg_barrier_demand < other.wg_barrier_demand
            || self.sg_barrier_demand < other.sg_barrier_demand
        {
            return true;
        }
        // `launch_us` enters `max(launch_us, pure_inclusive_us)`: if neither
        // has inclusive terms (`!unresolved_inclusive_memory`) and launch is not
        // amortized (so `r_launch(θ) > 0` even at Fast), fewer launches strictly
        // reduces `serial_service_us` in every world.
        if !self.unresolved_inclusive_memory()
            && !other.unresolved_inclusive_memory()
            && !self.amortized_launch()
            && !other.amortized_launch()
            && self.launch_count < other.launch_count
        {
            return true;
        }
        // `max(incremental_sum, issue.incremental_us)`:
        // (a) If `self.grid_ctas < other.grid_ctas && self.fma_sig == 0` (so
        //     `issue(self; θ) < issue(other; θ)` strictly in every world `θ`),
        //     AND `self`'s Slow upper bound on `incremental_sum` is strictly
        //     below `other`'s Fast lower bound on `group_issue_us`, then in
        //     EVERY world `θ`:
        //       max(inc(self; θ), issue(self; θ)) < issue(other; θ)
        //         <= max(inc(other; θ), issue(other; θ)).
        // (b) Otherwise, if at least one additive incremental duration strictly
        //     improves alongside `grid_ctas`, BOTH branches of `max(...)` strictly improve.
        if self.grid_ctas < other.grid_ctas && self.fma_sig == 0 {
            if !self.has_amx() && self.inc_sum_slow_us < other.group_issue_fast_us {
                return true;
            }
            let vec_eff_a = self.worker_eff * self.vector_lane_eff;
            let vec_eff_b = other.worker_eff * other.vector_lane_eff;
            let any_inc_strict = linear_dur_lt(self.vec_ops, vec_eff_a, other.vec_ops, vec_eff_b)
                || linear_dur_lt(
                    self.dram_bytes as f64,
                    self.worker_eff,
                    other.dram_bytes as f64,
                    other.worker_eff,
                )
                || linear_dur_lt(
                    self.l2_bytes as f64,
                    self.worker_eff,
                    other.l2_bytes as f64,
                    other.worker_eff,
                )
                || linear_dur_lt(
                    self.smem_bytes as f64,
                    self.worker_eff,
                    other.smem_bytes as f64,
                    other.worker_eff,
                )
                || linear_dur_lt(
                    self.lsu_bytes as f64,
                    self.worker_eff,
                    other.lsu_bytes as f64,
                    other.worker_eff,
                )
                || (matches!((self.matrix_fp_key, other.matrix_fp_key), (ChannelRateKey::SingleRate(a), ChannelRateKey::SingleRate(b)) if a == b)
                    && linear_dur_lt(self.mfp_ops, self.worker_eff, other.mfp_ops, other.worker_eff))
                || (matches!((self.matrix_s8_key, other.matrix_s8_key), (ChannelRateKey::SingleRate(a), ChannelRateKey::SingleRate(b)) if a == b)
                    && linear_dur_lt(self.ms8_ops, self.worker_eff, other.ms8_ops, other.worker_eff))
                || (matches!((self.scalar_key, other.scalar_key), (ChannelRateKey::SingleRate(a), ChannelRateKey::SingleRate(b)) if a == b)
                    && linear_dur_lt(
                        self.scalar_ops,
                        self.worker_eff,
                        other.scalar_ops,
                        other.worker_eff,
                    ));
            if any_inc_strict {
                return true;
            }
        }
        false
    }
}

/// Span/occupancy composition provenance tracked inside [`SharedWorldDemand`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum SpanProvenance {
    Single(SingleLaunchDemand),
    SerialPair([SingleLaunchDemand; 2]),
    Composed,
}

impl SpanProvenance {
    #[inline]
    fn dominates_span(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single(a), Self::Single(b)) => a.dominates_all_duration_channels(b),
            (Self::SerialPair([a0, a1]), Self::SerialPair([b0, b1])) => {
                a0.dominates_all_duration_channels(b0) && a1.dominates_all_duration_channels(b1)
            }
            _ => false,
        }
    }

    #[inline]
    fn strictly_dominates_span_in_all_worlds(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single(a), Self::Single(b)) => a.strictly_dominates_span_in_all_worlds(b),
            (Self::SerialPair([a0, a1]), Self::SerialPair([b0, b1])) => {
                a0.strictly_dominates_span_in_all_worlds(b0)
                    || a1.strictly_dominates_span_in_all_worlds(b1)
            }
            _ => false,
        }
    }

    #[inline]
    fn dominates_occupied_sm(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single(a), Self::Single(b)) => {
                a.resident <= b.resident && a.dominates_all_duration_channels(b)
            }
            (Self::SerialPair([a0, a1]), Self::SerialPair([b0, b1])) => {
                a0.resident <= b0.resident
                    && a1.resident <= b1.resident
                    && a0.dominates_all_duration_channels(b0)
                    && a1.dominates_all_duration_channels(b1)
            }
            _ => false,
        }
    }

    #[inline]
    fn strictly_dominates_total_service_in_all_worlds(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single(a), Self::Single(b)) => {
                a.strictly_dominates_total_service_in_all_worlds(b)
            }
            (Self::SerialPair([a0, a1]), Self::SerialPair([b0, b1])) => {
                a0.strictly_dominates_total_service_in_all_worlds(b0)
                    || a1.strictly_dominates_total_service_in_all_worlds(b1)
            }
            _ => false,
        }
    }
}

/// Compact, zero-heap-allocation shared-world rate-coupling metadata attached to
/// hardware-priced [`ProjectedCost`]s by [`HardwareLaunchPricer`].
///
/// Enables 100% sound shared-world pointwise dominance across calibrated
/// `[Fast, Nominal, Slow]` rate intervals without heuristics, while preserving
/// fail-closed cross-world envelope fallbacks wherever rate channels are mixed
/// or incomparable (e.g. distinct working-set curve footprints or multi-rate
/// scalar/matrix profiles).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedWorldDemand {
    /// Exact operational working-set curve query key (`Some(0)` when zero
    /// working-set demand, `Some(hash)` when all working-set queries share one
    /// exact `(window, possible, traffic)` query, `None` when incompatible).
    /// NEVER keys by bracket index (operational curves allow transition-location
    /// uncertainty inside a bracket).
    pub ws_curve_key: Option<u64>,
    /// Rate-coupling key for `scalar_us`.
    pub scalar_key: ChannelRateKey,
    /// Rate-coupling key for `matrix_fp_us`.
    pub matrix_fp_key: ChannelRateKey,
    /// Rate-coupling key for `matrix_s8_us`.
    pub matrix_s8_key: ChannelRateKey,
    /// True when any `MissingServiceRates` bit is unquantified/opaque (or a
    /// `u64` byte addition overflowed), forbidding exact-tie dedup across
    /// distinct `(code_family, param)` choices.
    pub has_opaque_missing: bool,
    /// Commutative 128-bit multiset signature over exact working-set curve
    /// queries across composed launches (`0` when no operational working-set).
    ws_multiset_sig: u128,
    /// Rate-coupling key for `occupied_sm_us` when a single incremental rate
    /// governs the launch.
    occ_rate_key: ChannelRateKey,
    /// Commutative 128-bit multiset signature of `occupied_sm_us`-contributing
    /// launches.
    occ_exact_sig: u128,
    /// Exact 128-bit provenance signature for `span_us` (preserved through
    /// `combine_parallel` whenever the other branch is strictly hidden!).
    span_exact_sig: u128,
    /// Complete 128-bit physical demand signature (priced + quantified unpriced).
    exact_demand_sig: u128,
    /// Recorded `(fast.span_us, nominal.span_us, slow.span_us)` at construction /
    /// composition time. Guards against external span mutation (e.g. causal DAG
    /// edge updates in `step_bridge.rs` or `optimize.rs`).
    recorded_span: (f64, f64, f64),
    /// Per-launch span/occupancy provenance for single launches and 2-launch
    /// serial chains (`ParametricSplitFamily`).
    span: SpanProvenance,
    /// True iff `span` accounts for EVERY launch in this cost (true for a
    /// single launch or a 2-launch serial chain; `false` after `combine_parallel`
    /// where a hidden branch still adds to `occupied_sm_us` and `total_service_us`).
    span_covers_all_launches: bool,
}

impl SharedWorldDemand {
    /// Build exact shared-world metadata from one hardware launch priced by
    /// [`PrecomputedLaunchContext`]. Zero heap allocations.
    fn from_launch(
        ctx: &PrecomputedLaunchContext<'_>,
        inv: &FamilyLaunchInvariants,
        spec: &PhysicalCandidateSpec,
        cn: &CandidateCostBreakdown,
        cf: &CandidateCostBreakdown,
        cs: &CandidateCostBreakdown,
    ) -> Self {
        let physics = ctx.physics();
        let grid_ctas = spec.grid_ctas();
        let (waves, worker_eff, resident) = match inv.capacity {
            ResidentCapacity::AwaitingDriver {
                max_ctas_per_sm: ctas_per_sm,
            }
            | ResidentCapacity::PerUnit { ctas_per_sm, .. } => {
                let concurrent = u64::from(ctx.num_sms) * u64::from(ctas_per_sm);
                let waves = grid_ctas.div_ceil(concurrent) as f64;
                let busiest = grid_ctas.div_ceil(u64::from(ctx.num_sms)) as f64;
                let slots = busiest * f64::from(ctx.num_sms);
                (
                    waves,
                    grid_ctas as f64 / slots,
                    (grid_ctas as f64 / concurrent as f64).min(1.0),
                )
            }
            ResidentCapacity::CompilerManaged => {
                let slots = if ctx.cpu_packet.is_some() {
                    grid_ctas.div_ceil(u64::from(ctx.num_sms)) as f64 * f64::from(ctx.num_sms)
                } else {
                    grid_ctas as f64
                };
                let utilization = (grid_ctas as f64 / slots).min(1.0);
                (1.0, utilization, utilization)
            }
        };

        let tree = scalar_tree_demand(
            spec.instruction_demand.cta_folds,
            spec.block_threads,
            spec.subgroup_width,
        );
        let vec_ops = spec.compute.vector_fp32_ops() + tree.map_or(0.0, |t| t.combines as f64);
        let smem_bytes: u64 = match tree {
            Some(t) => {
                let non_tree = match spec.workgroup_traffic {
                    Some(WorkgroupTraffic::StagedPerCta(b)) => {
                        let tot = b.saturating_mul(grid_ctas);
                        Some((tot, tot))
                    }
                    Some(WorkgroupTraffic::Launch {
                        read_bytes,
                        write_bytes,
                    }) => Some((read_bytes, write_bytes)),
                    None if inv.smem_bytes == 0 => Some((0, 0)),
                    None => None,
                };
                non_tree
                    .and_then(|(r, w)| r.checked_add(t.reads)?.checked_add(w.checked_add(t.writes)?))
                    .unwrap_or(0)
            }
            None => 0,
        };
        let lsu_bytes = spec
            .instruction_demand
            .global_load_sector_bytes
            .count()
            .unwrap_or(0);
        let wg_bar = inv
            .residency
            .map_or(spec.dynamic_barriers_per_cta, |r| {
                r.emission.workgroup_demand(spec.dynamic_barriers_per_cta)
            });
        let sg_bar = inv
            .residency
            .map_or(spec.instruction_demand.subgroup_barriers, |r| {
                r.emission
                    .subgroup_demand(spec.instruction_demand.subgroup_barriers)
            });
        let wg_barrier_demand = waves * wg_bar.count().unwrap_or(0) as f64;
        let sg_barrier_demand = waves * sg_bar.count().unwrap_or(0) as f64;

        // Exact working-set operational curve query key (NO bracket shortcut!).
        let possible = spec.instruction_demand.possible_reuse_bytes;
        let known = spec.repeated_read_bytes;
        let operational = !physics.memory().is_attributed() || known != 0 || possible != 0;
        let working_set_bytes = cn.service_load.working_set_bytes;
        let curve_inclusive = operational
            && physics
                .memory()
                .curve()
                .observations()
                .first()
                .is_some_and(|obs| obs.includes_dispatch());
        let (ws_curve_key, ws_multiset_sig) = if !operational || working_set_bytes == 0 {
            (Some(0u64), 0u128)
        } else {
            let footprint = spec.global_bytes.saturating_add(spec.l2_bytes);
            let window = if footprint == 0 {
                working_set_bytes
            } else {
                footprint
            };
            let mut h1 = Fnv64::new(0x5753_4b45_595f_7631);
            let mut h2 = Fnv64::new(0x7773_6b65_795f_7632);
            for h in [&mut h1, &mut h2] {
                h.write_u64(window);
                h.write_u64(possible);
                h.write_u64(working_set_bytes);
                h.write_u8(u8::from(curve_inclusive));
            }
            let k = h1.finish();
            let k = if k == 0 { 1 } else { k };
            let sig = (u128::from(h2.finish()) << 64) | u128::from(k);
            (Some(k), sig)
        };

        // Matrix FP and Matrix S8 rate keys (exact single-atom vs exact multi-atom).
        let mut fp_count = 0u32;
        let mut fp_slot = 0u64;
        let mut fp_ops = 0.0f64;
        let mut fp_all_default = true;
        let mut fp_amx = false;
        let mut fp_inc = false;
        let mut fp_h = Fnv64::new(0x4d41_545f_4650_3031);

        let mut s8_count = 0u32;
        let mut s8_slot = 0u64;
        let mut s8_ops = 0.0f64;
        let mut s8_all_default = true;
        let mut s8_amx = false;
        let mut s8_inc = false;
        let mut s8_h = Fnv64::new(0x4d41_545f_5338_3031);

        let edges = &physics.spec().capabilities().execution_mode_edges;
        for &(atom, ops) in spec.compute.matrix_atoms() {
            if let Some(matrix) = physics.resolve_matrix(atom.index()) {
                let slot = matrix.capability_index() as u64;
                let is_s8 = matrix.atom().acc == MatrixElem::S32;
                let is_amx = matrix.atom().amx_input(edges).is_some();
                let is_default = matches!(atom.mode(), MatrixMode::Default);
                let is_inc = matrix.ops_per_ns().includes_dispatch();
                if is_s8 {
                    s8_count += 1;
                    s8_slot = slot;
                    s8_ops += ops;
                    s8_all_default &= is_default;
                    s8_amx |= is_amx;
                    s8_inc |= is_inc;
                    s8_h.write_u64(slot);
                    atom.mode().hash(&mut s8_h);
                    s8_h.write_f64(ops);
                } else {
                    fp_count += 1;
                    fp_slot = slot;
                    fp_ops += ops;
                    fp_all_default &= is_default;
                    fp_amx |= is_amx;
                    fp_inc |= is_inc;
                    fp_h.write_u64(slot);
                    atom.mode().hash(&mut fp_h);
                    fp_h.write_f64(ops);
                }
            } else {
                fp_count = fp_count.saturating_add(2);
                fp_all_default = false;
                fp_h.write_usize(atom.index());
                atom.mode().hash(&mut fp_h);
                fp_h.write_f64(ops);
            }
        }
        if fp_amx {
            fp_h.write_u64(grid_ctas);
        }
        if s8_amx {
            s8_h.write_u64(grid_ctas);
        }
        let matrix_fp_key = if fp_count == 0 && !fp_amx {
            ChannelRateKey::Zero
        } else if fp_count == 1 && !fp_amx && fp_all_default {
            ChannelRateKey::SingleRate(fp_slot)
        } else {
            ChannelRateKey::ExactDemand(fp_h.finish())
        };
        let matrix_s8_key = if s8_count == 0 && !s8_amx {
            ChannelRateKey::Zero
        } else if s8_count == 1 && !s8_amx && s8_all_default {
            ChannelRateKey::SingleRate(s8_slot)
        } else {
            ChannelRateKey::ExactDemand(s8_h.finish())
        };
        let has_amx = fp_amx || s8_amx;

        // Scalar rate key: verify single-rate exact match (ensures hidden `q8`
        // work contributed 0.0 before promoting to `SingleRate`).
        let (scalar_key, scalar_ops) = classify_scalar_channel(
            physics,
            spec,
            cn.service_load.scalar_us,
            cf.service_load.scalar_us,
            cs.service_load.scalar_us,
        );

        let fma_sig = if spec.instruction_demand.gpu_fma == GpuFma::default() {
            0
        } else {
            let mut h = Fnv64::new(0x464d_415f_7369_6731);
            spec.instruction_demand.gpu_fma.hash(&mut h);
            let v = h.finish();
            if v == 0 { 1 } else { v }
        };

        let mut flags = 0u8;
        if cs.service_load.serialize_workgroup || cn.service_load.serialize_workgroup {
            flags |= LAUNCH_FLAG_SERIALIZE_WORKGROUP;
        }
        if cn.service_load.unresolved_inclusive_memory
            || cs.service_load.unresolved_inclusive_memory
        {
            flags |= LAUNCH_FLAG_UNRESOLVED_INCLUSIVE;
        }
        if has_amx {
            flags |= LAUNCH_FLAG_HAS_AMX;
        }
        if cn.service_load.amortized_launch || cs.service_load.amortized_launch {
            flags |= LAUNCH_FLAG_AMORTIZED_LAUNCH;
        }

        let mut missing_union = cn.service_load.missing;
        missing_union |= cf.service_load.missing;
        missing_union |= cs.service_load.missing;
        let has_opaque_missing = missing_has_opaque_flag(missing_union)
            || !spec.instruction_demand.unresolved.is_empty()
            || matches!(inv.capacity, ResidentCapacity::AwaitingDriver { .. });

        // Complete 128-bit exact physical demand signature (priced + quantified unpriced).
        let exact_sig = hash_launch_exact_demand(
            inv,
            spec,
            cn,
            cs,
            missing_union,
            waves,
            worker_eff,
            resident,
            vec_ops,
            smem_bytes,
            lsu_bytes,
            wg_barrier_demand,
            sg_barrier_demand,
            ws_curve_key,
            fma_sig,
        );

        // Check if `occupied_sm_us` is governed by ONE single-rate incremental channel.
        let occ_rate_key = classify_occ_rate_key(
            physics,
            cn,
            cf,
            cs,
            vec_ops,
            matrix_fp_key,
            fp_inc,
            matrix_s8_key,
            s8_inc,
            scalar_key,
            smem_bytes,
            lsu_bytes,
            working_set_bytes,
            curve_inclusive,
            grid_ctas,
            fma_sig,
            has_amx,
            exact_sig as u64,
        );
        let occ_exact_sig = if cs.service_load.occupied_sm_us == 0.0
            && cn.service_load.occupied_sm_us == 0.0
            && cf.service_load.occupied_sm_us == 0.0
        {
            0
        } else {
            exact_sig
        };

        let inc_sum_slow_us = cs.service_load.vector_fp32_us
            + cs.service_load.scalar_us
            + cs.service_load.matrix_fp_us
            + cs.service_load.matrix_s8_us
            + cs.service_load.dram_us
            + cs.service_load.l2_us
            + cs.service_load.working_set_us
            + cs.service_load.smem_us
            + cs.service_load.lsu_us;
        let single = SingleLaunchDemand {
            worker_eff,
            vector_lane_eff: inv.vector_lane_efficiency,
            resident,
            vec_ops,
            mfp_ops: fp_ops,
            ms8_ops: s8_ops,
            scalar_ops,
            link_us: spec.link_us,
            wg_barrier_demand,
            sg_barrier_demand,
            dram_bytes: cn.service_load.dram_bytes,
            l2_bytes: cn.service_load.l2_bytes,
            working_set_bytes,
            smem_bytes,
            lsu_bytes,
            grid_ctas,
            fma_sig,
            ws_curve_key,
            scalar_key,
            matrix_fp_key,
            matrix_s8_key,
            exact_sig,
            inc_sum_slow_us,
            group_issue_fast_us: cf.service_load.group_issue_us,
            launch_count: spec.launch_count.max(1),
            flags,
        };

        Self {
            ws_curve_key,
            scalar_key,
            matrix_fp_key,
            matrix_s8_key,
            has_opaque_missing,
            ws_multiset_sig,
            occ_rate_key,
            occ_exact_sig,
            span_exact_sig: exact_sig,
            exact_demand_sig: exact_sig,
            recorded_span: (
                cf.predicted_critical_path_us,
                cn.predicted_critical_path_us,
                cs.predicted_critical_path_us,
            ),
            span: SpanProvenance::Single(single),
            span_covers_all_launches: true,
        }
    }

    /// Combine two sequential dependent launches/groups (`self -> other`).
    #[allow(clippy::too_many_arguments)]
    fn combine_serial(
        self,
        other: Self,
        a_nom: &WorldPointCost,
        a_fast: &WorldPointCost,
        a_slow: &WorldPointCost,
        b_nom: &WorldPointCost,
        b_fast: &WorldPointCost,
        b_slow: &WorldPointCost,
    ) -> Self {
        let overflow = service_bytes_add_overflow(&a_nom.service_load, &b_nom.service_load)
            || service_bytes_add_overflow(&a_fast.service_load, &b_fast.service_load)
            || service_bytes_add_overflow(&a_slow.service_load, &b_slow.service_load);
        let ws_curve_key = combine_ws_curve_key(self.ws_curve_key, other.ws_curve_key);
        let ws_multiset_sig = combine_multiset_sig(self.ws_multiset_sig, other.ws_multiset_sig);
        let occ_exact_sig = combine_multiset_sig(self.occ_exact_sig, other.occ_exact_sig);

        let a_span_valid =
            self.recorded_span == (a_fast.span_us, a_nom.span_us, a_slow.span_us);
        let b_span_valid =
            other.recorded_span == (b_fast.span_us, b_nom.span_us, b_slow.span_us);

        let (span, span_exact_sig) = if !a_span_valid || !b_span_valid {
            (SpanProvenance::Composed, 0)
        } else if a_slow.span_us == 0.0 && a_nom.span_us == 0.0 && a_fast.span_us == 0.0 {
            (other.span, other.span_exact_sig)
        } else if b_slow.span_us == 0.0 && b_nom.span_us == 0.0 && b_fast.span_us == 0.0 {
            (self.span, self.span_exact_sig)
        } else {
            let s = match (self.span, other.span) {
                (SpanProvenance::Single(la), SpanProvenance::Single(lb)) => {
                    SpanProvenance::SerialPair([la, lb])
                }
                _ => SpanProvenance::Composed,
            };
            let sig = if self.span_exact_sig != 0 && other.span_exact_sig != 0 {
                mix128_pair(self.span_exact_sig, other.span_exact_sig, 0x5345_525f_5350_414e)
            } else {
                0
            };
            (s, sig)
        };

        let exact_demand_sig = if self.exact_demand_sig != 0 && other.exact_demand_sig != 0 {
            mix128_pair(
                self.exact_demand_sig,
                other.exact_demand_sig,
                0x5345_525f_4445_4d41,
            )
        } else {
            0
        };

        let span_covers_all_launches = matches!(
            span,
            SpanProvenance::Single(_) | SpanProvenance::SerialPair(_)
        ) && self.span_covers_all_launches
            && other.span_covers_all_launches;

        Self {
            ws_curve_key,
            scalar_key: self.scalar_key.combine_additive(other.scalar_key),
            matrix_fp_key: self.matrix_fp_key.combine_additive(other.matrix_fp_key),
            matrix_s8_key: self.matrix_s8_key.combine_additive(other.matrix_s8_key),
            has_opaque_missing: self.has_opaque_missing || other.has_opaque_missing || overflow,
            ws_multiset_sig,
            occ_rate_key: self.occ_rate_key.combine_additive(other.occ_rate_key),
            occ_exact_sig,
            span_exact_sig,
            exact_demand_sig,
            recorded_span: (
                a_fast.span_us + b_fast.span_us,
                a_nom.span_us + b_nom.span_us,
                a_slow.span_us + b_slow.span_us,
            ),
            span,
            span_covers_all_launches,
        }
    }

    /// Combine two independent parallel launches/groups (`self || other`).
    #[allow(clippy::too_many_arguments)]
    fn combine_parallel(
        self,
        other: Self,
        a_nom: &WorldPointCost,
        a_fast: &WorldPointCost,
        a_slow: &WorldPointCost,
        b_nom: &WorldPointCost,
        b_fast: &WorldPointCost,
        b_slow: &WorldPointCost,
    ) -> Self {
        let overflow = service_bytes_add_overflow(&a_nom.service_load, &b_nom.service_load)
            || service_bytes_add_overflow(&a_fast.service_load, &b_fast.service_load)
            || service_bytes_add_overflow(&a_slow.service_load, &b_slow.service_load);
        let ws_curve_key = combine_ws_curve_key(self.ws_curve_key, other.ws_curve_key);
        let ws_multiset_sig = combine_multiset_sig(self.ws_multiset_sig, other.ws_multiset_sig);
        let occ_exact_sig = combine_multiset_sig(self.occ_exact_sig, other.occ_exact_sig);

        let a_span_valid =
            self.recorded_span == (a_fast.span_us, a_nom.span_us, a_slow.span_us);
        let b_span_valid =
            other.recorded_span == (b_fast.span_us, b_nom.span_us, b_slow.span_us);

        // Exact span provenance under `max(a.span(θ), b.span(θ))`:
        // If one branch is strictly hidden in EVERY world (`b.slow <= a.fast`),
        // `max(a, b) == a` identically, preserving `a`'s exact span provenance!
        let (span, span_exact_sig) = if !a_span_valid || !b_span_valid {
            (SpanProvenance::Composed, 0)
        } else if b_slow.span_us <= a_fast.span_us {
            (self.span, self.span_exact_sig)
        } else if a_slow.span_us <= b_fast.span_us {
            (other.span, other.span_exact_sig)
        } else if self.span_exact_sig != 0
            && self.span_exact_sig == other.span_exact_sig
            && a_fast.span_us == b_fast.span_us
            && a_nom.span_us == b_nom.span_us
            && a_slow.span_us == b_slow.span_us
        {
            (self.span, self.span_exact_sig)
        } else {
            let sig = if self.span_exact_sig != 0 && other.span_exact_sig != 0 {
                mix128_commutative(self.span_exact_sig, other.span_exact_sig)
            } else {
                0
            };
            (SpanProvenance::Composed, sig)
        };

        let exact_demand_sig = if self.exact_demand_sig != 0 && other.exact_demand_sig != 0 {
            mix128_commutative(self.exact_demand_sig, other.exact_demand_sig)
        } else {
            0
        };

        Self {
            ws_curve_key,
            scalar_key: self.scalar_key.combine_additive(other.scalar_key),
            matrix_fp_key: self.matrix_fp_key.combine_additive(other.matrix_fp_key),
            matrix_s8_key: self.matrix_s8_key.combine_additive(other.matrix_s8_key),
            has_opaque_missing: self.has_opaque_missing || other.has_opaque_missing || overflow,
            ws_multiset_sig,
            occ_rate_key: self.occ_rate_key.combine_additive(other.occ_rate_key),
            occ_exact_sig,
            span_exact_sig,
            exact_demand_sig,
            recorded_span: (
                a_fast.span_us.max(b_fast.span_us),
                a_nom.span_us.max(b_nom.span_us),
                a_slow.span_us.max(b_slow.span_us),
            ),
            span,
            // Parallel composition sums `occupied_sm_us` and `total_service_us`
            // from BOTH branches even when one branch's span is hidden!
            span_covers_all_launches: false,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ScalarTreeDemand {
    combines: u64,
    reads: u64,
    writes: u64,
}

#[inline]
fn scalar_tree_demand(folds: u64, threads: u32, subgroup: u32) -> Option<ScalarTreeDemand> {
    if folds == 0 {
        return Some(ScalarTreeDemand::default());
    }
    let width = threads.min(subgroup);
    if !width.is_power_of_two() || threads % width != 0 {
        return None;
    }
    let groups = u64::from(threads / width);
    let lanes = u64::from(threads);
    let writes = if groups > 1 {
        folds.checked_mul(groups)?.checked_mul(4)?
    } else {
        0
    };
    let combines = folds
        .checked_mul(lanes)?
        .checked_mul(u64::from(width.ilog2()) + groups)?;
    Some(ScalarTreeDemand {
        combines,
        reads: writes.checked_mul(lanes)?,
        writes,
    })
}

#[inline]
fn combine_ws_curve_key(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(0), x) | (x, Some(0)) => x,
        (Some(x), Some(y)) if x == y => Some(x),
        _ => None,
    }
}

#[inline]
const fn combine_multiset_sig(a: u128, b: u128) -> u128 {
    match (a, b) {
        (0, x) | (x, 0) => x,
        (x, y) => mix128_commutative(x, y),
    }
}

#[inline]
fn service_bytes_add_overflow(a: &DeviceServiceLoad, b: &DeviceServiceLoad) -> bool {
    a.working_set_bytes.checked_add(b.working_set_bytes).is_none()
        || a.unresolved_repeat_bytes
            .checked_add(b.unresolved_repeat_bytes)
            .is_none()
        || a.residency_cut_dram_bytes
            .checked_add(b.residency_cut_dram_bytes)
            .is_none()
        || a.dram_bytes.checked_add(b.dram_bytes).is_none()
        || a.l2_bytes.checked_add(b.l2_bytes).is_none()
}

/// Fail-closed check: returns `true` if `m` contains ANY flag whose exact
/// unpriced work is NOT completely quantified in [`SharedWorldDemand`].
#[inline]
fn missing_has_opaque_flag(m: MissingServiceRates) -> bool {
    if m.is_empty() {
        return false;
    }
    let mut quantified_only = MissingServiceRates::default();
    for flag in [
        MissingServiceRates::MATRIX_IDENTITY,
        MissingServiceRates::TRANSFER,
        MissingServiceRates::UNSUPPORTED,
        MissingServiceRates::CACHE_REUSE,
        MissingServiceRates::LOCAL_TRAFFIC,
        MissingServiceRates::SMT,
    ] {
        if m.contains(flag) {
            quantified_only |= flag;
        }
    }
    quantified_only != m
}

fn gpu_scalar_samples_lookup(gpu: &GpuPhysics, op: CpuScalarOp) -> Option<SampledRate> {
    use CpuScalarOp::*;
    let rates = gpu.scalar();
    match op {
        StrictDivF32 => Some(rates.universal(GpuUniversalScalarOp::StrictDivF32)),
        StrictSqrtF32 => Some(rates.universal(GpuUniversalScalarOp::StrictSqrtF32)),
        StrictNegF32 => Some(rates.universal(GpuUniversalScalarOp::StrictNegF32)),
        StrictExpF32 => Some(rates.universal(GpuUniversalScalarOp::StrictExpF32)),
        StrictMaxF32 => Some(rates.universal(GpuUniversalScalarOp::StrictMaxF32)),
        StrictTanhF32 => Some(rates.universal(GpuUniversalScalarOp::StrictTanhF32)),
        StrictUpperF32 => Some(rates.universal(GpuUniversalScalarOp::StrictUpperF32)),
        StrictLowerF32 => Some(rates.universal(GpuUniversalScalarOp::StrictLowerF32)),
        F16Roundtrip => Some(rates.universal(GpuUniversalScalarOp::F16Roundtrip)),
        Bf16Roundtrip => Some(rates.universal(GpuUniversalScalarOp::Bf16Roundtrip)),
        I32ToF32 => Some(rates.universal(GpuUniversalScalarOp::I32ToF32)),
        RhtSign => Some(rates.universal(GpuUniversalScalarOp::RhtSign)),
        RsqrtF32 => Some(rates.universal(GpuUniversalScalarOp::RsqrtF32)),
        DivF32 => Some(rates.universal(GpuUniversalScalarOp::DivF32)),
        Exp2F32 => Some(rates.universal(GpuUniversalScalarOp::Exp2F32)),
        BitOrU32 => Some(rates.universal(GpuUniversalScalarOp::BitOrU32)),
        CmpSelectF32 => Some(rates.universal(GpuUniversalScalarOp::CmpSelectF32)),
        CmpSelectI32 => Some(rates.universal(GpuUniversalScalarOp::CmpSelectI32)),
        F16ToF32 => rates.f16_storage().map(|r| r.f16_to_f32()),
        F32ToF16 => rates.f16_storage().map(|r| r.f32_to_f16()),
        Bf16ToF32 => rates.bf16_widen().map(|r| r.rate()),
        F32ToBf16 => rates.bf16_narrow().map(|r| r.rate()),
        DivI32 | RemI32 => None,
    }
}

fn classify_scalar_channel(
    physics: &seismic_operand::DevicePhysics,
    spec: &PhysicalCandidateSpec,
    nom_us: f64,
    fast_us: f64,
    slow_us: f64,
) -> (ChannelRateKey, f64) {
    if nom_us == 0.0 && fast_us == 0.0 && slow_us == 0.0 {
        return (ChannelRateKey::Zero, 0.0);
    }
    let arith = &spec.instruction_demand.arithmetic;
    let mut active_count = 0u32;
    let mut sole: Option<(CpuScalarOp, u32, u64)> = None;
    let mut any_unresolved = false;
    for (op, active_lanes, count) in arith.iter() {
        match count {
            EventDemand::Inapplicable | EventDemand::Exact(0) => {}
            EventDemand::Exact(n) => {
                active_count += 1;
                sole = Some((op, active_lanes, n));
            }
            EventDemand::Conditional(_) | EventDemand::IfDeviceLocal(_) | EventDemand::Unresolved => {
                any_unresolved = true;
            }
        }
    }
    if active_count == 1 && !any_unresolved {
        if let Some((op, active_lanes, n)) = sole {
            let (samples_opt, rate_id) = match physics.execution() {
                ExecutionPhysics::Gpu(gpu) => (
                    gpu_scalar_samples_lookup(gpu, op),
                    (1u64 << 32) | (op.ordinal() as u64),
                ),
                ExecutionPhysics::Cpu(cpu) => {
                    let safe_lanes = arith.packet_axis_slot().is_some()
                        || active_lanes == spec.block_threads
                        || active_lanes == 1;
                    if safe_lanes {
                        (
                            cpu.packet(active_lanes).map(|row| row.rate(op)),
                            (2u64 << 32) | ((active_lanes as u64) << 8) | (op.ordinal() as u64),
                        )
                    } else {
                        (None, 0)
                    }
                }
            };
            if let Some(samples) = samples_opt {
                // Exact 3-point check guarantees private `q8` work contributed 0.0!
                let exp_fast = n as f64 / (samples.hi() * 1000.0);
                let exp_nom = n as f64 / (samples.nominal() * 1000.0);
                let exp_slow = n as f64 / (samples.lo() * 1000.0);
                if fast_us == exp_fast && nom_us == exp_nom && slow_us == exp_slow {
                    return (ChannelRateKey::SingleRate(rate_id), n as f64);
                }
            }
        }
    }
    let mut h = Fnv64::new(0x5343_414c_4152_3031);
    arith.hash(&mut h);
    h.write_u32(spec.block_threads);
    (ChannelRateKey::ExactDemand(h.finish()), 0.0)
}

#[allow(clippy::too_many_arguments)]
fn classify_occ_rate_key(
    physics: &seismic_operand::DevicePhysics,
    cn: &CandidateCostBreakdown,
    cf: &CandidateCostBreakdown,
    cs: &CandidateCostBreakdown,
    vec_ops: f64,
    matrix_fp_key: ChannelRateKey,
    fp_inc: bool,
    matrix_s8_key: ChannelRateKey,
    s8_inc: bool,
    scalar_key: ChannelRateKey,
    smem_bytes: u64,
    lsu_bytes: u64,
    working_set_bytes: u64,
    curve_inclusive: bool,
    grid_ctas: u64,
    fma_sig: u64,
    has_amx: bool,
    exact_sig_lo: u64,
) -> ChannelRateKey {
    if cs.service_load.occupied_sm_us == 0.0
        && cn.service_load.occupied_sm_us == 0.0
        && cf.service_load.occupied_sm_us == 0.0
    {
        return ChannelRateKey::Zero;
    }
    if cs.barrier_us != 0.0
        || cs.service_load.serialize_workgroup
        || has_amx
        || fma_sig != 0
        || (working_set_bytes > 0 && !curve_inclusive)
    {
        return ChannelRateKey::ExactDemand(exact_sig_lo);
    }

    let mut active = 0u32;
    let mut sole_rate = 0u64;
    let mut multi = false;

    if vec_ops > 0.0 && !physics.vector_f32_samples().includes_dispatch() {
        active += 1;
        sole_rate = 0x1001;
    }
    match matrix_fp_key {
        ChannelRateKey::Zero => {}
        ChannelRateKey::SingleRate(id) if !fp_inc => {
            active += 1;
            sole_rate = 0x2000_0000 | id;
        }
        _ => multi = true,
    }
    match matrix_s8_key {
        ChannelRateKey::Zero => {}
        ChannelRateKey::SingleRate(id) if !s8_inc => {
            active += 1;
            sole_rate = 0x3000_0000 | id;
        }
        _ => multi = true,
    }
    if !matches!(scalar_key, ChannelRateKey::Zero) {
        multi = true;
    }
    if cn.service_load.dram_bytes > 0
        && physics
            .memory()
            .dram_read()
            .is_some_and(|r| !r.includes_dispatch())
    {
        active += 1;
        sole_rate = 0x1002;
    }
    if cn.service_load.l2_bytes > 0
        && physics
            .memory()
            .l2_read()
            .is_some_and(|r| !r.includes_dispatch())
    {
        active += 1;
        sole_rate = 0x1003;
    }
    if smem_bytes > 0 {
        if let ExecutionPhysics::Gpu(gpu) = physics.execution() {
            if !gpu.workgroup().bytes_per_ns.includes_dispatch() {
                active += 1;
                sole_rate = 0x1004;
            }
        }
    }
    if lsu_bytes > 0 && !physics.load_store_samples().includes_dispatch() {
        active += 1;
        sole_rate = 0x1005;
    }
    if grid_ctas > 0 {
        if let ExecutionPhysics::Gpu(gpu) = physics.execution() {
            if !gpu.workgroup().groups_per_ns.includes_dispatch() {
                active += 1;
                sole_rate = 0x1006;
            }
        }
    }

    if !multi && active == 1 {
        ChannelRateKey::SingleRate(sole_rate)
    } else {
        ChannelRateKey::ExactDemand(exact_sig_lo)
    }
}

#[allow(clippy::too_many_arguments)]
fn hash_launch_exact_demand(
    inv: &FamilyLaunchInvariants,
    spec: &PhysicalCandidateSpec,
    cn: &CandidateCostBreakdown,
    cs: &CandidateCostBreakdown,
    missing_union: MissingServiceRates,
    waves: f64,
    worker_eff: f64,
    resident: f64,
    vec_ops: f64,
    smem_bytes: u64,
    lsu_bytes: u64,
    wg_barrier_demand: f64,
    sg_barrier_demand: f64,
    ws_curve_key: Option<u64>,
    fma_sig: u64,
) -> u128 {
    let mut h1 = Fnv64::new(0xcbf2_9ce4_8422_2325);
    let mut h2 = Fnv64::new(0x8422_2325_cbf2_9ce4);
    for h in [&mut h1, &mut h2] {
        h.write_u32(spec.block_threads);
        h.write_u32(spec.subgroup_width);
        h.write_u64(spec.grid_ctas());
        h.write_u32(inv.smem_bytes);
        h.write_u32(inv.effective_regs);
        h.write_f64(waves);
        h.write_f64(worker_eff);
        h.write_f64(inv.vector_lane_efficiency);
        h.write_f64(resident);
        h.write_f64(vec_ops);
        h.write_f64(spec.compute.unpriced_residual_ops());
        for &(atom, ops) in spec.compute.matrix_atoms() {
            h.write_usize(atom.index());
            atom.mode().hash(h);
            h.write_f64(ops);
        }
        spec.instruction_demand.arithmetic.hash(h);
        h.write_u64(fma_sig);
        h.write_u64(spec.instruction_demand.cta_folds);
        h.write_f64(spec.link_us);
        h.write_u64(spec.global_bytes);
        h.write_u64(spec.l2_bytes);
        h.write_u64(spec.repeated_read_bytes);
        h.write_u64(spec.instruction_demand.possible_reuse_bytes);
        h.write_u64(cn.service_load.dram_bytes);
        h.write_u64(cn.service_load.l2_bytes);
        h.write_u64(cn.service_load.working_set_bytes);
        h.write_u64(cn.service_load.unresolved_repeat_bytes);
        h.write_u64(cn.service_load.residency_cut_dram_bytes);
        h.write_u64(smem_bytes);
        h.write_u64(lsu_bytes);
        h.write_f64(wg_barrier_demand);
        h.write_f64(sg_barrier_demand);
        h.write_u32(spec.launch_count.max(1));
        h.write_u64(ws_curve_key.unwrap_or(u64::MAX));
        h.write_u64(inv.residency.map_or(0, |r| r.local_bytes_per_thread));
        missing_union.hash(h);
        h.write_u8(u8::from(cn.service_load.unresolved_inclusive_memory));
        h.write_u8(u8::from(cs.service_load.serialize_workgroup));
        h.write_u8(u8::from(cn.service_load.extrapolated_working_set));
        h.write_u8(u8::from(cn.service_load.varies));
        h.write_u8(u8::from(cn.service_load.amortized_launch));
    }
    let sig = (u128::from(h2.finish()) << 64) | u128::from(h1.finish());
    if sig == 0 { 1 } else { sig }
}

/// Complete projected cost response for one concrete `(family_idx, param)` choice.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProjectedCost {
    pub nominal: WorldPointCost,
    pub fast: WorldPointCost,
    pub slow: WorldPointCost,
    pub materialized_bytes: u64,
    pub launch_count: u32,
    /// Optional shared-world piecewise-linear uncertainty curve (e.g. dispatch
    /// hinge `T(a)` or history curve `T(h)`). When present, pointwise dominance
    /// checks EVERY knot of the curve rather than endpoints alone.
    pub hinge: Option<HingeCurve>,
    /// Optional compact shared-world rate-coupling metadata populated by
    /// [`HardwareLaunchPricer`]. `None` for synthetic test pricers.
    pub shared_world: Option<SharedWorldDemand>,
}

impl ProjectedCost {
    /// Deterministic exact cost from a single `wall_us` (no uncertainty).
    pub fn exact_scalar(wall_us: f64, materialized_bytes: u64, launch_count: u32) -> Self {
        let pt = WorldPointCost {
            span_us: wall_us,
            service_load: DeviceServiceLoad::default(),
            total_service_us: wall_us,
        };
        Self {
            nominal: pt,
            fast: pt,
            slow: pt,
            materialized_bytes,
            launch_count,
            hinge: None,
            shared_world: None,
        }
    }

    /// Deterministic cost with explicit `(compute_us, memory_us)` service loads.
    pub fn exact_compute_memory(
        compute_us: f64,
        memory_us: f64,
        materialized_bytes: u64,
        launch_count: u32,
    ) -> Self {
        let load = DeviceServiceLoad {
            vector_fp32_us: compute_us,
            dram_us: memory_us,
            ..Default::default()
        };
        let pt = WorldPointCost {
            span_us: 0.0,
            service_load: load,
            total_service_us: compute_us + memory_us,
        };
        Self {
            nominal: pt,
            fast: pt,
            slow: pt,
            materialized_bytes,
            launch_count,
            hinge: None,
            shared_world: None,
        }
    }

    /// Cost governed by an exact shared-world piecewise-linear [`HingeCurve`].
    pub fn from_hinge(curve: HingeCurve, materialized_bytes: u64, launch_count: u32) -> Self {
        let (lo, hi) = curve.min_max();
        let mid = curve.eval(0.5 * (curve.x_min + curve.x_max));
        let make_pt = |v: f64| WorldPointCost {
            span_us: v,
            service_load: DeviceServiceLoad::default(),
            total_service_us: v,
        };
        Self {
            nominal: make_pt(mid),
            fast: make_pt(lo),
            slow: make_pt(hi),
            materialized_bytes,
            launch_count,
            hinge: Some(curve),
            shared_world: None,
        }
    }

    /// Deterministic 64-bit hash of the exact demand identity of this cost
    /// (used for exact-tie deduplication even when `varies == true` or
    /// quantified `missing` flags are non-empty). Zero heap allocations.
    pub fn demand_signature(&self) -> u64 {
        let mut h = Fnv64::new(0x4445_4d5f_5349_4731);
        if let Some(sw) = self.shared_world {
            h.write_u8(1);
            h.write_u64(sw.exact_demand_sig as u64);
            h.write_u64((sw.exact_demand_sig >> 64) as u64);
            h.write_u8(u8::from(sw.has_opaque_missing));
            let span_valid =
                sw.recorded_span == (self.fast.span_us, self.nominal.span_us, self.slow.span_us);
            h.write_u8(u8::from(span_valid));
        } else {
            h.write_u8(0);
        }
        self.missing().hash(&mut h);
        h.write_u64(self.materialized_bytes);
        h.write_u32(self.launch_count);
        for pt in [&self.fast, &self.nominal, &self.slow] {
            h.write_f64(pt.span_us);
            h.write_f64(pt.total_service_us);
            for c in service_load_components(pt.service_load) {
                h.write_f64(c);
            }
            let l = pt.service_load;
            h.write_u64(l.dram_bytes);
            h.write_u64(l.l2_bytes);
            h.write_u64(l.working_set_bytes);
            h.write_u64(l.unresolved_repeat_bytes);
            h.write_u64(l.residency_cut_dram_bytes);
            h.write_u8(u8::from(l.unresolved_inclusive_memory));
            h.write_u8(u8::from(l.varies));
            h.write_u8(u8::from(l.amortized_launch));
            h.write_u8(u8::from(l.extrapolated_working_set));
            h.write_u8(u8::from(l.serialize_workgroup));
        }
        if let Some(ref hinge) = self.hinge {
            h.write_u8(2);
            h.write_f64(hinge.x_min);
            h.write_f64(hinge.x_max);
            h.write_f64(hinge.offset);
            h.write_usize(hinge.terms.len());
            for t in &hinge.terms {
                h.write_f64(t.floor);
                h.write_f64(t.intercept);
                h.write_f64(t.slope);
            }
        }
        h.finish()
    }

    #[inline]
    fn is_deterministic_zero(&self) -> bool {
        self.hinge.is_none()
            && self.missing().is_empty()
            && !self.has_uncertainty()
            && self.materialized_bytes == 0
            && self.launch_count == 0
            && self.nominal.span_us == 0.0
            && self.nominal.total_service_us == 0.0
            && service_load_components(self.nominal.service_load) == [0.0; SERVICE_COUNT]
            && !self.nominal.service_load.unresolved_inclusive_memory
            && !self.nominal.service_load.extrapolated_working_set
            && !self.nominal.service_load.serialize_workgroup
    }

    #[inline]
    pub fn missing(&self) -> MissingServiceRates {
        let mut m = self.nominal.service_load.missing;
        m |= self.fast.service_load.missing;
        m |= self.slow.service_load.missing;
        m
    }

    /// True iff this choice has genuine world uncertainty (either an explicit
    /// non-constant `HingeCurve`, differing `Fast`/`Slow` envelopes, or
    /// `varies`/`amortized_launch` flags).
    #[inline]
    pub fn has_uncertainty(&self) -> bool {
        if let Some(h) = &self.hinge {
            let (lo, hi) = h.min_max();
            return hi > lo;
        }
        self.nominal.service_load.varies
            || self.nominal.service_load.amortized_launch
            || self.fast.span_us != self.slow.span_us
            || self.fast.total_service_us != self.slow.total_service_us
            || !service_load_components_eq(&self.fast.service_load, &self.slow.service_load)
    }

    /// Optimistic lower-bound vector for this choice (from `Fast`).
    #[inline]
    pub fn optimistic_lb(&self) -> LowerBoundVector {
        self.fast.lower_bound_vector()
    }

    /// Conservative upper-bound wall time across all worlds (`Slow`).
    #[inline]
    pub fn upper_wall_us(&self) -> f64 {
        self.slow.wall_us().max(self.nominal.wall_us())
    }

    /// Combine two independent parallel group choices.
    pub fn combine_parallel(&self, other: &Self) -> Self {
        let hinge = match (&self.hinge, &other.hinge) {
            (Some(a), Some(b)) => a.combine_parallel_same_domain(b),
            (Some(a), None) if !other.has_uncertainty() => {
                let c = HingeCurve::new(a.x_min, a.x_max, other.nominal.wall_us(), Vec::new());
                a.combine_parallel_same_domain(&c)
            }
            (None, Some(b)) if !self.has_uncertainty() => {
                let c = HingeCurve::new(b.x_min, b.x_max, self.nominal.wall_us(), Vec::new());
                c.combine_parallel_same_domain(b)
            }
            _ => None,
        };
        let shared_world = match (self.shared_world, other.shared_world) {
            (Some(a), Some(b)) => Some(a.combine_parallel(
                b,
                &self.nominal,
                &self.fast,
                &self.slow,
                &other.nominal,
                &other.fast,
                &other.slow,
            )),
            (Some(a), None) if other.is_deterministic_zero() => Some(a),
            (None, Some(b)) if self.is_deterministic_zero() => Some(b),
            _ => None,
        };
        Self {
            nominal: self.nominal.combine_parallel(other.nominal),
            fast: self.fast.combine_parallel(other.fast),
            slow: self.slow.combine_parallel(other.slow),
            materialized_bytes: self
                .materialized_bytes
                .saturating_add(other.materialized_bytes),
            launch_count: self.launch_count.saturating_add(other.launch_count),
            hinge,
            shared_world,
        }
    }

    /// Combine two serial dependent group choices.
    pub fn combine_serial(&self, other: &Self) -> Self {
        let hinge = match (&self.hinge, &other.hinge) {
            (Some(a), Some(b)) => a.combine_same_domain(b),
            (Some(a), None) if !other.has_uncertainty() => {
                let mut shifted = a.clone();
                shifted.offset += other.nominal.wall_us();
                Some(shifted)
            }
            (None, Some(b)) if !self.has_uncertainty() => {
                let mut shifted = b.clone();
                shifted.offset += self.nominal.wall_us();
                Some(shifted)
            }
            _ => None,
        };
        let shared_world = match (self.shared_world, other.shared_world) {
            (Some(a), Some(b)) => Some(a.combine_serial(
                b,
                &self.nominal,
                &self.fast,
                &self.slow,
                &other.nominal,
                &other.fast,
                &other.slow,
            )),
            (Some(a), None) if other.is_deterministic_zero() => Some(a),
            (None, Some(b)) if self.is_deterministic_zero() => Some(b),
            _ => None,
        };
        Self {
            nominal: self.nominal.chain_serial(other.nominal),
            fast: self.fast.chain_serial(other.fast),
            slow: self.slow.chain_serial(other.slow),
            materialized_bytes: self
                .materialized_bytes
                .saturating_add(other.materialized_bytes),
            launch_count: self.launch_count.saturating_add(other.launch_count),
            hinge,
            shared_world,
        }
    }
}

/// Pointwise dominance relation between two [`ProjectedCost`]s across the entire
/// admissible joint uncertainty law (including all 13 `DeviceServiceLoad`
/// coordinates and conservative interior envelope / `HingeCurve` knots).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointwiseCostRelation {
    /// `a` strictly dominates `b` in every admissible world and service axis
    /// (tie-breakers and `CanonicalKey` are unreachable in every world).
    StrictlyDominates,
    /// `a(x) <= b(x)` in every shared world `x` and strictly `<` at >= 1 point,
    /// with equal or better secondary tie-breakers; `a` may subsume `b` iff
    /// `a` also wins the strict `CanonicalKey` tie-break at tied worlds!
    WeaklyDominates,
    /// `a` and `b` are identically equal in every world, service axis, and tie-breaker.
    ExactTie,
    /// `a` does not dominate `b` (either `b` wins somewhere, or they are incomparable).
    DoesNotDominate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarWorldRel {
    Equal,
    WeaklyLess,
    StrictlyLess,
    NotLe,
}

#[inline]
fn classify_three_point(af: f64, an: f64, as_: f64, bf: f64, bn: f64, bs: f64) -> ScalarWorldRel {
    if !(af <= bf && an <= bn && as_ <= bs) {
        return ScalarWorldRel::NotLe;
    }
    if af == bf && an == bn && as_ == bs {
        ScalarWorldRel::Equal
    } else if af < bf && an < bn && as_ < bs {
        ScalarWorldRel::StrictlyLess
    } else {
        ScalarWorldRel::WeaklyLess
    }
}

#[inline]
fn downgrade_strict_to_weak(rel: ScalarWorldRel) -> ScalarWorldRel {
    match rel {
        ScalarWorldRel::StrictlyLess => ScalarWorldRel::WeaklyLess,
        other => other,
    }
}

#[inline]
fn masked_wall_us(pt: &WorldPointCost, active_mask: u16) -> f64 {
    let svcs = service_load_components(pt.service_load);
    let mut max_svc = 0.0_f64;
    for (i, &v) in svcs.iter().enumerate() {
        if (active_mask & (1u16 << i)) != 0 {
            max_svc = max_svc.max(v);
        }
    }
    pt.span_us.max(max_svc)
}

#[inline]
fn exact_cost_fields_eq(a: &ProjectedCost, b: &ProjectedCost) -> bool {
    a.materialized_bytes == b.materialized_bytes
        && a.launch_count == b.launch_count
        && a.missing() == b.missing()
        && a.nominal == b.nominal
        && a.fast == b.fast
        && a.slow == b.slow
        && a.hinge == b.hinge
}

/// Exact pointwise cost dominance test (Theorem M1f / M1d) across all 13
/// [`DeviceServiceLoad`] axes.
///
/// Delegates to [`compare_projected_cost_masked`] with [`ALL_SERVICE_AXES_MASK`].
/// NEVER assumes equal `[Fast, Slow]` endpoints imply interior dominance without
/// an explicit shared-world proof!
#[inline]
pub fn compare_projected_cost(a: &ProjectedCost, b: &ProjectedCost) -> PointwiseCostRelation {
    compare_projected_cost_masked(a, b, ALL_SERVICE_AXES_MASK)
}

/// Exact pointwise cost dominance test (Theorem M1f / M1d) restricted to the
/// [`DeviceServiceLoad`] axes whose bit is set in `active_mask`.
///
/// When bit `i` of `active_mask` is `0`, service axis `i` is provably hidden
/// behind another step-level bottleneck and is skipped during service-axis
/// dominance checks (while `span_us` and `total_service_us` remain 100% exact
/// across all contributing hardware channels).
pub fn compare_projected_cost_masked(
    a: &ProjectedCost,
    b: &ProjectedCost,
    active_mask: u16,
) -> PointwiseCostRelation {
    compare_projected_cost_masked_core(a, b, active_mask, false, true)
}

/// Exact pointwise cost dominance test (Theorem M1f / M1d) restricted to the
/// [`DeviceServiceLoad`] axes whose bit is set in `active_mask`, under the
/// caller-proved precondition that `a` and `b` select the **exact same**
/// `(axis, family_idx, param)` choices on EVERY axis with non-empty `missing()`.
///
/// Because all missing-rate axes are identical between `a` and `b`, their
/// unpriced work, residual expressions, future evidence, and completion
/// support on those axes are 100% identical; dominance reduces to all priced
/// channels while keeping tie-breakers reachable whenever `missing()` is
/// non-empty (since shared unpriced work `X` can tie `max(X, wall_priced)`).
pub fn compare_projected_cost_masked_with_identical_unpriced(
    a: &ProjectedCost,
    b: &ProjectedCost,
    active_mask: u16,
) -> PointwiseCostRelation {
    compare_projected_cost_masked_core(a, b, active_mask, true, true)
}

/// Exact pointwise cost comparison with identical unpriced work AND with the
/// M1d wall-only shortcut disabled, so `StrictlyDominates` is returned iff
/// secondary tie-breakers (`materialized_bytes -> total_service_us -> launch_count`)
/// are provably strictly better in EVERY world `θ ∈ Θ` (used for algebraic
/// shared-axis cancellation where shared axes `S` can tie composed `span_us`).
pub(crate) fn compare_projected_cost_masked_no_m1d(
    a: &ProjectedCost,
    b: &ProjectedCost,
    active_mask: u16,
) -> PointwiseCostRelation {
    compare_projected_cost_masked_core(a, b, active_mask, true, false)
}

/// True iff `a.span_us(θ) <= b.span_us(θ)` in every admissible hardware world `θ ∈ Θ`
/// (single owner of `SpanDemand::dominates_span` for compositional max-plus induction).
pub(crate) fn span_le_all_worlds(a: &ProjectedCost, b: &ProjectedCost) -> bool {
    if !(a.fast.span_us <= b.fast.span_us
        && a.nominal.span_us <= b.nominal.span_us
        && a.slow.span_us <= b.slow.span_us)
    {
        return false;
    }
    if (!a.has_uncertainty() && !b.has_uncertainty()) || a.slow.span_us <= b.fast.span_us {
        return true;
    }
    if let (Some(sa), Some(sb)) = (a.shared_world, b.shared_world) {
        let span_prov_valid =
            sa.recorded_span == (a.fast.span_us, a.nominal.span_us, a.slow.span_us)
                && sb.recorded_span == (b.fast.span_us, b.nominal.span_us, b.slow.span_us);
        if span_prov_valid
            && ((sa.span_exact_sig != 0
                && sa.span_exact_sig == sb.span_exact_sig
                && a.fast.span_us == b.fast.span_us
                && a.nominal.span_us == b.nominal.span_us
                && a.slow.span_us == b.slow.span_us)
                || sa.span.dominates_span(&sb.span))
        {
            return true;
        }
    }
    false
}

fn compare_projected_cost_masked_core(
    a: &ProjectedCost,
    b: &ProjectedCost,
    active_mask: u16,
    identical_unpriced: bool,
    allow_m1d_shortcut: bool,
) -> PointwiseCostRelation {
    let a_missing = a.missing();
    let b_missing = b.missing();
    if a_missing != b_missing {
        return PointwiseCostRelation::DoesNotDominate;
    }
    let has_missing = !a_missing.is_empty();
    if has_missing && !identical_unpriced {
        // Unpriced work can NEVER be strictly or weakly dominated. Only collapse
        // exact ties when BOTH choices carry hardware SharedWorldDemand with NO
        // opaque/unquantified missing flags, identical exact physical demand
        // signatures (covering all priced AND quantified unpriced demand), valid
        // unmutated span provenance, and identical cost points.
        if let (Some(sa), Some(sb)) = (a.shared_world, b.shared_world) {
            let span_valid = sa.recorded_span
                == (a.fast.span_us, a.nominal.span_us, a.slow.span_us)
                && sb.recorded_span == (b.fast.span_us, b.nominal.span_us, b.slow.span_us);
            if !sa.has_opaque_missing
                && !sb.has_opaque_missing
                && span_valid
                && sa.exact_demand_sig != 0
                && sa.exact_demand_sig == sb.exact_demand_sig
                && exact_cost_fields_eq(a, b)
            {
                return PointwiseCostRelation::ExactTie;
            }
        }
        return PointwiseCostRelation::DoesNotDominate;
    }
    // When `has_missing && identical_unpriced`, identical unpriced work `X` on
    // the shared missing-rate axes can dominate `max(X, wall_priced)` and tie
    // wall time, making secondary tie-breakers reachable; disable the wall-only
    // M1d shortcut that skips tie-breakers.
    let allow_m1d_wall_shortcut = allow_m1d_shortcut && !has_missing;

    // Preserve structural uncertainty flags across continuations.
    let a_load = a.nominal.service_load;
    let b_load = b.nominal.service_load;
    if (a_load.unresolved_inclusive_memory && !b_load.unresolved_inclusive_memory)
        || (a_load.serialize_workgroup && !b_load.serialize_workgroup)
        || (a.slow.service_load.serialize_workgroup && !b.slow.service_load.serialize_workgroup)
        || (a_load.extrapolated_working_set != b_load.extrapolated_working_set)
    {
        return PointwiseCostRelation::DoesNotDominate;
    }

    // 1. Check shared-world HingeCurve pointwise on ALL knots when present.
    if a.hinge.is_some() || b.hinge.is_some() {
        let (Some(ha), Some(hb)) = (&a.hinge, &b.hinge) else {
            return check_conservative_envelope_only_masked(
                a,
                b,
                active_mask,
                allow_m1d_wall_shortcut,
            );
        };
        let rel = ha.compare_pointwise(hb);
        match rel {
            CurveRelation::StrictlyLess => {
                if service_coords_le_masked(&a.slow, &b.fast, active_mask)
                    && service_coords_le_masked(&a.nominal, &b.nominal, active_mask)
                {
                    if allow_m1d_wall_shortcut {
                        return PointwiseCostRelation::StrictlyDominates;
                    }
                    if same_world_tie_breakers_strictly_better(a, b) {
                        return PointwiseCostRelation::StrictlyDominates;
                    }
                    if same_world_tie_breakers_le(a, b) {
                        return PointwiseCostRelation::WeaklyDominates;
                    }
                }
                return PointwiseCostRelation::DoesNotDominate;
            }
            CurveRelation::WeaklyLess => {
                if service_coords_le_masked(&a.fast, &b.fast, active_mask)
                    && service_coords_le_masked(&a.nominal, &b.nominal, active_mask)
                    && service_coords_le_masked(&a.slow, &b.slow, active_mask)
                    && same_world_tie_breakers_le(a, b)
                {
                    return PointwiseCostRelation::WeaklyDominates;
                }
                return PointwiseCostRelation::DoesNotDominate;
            }
            CurveRelation::Equal => {
                if service_coords_eq_masked(&a.nominal, &b.nominal, active_mask)
                    && service_coords_eq_masked(&a.fast, &b.fast, active_mask)
                    && service_coords_eq_masked(&a.slow, &b.slow, active_mask)
                    && tie_breakers_eq(a, b)
                {
                    return PointwiseCostRelation::ExactTie;
                }
                if service_coords_le_masked(&a.fast, &b.fast, active_mask)
                    && service_coords_le_masked(&a.nominal, &b.nominal, active_mask)
                    && service_coords_le_masked(&a.slow, &b.slow, active_mask)
                    && same_world_tie_breakers_strictly_better(a, b)
                {
                    return PointwiseCostRelation::StrictlyDominates;
                }
                return PointwiseCostRelation::DoesNotDominate;
            }
            CurveRelation::WeaklyGreater
            | CurveRelation::StrictlyGreater
            | CurveRelation::Incomparable => {
                return PointwiseCostRelation::DoesNotDominate;
            }
        }
    }

    // 2. Universal exact O(1) necessary-condition reject across (Fast, Nominal, Slow).
    //    (Valid for BOTH shared-world and cross-world comparisons because Fast,
    //    Nominal, and Slow are all admissible world realizations!)
    if !(a.fast.span_us <= b.fast.span_us
        && a.nominal.span_us <= b.nominal.span_us
        && a.slow.span_us <= b.slow.span_us)
    {
        return PointwiseCostRelation::DoesNotDominate;
    }
    if (active_mask & (1u16 << 0)) != 0
        && !(a.fast.service_load.vector_fp32_us <= b.fast.service_load.vector_fp32_us
            && a.nominal.service_load.vector_fp32_us <= b.nominal.service_load.vector_fp32_us
            && a.slow.service_load.vector_fp32_us <= b.slow.service_load.vector_fp32_us)
    {
        return PointwiseCostRelation::DoesNotDominate;
    }
    if (active_mask & (1u16 << 4)) != 0
        && !(a.fast.service_load.dram_us <= b.fast.service_load.dram_us
            && a.nominal.service_load.dram_us <= b.nominal.service_load.dram_us
            && a.slow.service_load.dram_us <= b.slow.service_load.dram_us)
    {
        return PointwiseCostRelation::DoesNotDominate;
    }
    if (active_mask & (1u16 << 9)) != 0
        && !(a.fast.service_load.occupied_sm_us <= b.fast.service_load.occupied_sm_us
            && a.nominal.service_load.occupied_sm_us <= b.nominal.service_load.occupied_sm_us
            && a.slow.service_load.occupied_sm_us <= b.slow.service_load.occupied_sm_us)
    {
        return PointwiseCostRelation::DoesNotDominate;
    }

    let uncertain = a.has_uncertainty() || b.has_uncertainty();
    if uncertain {
        // 3a. Shared-world rate-coupled dominance when both choices carry
        //     hardware `SharedWorldDemand` metadata.
        if let (Some(sa), Some(sb)) = (a.shared_world, b.shared_world) {
            return compare_shared_world_masked(
                a,
                b,
                sa,
                sb,
                active_mask,
                allow_m1d_wall_shortcut,
            );
        }
        // 3b. Synthetic pricers without `SharedWorldDemand`: exact identical
        //     cost + identical demand signature collapses as `ExactTie` (fixing
        //     identical-choice self-incomparability when `fast < slow`), while
        //     distinct choices fall back conservatively to cross-world `slow <= fast`.
        if exact_cost_fields_eq(a, b) && a.demand_signature() == b.demand_signature() {
            return PointwiseCostRelation::ExactTie;
        }
        return check_conservative_envelope_only_masked(
            a,
            b,
            active_mask,
            allow_m1d_wall_shortcut,
        );
    }

    // 4. Deterministic rates (`fast == nominal == slow` on both `a` and `b`).
    let a_svcs = service_load_components(a.nominal.service_load);
    let b_svcs = service_load_components(b.nominal.service_load);

    let mut active_svcs_strict = true;
    let mut any_svc_lt = false;
    let mut all_svcs_zero = true;
    let mut all_svcs_eq = true;
    for i in 0..SERVICE_COUNT {
        if (active_mask & (1u16 << i)) == 0 {
            continue;
        }
        let x = a_svcs[i];
        let y = b_svcs[i];
        if x > y || x.is_nan() || y.is_nan() {
            return PointwiseCostRelation::DoesNotDominate;
        }
        if x != 0.0 {
            all_svcs_zero = false;
        }
        if x < y {
            any_svc_lt = true;
            all_svcs_eq = false;
        } else if x != 0.0 || y != 0.0 {
            active_svcs_strict = false;
            if x != y {
                all_svcs_eq = false;
            }
        }
    }

    let span_lt = a.nominal.span_us < b.nominal.span_us;

    // M1d strict wall-time separation: if span AND every active service axis
    // strictly improve (and masked wall_us strictly improves), secondary
    // tie-breakers are unreachable across every suffix and world.
    if allow_m1d_wall_shortcut
        && span_lt
        && masked_wall_us(&a.nominal, active_mask) < masked_wall_us(&b.nominal, active_mask)
        && (active_svcs_strict || all_svcs_zero)
    {
        return PointwiseCostRelation::StrictlyDominates;
    }

    let all_equal_primary = a.nominal.span_us == b.nominal.span_us && all_svcs_eq;
    if all_equal_primary {
        if tie_breakers_eq(a, b) {
            PointwiseCostRelation::ExactTie
        } else if tie_breakers_strictly_better(a, b) {
            PointwiseCostRelation::StrictlyDominates
        } else {
            PointwiseCostRelation::DoesNotDominate
        }
    } else if (span_lt || any_svc_lt) && tie_breakers_le(a, b) {
        if allow_m1d_wall_shortcut || tie_breakers_strictly_better(a, b) {
            PointwiseCostRelation::StrictlyDominates
        } else {
            PointwiseCostRelation::WeaklyDominates
        }
    } else {
        PointwiseCostRelation::DoesNotDominate
    }
}

#[allow(clippy::too_many_arguments)]
fn shared_world_channel_rel(
    axis: usize,
    a: &ProjectedCost,
    b: &ProjectedCost,
    sa: SharedWorldDemand,
    sb: SharedWorldDemand,
    span_prov_valid: bool,
    af: &[f64; SERVICE_COUNT],
    an: &[f64; SERVICE_COUNT],
    as_: &[f64; SERVICE_COUNT],
    bf: &[f64; SERVICE_COUNT],
    bn: &[f64; SERVICE_COUNT],
    bs: &[f64; SERVICE_COUNT],
) -> ScalarWorldRel {
    let x_f = af[axis];
    let x_n = an[axis];
    let x_s = as_[axis];
    let y_f = bf[axis];
    let y_n = bn[axis];
    let y_s = bs[axis];

    if !(x_f <= y_f && x_n <= y_n && x_s <= y_s) {
        return ScalarWorldRel::NotLe;
    }
    if x_f == 0.0 && x_n == 0.0 && x_s == 0.0 {
        return classify_three_point(0.0, 0.0, 0.0, y_f, y_n, y_s);
    }

    match axis {
        // Truly single-rate linear channels:
        // 0=vector_fp32, 4=dram, 5=l2, 7=smem, 8=lsu, 11=group_issue, 12=fma_wave.
        0 | 4 | 5 | 7 | 8 | 11 | 12 => classify_three_point(x_f, x_n, x_s, y_f, y_n, y_s),
        // Composite rate-key channels (1=scalar, 2=matrix_fp, 3=matrix_s8):
        1 | 2 | 3 => {
            if x_s < y_f {
                return ScalarWorldRel::StrictlyLess;
            }
            let (ka, kb) = match axis {
                1 => (sa.scalar_key, sb.scalar_key),
                2 => (sa.matrix_fp_key, sb.matrix_fp_key),
                _ => (sa.matrix_s8_key, sb.matrix_s8_key),
            };
            match (ka, kb) {
                (ChannelRateKey::SingleRate(ra), ChannelRateKey::SingleRate(rb)) if ra == rb => {
                    classify_three_point(x_f, x_n, x_s, y_f, y_n, y_s)
                }
                (ChannelRateKey::ExactDemand(ea), ChannelRateKey::ExactDemand(eb))
                    if ea == eb && x_f == y_f && x_n == y_n && x_s == y_s =>
                {
                    ScalarWorldRel::Equal
                }
                _ if x_s <= y_f => downgrade_strict_to_weak(classify_three_point(
                    x_f, x_n, x_s, y_f, y_n, y_s,
                )),
                _ => ScalarWorldRel::NotLe,
            }
        }
        // Working-set operational curve (6=working_set_us) — NO bracket shortcut!
        6 => {
            if x_s < y_f {
                return ScalarWorldRel::StrictlyLess;
            }
            let exact_same_ws = ((sa.ws_curve_key.is_some()
                && sa.ws_curve_key == sb.ws_curve_key)
                || (sa.ws_multiset_sig != 0 && sa.ws_multiset_sig == sb.ws_multiset_sig))
                && a.nominal.service_load.working_set_bytes
                    == b.nominal.service_load.working_set_bytes
                && x_f == y_f
                && x_n == y_n
                && x_s == y_s;
            if exact_same_ws {
                ScalarWorldRel::Equal
            } else if x_s <= y_f {
                downgrade_strict_to_weak(classify_three_point(x_f, x_n, x_s, y_f, y_n, y_s))
            } else {
                ScalarWorldRel::NotLe
            }
        }
        // Occupied SM (9=occupied_sm_us): `(incremental_us + barrier_us) * resident`.
        9 => {
            if x_s < y_f {
                return ScalarWorldRel::StrictlyLess;
            }
            if sa.occ_exact_sig != 0
                && sa.occ_exact_sig == sb.occ_exact_sig
                && x_f == y_f
                && x_n == y_n
                && x_s == y_s
            {
                return ScalarWorldRel::Equal;
            }
            if matches!(
                (sa.occ_rate_key, sb.occ_rate_key),
                (ChannelRateKey::SingleRate(ra), ChannelRateKey::SingleRate(rb)) if ra == rb
            ) {
                return classify_three_point(x_f, x_n, x_s, y_f, y_n, y_s);
            }
            if span_prov_valid
                && sa.span_covers_all_launches
                && sb.span_covers_all_launches
                && sa.span.dominates_occupied_sm(&sb.span)
            {
                let rel = classify_three_point(x_f, x_n, x_s, y_f, y_n, y_s);
                // Conservative against `max(...)` corner-world tie inside `incremental_us`.
                return downgrade_strict_to_weak(rel);
            }
            if x_s <= y_f {
                downgrade_strict_to_weak(classify_three_point(x_f, x_n, x_s, y_f, y_n, y_s))
            } else {
                ScalarWorldRel::NotLe
            }
        }
        // Shared workgroup+external path (10=shared_us):
        // `smem_us + max(dram_us, l2_us, working_set_us, lsu_us)` when serialized.
        10 => {
            if x_s < y_f {
                return ScalarWorldRel::StrictlyLess;
            }
            let all_inputs_le = [4usize, 5, 6, 7, 8].into_iter().all(|dep| {
                shared_world_channel_rel(
                    dep,
                    a,
                    b,
                    sa,
                    sb,
                    span_prov_valid,
                    af,
                    an,
                    as_,
                    bf,
                    bn,
                    bs,
                ) != ScalarWorldRel::NotLe
            });
            if all_inputs_le {
                downgrade_strict_to_weak(classify_three_point(x_f, x_n, x_s, y_f, y_n, y_s))
            } else if x_s <= y_f {
                downgrade_strict_to_weak(classify_three_point(x_f, x_n, x_s, y_f, y_n, y_s))
            } else {
                ScalarWorldRel::NotLe
            }
        }
        _ => unreachable!("axis index out of range"),
    }
}

fn compare_shared_world_masked(
    a: &ProjectedCost,
    b: &ProjectedCost,
    sa: SharedWorldDemand,
    sb: SharedWorldDemand,
    active_mask: u16,
    allow_m1d_wall_shortcut: bool,
) -> PointwiseCostRelation {
    let span_prov_valid = sa.recorded_span == (a.fast.span_us, a.nominal.span_us, a.slow.span_us)
        && sb.recorded_span == (b.fast.span_us, b.nominal.span_us, b.slow.span_us);

    // 1. Exact-tie fast path: identical hardware physical demand across all worlds.
    if span_prov_valid
        && sa.exact_demand_sig != 0
        && sa.exact_demand_sig == sb.exact_demand_sig
        && exact_cost_fields_eq(a, b)
    {
        return PointwiseCostRelation::ExactTie;
    }

    // 2. Classify `span_us(a; θ)` vs `span_us(b; θ)` across all `θ ∈ Θ`.
    let span_rel = if a.slow.span_us < b.fast.span_us {
        ScalarWorldRel::StrictlyLess
    } else if span_prov_valid
        && sa.span_exact_sig != 0
        && sa.span_exact_sig == sb.span_exact_sig
        && a.fast.span_us == b.fast.span_us
        && a.nominal.span_us == b.nominal.span_us
        && a.slow.span_us == b.slow.span_us
    {
        ScalarWorldRel::Equal
    } else if span_prov_valid && sa.span.dominates_span(&sb.span) {
        let raw = classify_three_point(
            a.fast.span_us,
            a.nominal.span_us,
            a.slow.span_us,
            b.fast.span_us,
            b.nominal.span_us,
            b.slow.span_us,
        );
        if raw == ScalarWorldRel::StrictlyLess
            && !sa.span.strictly_dominates_span_in_all_worlds(&sb.span)
        {
            ScalarWorldRel::WeaklyLess
        } else {
            raw
        }
    } else if a.slow.span_us <= b.fast.span_us {
        downgrade_strict_to_weak(classify_three_point(
            a.fast.span_us,
            a.nominal.span_us,
            a.slow.span_us,
            b.fast.span_us,
            b.nominal.span_us,
            b.slow.span_us,
        ))
    } else {
        return PointwiseCostRelation::DoesNotDominate;
    };
    if span_rel == ScalarWorldRel::NotLe {
        return PointwiseCostRelation::DoesNotDominate;
    }

    // 3. Classify every active service axis `i` where `(active_mask & (1 << i)) != 0`.
    let af = service_load_components(a.fast.service_load);
    let an = service_load_components(a.nominal.service_load);
    let as_ = service_load_components(a.slow.service_load);
    let bf = service_load_components(b.fast.service_load);
    let bn = service_load_components(b.nominal.service_load);
    let bs = service_load_components(b.slow.service_load);

    let mut all_active_strict = true;
    let mut all_active_zero = true;
    let mut all_active_eq = true;
    let mut any_active_lt = false;

    for i in 0..SERVICE_COUNT {
        if (active_mask & (1u16 << i)) == 0 {
            continue;
        }
        let rel = shared_world_channel_rel(
            i,
            a,
            b,
            sa,
            sb,
            span_prov_valid,
            &af,
            &an,
            &as_,
            &bf,
            &bn,
            &bs,
        );
        match rel {
            ScalarWorldRel::NotLe => return PointwiseCostRelation::DoesNotDominate,
            ScalarWorldRel::Equal => {
                if as_[i] != 0.0 || bs[i] != 0.0 {
                    all_active_strict = false;
                    all_active_zero = false;
                }
            }
            ScalarWorldRel::WeaklyLess => {
                all_active_eq = false;
                any_active_lt = true;
                all_active_strict = false;
                if as_[i] != 0.0 {
                    all_active_zero = false;
                }
            }
            ScalarWorldRel::StrictlyLess => {
                all_active_eq = false;
                any_active_lt = true;
                if as_[i] != 0.0 {
                    all_active_zero = false;
                }
            }
        }
    }

    // 4. M1d strict wall-time separation (tie-breakers & CanonicalKey unreachable
    //    in EVERY world `θ` and EVERY continuation suffix `S`).
    if allow_m1d_wall_shortcut
        && span_rel == ScalarWorldRel::StrictlyLess
        && (all_active_strict || all_active_zero)
        && masked_wall_us(&a.fast, active_mask) < masked_wall_us(&b.fast, active_mask)
        && masked_wall_us(&a.nominal, active_mask) < masked_wall_us(&b.nominal, active_mask)
        && masked_wall_us(&a.slow, active_mask) < masked_wall_us(&b.slow, active_mask)
    {
        return PointwiseCostRelation::StrictlyDominates;
    }

    // 5. Tie-breakers (`materialized_bytes` -> `total_service_us` -> `launch_count`).
    if a.materialized_bytes > b.materialized_bytes || a.launch_count > b.launch_count {
        return PointwiseCostRelation::DoesNotDominate;
    }
    let total_svc_rel = if a.slow.total_service_us == 0.0
        && a.nominal.total_service_us == 0.0
        && a.fast.total_service_us == 0.0
    {
        classify_three_point(
            0.0,
            0.0,
            0.0,
            b.fast.total_service_us,
            b.nominal.total_service_us,
            b.slow.total_service_us,
        )
    } else if a.slow.total_service_us < b.fast.total_service_us {
        ScalarWorldRel::StrictlyLess
    } else if span_prov_valid
        && sa.exact_demand_sig != 0
        && sa.exact_demand_sig == sb.exact_demand_sig
        && a.fast.total_service_us == b.fast.total_service_us
        && a.nominal.total_service_us == b.nominal.total_service_us
        && a.slow.total_service_us == b.slow.total_service_us
    {
        ScalarWorldRel::Equal
    } else if span_prov_valid
        && sa.span_covers_all_launches
        && sb.span_covers_all_launches
        && sa.span.dominates_span(&sb.span)
    {
        let raw = classify_three_point(
            a.fast.total_service_us,
            a.nominal.total_service_us,
            a.slow.total_service_us,
            b.fast.total_service_us,
            b.nominal.total_service_us,
            b.slow.total_service_us,
        );
        if raw == ScalarWorldRel::StrictlyLess
            && !sa.span.strictly_dominates_total_service_in_all_worlds(&sb.span)
        {
            ScalarWorldRel::WeaklyLess
        } else {
            raw
        }
    } else if a.slow.total_service_us <= b.fast.total_service_us {
        downgrade_strict_to_weak(classify_three_point(
            a.fast.total_service_us,
            a.nominal.total_service_us,
            a.slow.total_service_us,
            b.fast.total_service_us,
            b.nominal.total_service_us,
            b.slow.total_service_us,
        ))
    } else {
        return PointwiseCostRelation::DoesNotDominate;
    };
    if total_svc_rel == ScalarWorldRel::NotLe {
        return PointwiseCostRelation::DoesNotDominate;
    }

    let tie_strictly_better = a.materialized_bytes < b.materialized_bytes
        || (a.materialized_bytes == b.materialized_bytes
            && total_svc_rel == ScalarWorldRel::StrictlyLess)
        || (a.materialized_bytes == b.materialized_bytes
            && total_svc_rel == ScalarWorldRel::Equal
            && a.launch_count < b.launch_count);
    let tie_equal = a.materialized_bytes == b.materialized_bytes
        && total_svc_rel == ScalarWorldRel::Equal
        && a.launch_count == b.launch_count;

    let primary_equal = span_rel == ScalarWorldRel::Equal && all_active_eq;
    if primary_equal {
        if tie_equal {
            PointwiseCostRelation::ExactTie
        } else if tie_strictly_better {
            PointwiseCostRelation::StrictlyDominates
        } else {
            PointwiseCostRelation::WeaklyDominates
        }
    } else if tie_strictly_better {
        PointwiseCostRelation::StrictlyDominates
    } else if span_rel != ScalarWorldRel::Equal || any_active_lt || !tie_equal {
        PointwiseCostRelation::WeaklyDominates
    } else {
        PointwiseCostRelation::ExactTie
    }
}

fn check_conservative_envelope_only_masked(
    a: &ProjectedCost,
    b: &ProjectedCost,
    active_mask: u16,
    allow_m1d_wall_shortcut: bool,
) -> PointwiseCostRelation {
    if a.slow.span_us > b.fast.span_us || a.slow.span_us.is_nan() || b.fast.span_us.is_nan() {
        return PointwiseCostRelation::DoesNotDominate;
    }
    let a_slow_svcs = service_load_components(a.slow.service_load);
    let b_fast_svcs = service_load_components(b.fast.service_load);
    let mut all_active_strict = true;
    let mut any_svc_lt = false;
    let mut all_a_zero = true;
    for i in 0..SERVICE_COUNT {
        if (active_mask & (1u16 << i)) == 0 {
            continue;
        }
        let x = a_slow_svcs[i];
        let y = b_fast_svcs[i];
        if x > y || x.is_nan() || y.is_nan() {
            return PointwiseCostRelation::DoesNotDominate;
        }
        if x != 0.0 {
            all_a_zero = false;
        }
        if x < y {
            any_svc_lt = true;
        } else if x != 0.0 || y != 0.0 {
            all_active_strict = false;
        }
    }
    let span_strict = a.slow.span_us < b.fast.span_us;
    if allow_m1d_wall_shortcut
        && span_strict
        && masked_wall_us(&a.slow, active_mask) < masked_wall_us(&b.fast, active_mask)
        && (all_active_strict || all_a_zero)
    {
        return PointwiseCostRelation::StrictlyDominates;
    }
    if (span_strict || any_svc_lt) && tie_breakers_le(a, b) {
        if allow_m1d_wall_shortcut || conservative_tie_breakers_strictly_better(a, b) {
            PointwiseCostRelation::StrictlyDominates
        } else {
            PointwiseCostRelation::WeaklyDominates
        }
    } else {
        PointwiseCostRelation::DoesNotDominate
    }
}

#[inline]
fn conservative_tie_breakers_strictly_better(a: &ProjectedCost, b: &ProjectedCost) -> bool {
    if !tie_breakers_le(a, b) {
        return false;
    }
    a.materialized_bytes < b.materialized_bytes
        || (a.materialized_bytes == b.materialized_bytes
            && a.slow.total_service_us < b.fast.total_service_us)
        || (a.materialized_bytes == b.materialized_bytes
            && a.fast.total_service_us == a.slow.total_service_us
            && b.fast.total_service_us == b.slow.total_service_us
            && a.nominal.total_service_us == b.nominal.total_service_us
            && a.launch_count < b.launch_count)
}

#[inline]
fn service_load_components_eq(a: &DeviceServiceLoad, b: &DeviceServiceLoad) -> bool {
    a.vector_fp32_us == b.vector_fp32_us
        && a.dram_us == b.dram_us
        && a.l2_us == b.l2_us
        && a.occupied_sm_us == b.occupied_sm_us
        && a.scalar_us == b.scalar_us
        && a.matrix_fp_us == b.matrix_fp_us
        && a.matrix_s8_us == b.matrix_s8_us
        && a.working_set_us == b.working_set_us
        && a.smem_us == b.smem_us
        && a.lsu_us == b.lsu_us
        && a.group_issue_us == b.group_issue_us
        && a.fma_wave_us == b.fma_wave_us
        && a.serialize_workgroup == b.serialize_workgroup
}

#[inline]
fn service_coords_le_masked(a: &WorldPointCost, b: &WorldPointCost, active_mask: u16) -> bool {
    let sa = service_load_components(a.service_load);
    let sb = service_load_components(b.service_load);
    for i in 0..SERVICE_COUNT {
        if (active_mask & (1u16 << i)) != 0
            && (sa[i] > sb[i] || sa[i].is_nan() || sb[i].is_nan())
        {
            return false;
        }
    }
    true
}

#[inline]
fn service_coords_eq_masked(a: &WorldPointCost, b: &WorldPointCost, active_mask: u16) -> bool {
    let sa = service_load_components(a.service_load);
    let sb = service_load_components(b.service_load);
    for i in 0..SERVICE_COUNT {
        if (active_mask & (1u16 << i)) != 0 && sa[i] != sb[i] {
            return false;
        }
    }
    true
}

#[inline]
fn same_world_tie_breakers_le(a: &ProjectedCost, b: &ProjectedCost) -> bool {
    a.materialized_bytes <= b.materialized_bytes
        && a.launch_count <= b.launch_count
        && a.fast.total_service_us <= b.fast.total_service_us
        && a.nominal.total_service_us <= b.nominal.total_service_us
        && a.slow.total_service_us <= b.slow.total_service_us
}

#[inline]
fn same_world_tie_breakers_strictly_better(a: &ProjectedCost, b: &ProjectedCost) -> bool {
    same_world_tie_breakers_le(a, b) && !tie_breakers_eq(a, b)
}

#[inline]
fn tie_breakers_le(a: &ProjectedCost, b: &ProjectedCost) -> bool {
    a.materialized_bytes <= b.materialized_bytes
        && a.launch_count <= b.launch_count
        && a.slow.total_service_us <= b.fast.total_service_us
        && a.nominal.total_service_us <= b.nominal.total_service_us
}

#[inline]
fn tie_breakers_eq(a: &ProjectedCost, b: &ProjectedCost) -> bool {
    a.materialized_bytes == b.materialized_bytes
        && a.launch_count == b.launch_count
        && a.nominal.total_service_us == b.nominal.total_service_us
        && a.fast.total_service_us == b.fast.total_service_us
        && a.slow.total_service_us == b.slow.total_service_us
}

#[inline]
fn tie_breakers_strictly_better(a: &ProjectedCost, b: &ProjectedCost) -> bool {
    tie_breakers_le(a, b) && !tie_breakers_eq(a, b)
}

/// Compact tie-set provenance retained when two choices are exact pointwise ties.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwinWitness {
    pub family_idx: u32,
    pub param: ParamBinding,
    pub structural_key: GroupStructuralKey,
    pub group_exec_key: GroupExecutionKey,
}

/// Formation geometry fingerprint used to check whether two unformed choices
/// share the exact same driver-formation fate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormationGeometry {
    pub block_threads: u32,
    pub smem_bytes: u32,
}

/// One surviving non-dominated choice on a projected `(topology, group)` axis.
#[derive(Clone, Debug)]
pub struct ProjectedChoice {
    pub family_idx: u32,
    pub param: ParamBinding,
    pub code_family: CodeFamilyKey,
    pub boundary: BoundaryContract,
    pub structural_key: GroupStructuralKey,
    pub group_exec_key: GroupExecutionKey,
    pub formation_geometry: FormationGeometry,
    pub formed: Option<FormedKernelResources>,
    /// True when no admissible driver-formation refusal world exists for this
    /// choice (either `formed.is_some()` under `driver_reconcile == true`, or
    /// unconditionally `true` when `driver_reconcile == false` on non-reporting
    /// targets such as Metal/Vulkan/CPU).
    pub driver_certain: bool,
    pub cost: ProjectedCost,
    /// Compact exact-tie siblings subsumed by this choice under strict
    /// [`CanonicalKey`] tie-breaking (populated when `FullTies` mode is active).
    pub twins: Vec<TwinWitness>,
}

impl ProjectedChoice {
    /// True when no admissible driver-formation refusal or repricing world
    /// exists for this choice (`!driver_reconcile || self.formed.is_some()`).
    ///
    /// Governs contextual dominance, Pareto pruning, and unformed-fate
    /// tracking. On non-reconcile backends (Metal/Vulkan/CPU), every row is
    /// driver-certain and carries no unformed fate.
    #[inline]
    pub fn is_driver_certain(&self) -> bool {
        self.driver_certain
    }

    /// True iff a live driver formation observation (`FormedKernelResources`)
    /// is attached to this choice.
    ///
    /// Use ONLY when an operation genuinely requires loaded driver-reported
    /// kernel resources (such as reconcile-mode formed-witness separation).
    /// For dominance and pruning, use [`Self::is_driver_certain`].
    #[inline]
    pub fn has_driver_observation(&self) -> bool {
        self.formed.is_some()
    }

    #[inline]
    pub fn canonical_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.structural_key
            .cmp(&other.structural_key)
            .then_with(|| self.param.cmp(&other.param))
            .then_with(|| self.family_idx.cmp(&other.family_idx))
    }
}

/// Surviving non-dominated projection of one `(topology, group)` axis.
#[derive(Clone, Debug)]
pub struct AxisProjection {
    pub topology: u32,
    pub group: usize,
    pub rows: Vec<ProjectedChoice>,
    pub total_evaluated: usize,
    pub subsumed_count: usize,
    pub rejected_reasons: Vec<String>,
}

impl AxisProjection {
    /// Optimistic component-wise lower bound across all surviving rows of this axis.
    pub fn optimistic_floor(&self) -> Option<LowerBoundVector> {
        let mut iter = self.rows.iter().map(|r| r.cost.optimistic_lb());
        let first = iter.next()?;
        Some(iter.fold(first, LowerBoundVector::union))
    }
}

/// Query mode controlling tie preservation and challenger protection during
/// contextual dominance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProjectionQueryMode {
    /// Keep canonical winner representative per tie class.
    Standard,
    /// Preserve full exact-tie witnesses in [`ProjectedChoice::twins`].
    FullTies,
    /// Challenger query excluding `incumbent` — an incumbent component is
    /// NEVER allowed to subsume a non-incumbent choice!
    Challenger {
        incumbent: BoundExecutionKey,
        /// Optional known group-level execution key of the incumbent on this axis.
        incumbent_group_key: Option<GroupExecutionKey>,
    },
}

/// Structural cache key capturing ALL dependencies of an [`AxisProjection`]
/// conclusion (Theorem M1f — NEVER `Arc::as_ptr`!).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProjectionCacheKey {
    pub template_id: TemplateId,
    pub topology: u32,
    pub group: usize,
    pub axis_domain_hash: [u8; 32],
    pub evidence_epoch: EvidenceEpochKey,
    pub visibility_hash: [u8; 32],
    pub driver_reconcile: bool,
    pub query_mode: ProjectionQueryMode,
    pub coupled_constraint_hash: [u8; 32],
}

impl ProjectionCacheKey {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        space: &FactoredSpace,
        topology: u32,
        group: usize,
        axis_domain: &ResidualAxisDomain,
        evidence: &EvidenceStore,
        env: EvidenceEnvironment,
        bindings: &OccurrenceBindings,
        pricing_law_hash: [u8; 32],
        query_mode: ProjectionQueryMode,
    ) -> Self {
        Self::build_for_mode(
            space,
            topology,
            group,
            axis_domain,
            evidence,
            env,
            bindings,
            pricing_law_hash,
            0,
            true,
            query_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_visibility(
        space: &FactoredSpace,
        topology: u32,
        group: usize,
        axis_domain: &ResidualAxisDomain,
        evidence: &EvidenceStore,
        env: EvidenceEnvironment,
        bindings: &OccurrenceBindings,
        pricing_law_hash: [u8; 32],
        visibility_salt: u64,
        query_mode: ProjectionQueryMode,
    ) -> Self {
        Self::build_for_mode(
            space,
            topology,
            group,
            axis_domain,
            evidence,
            env,
            bindings,
            pricing_law_hash,
            visibility_salt,
            true,
            query_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_for_mode(
        space: &FactoredSpace,
        topology: u32,
        group: usize,
        axis_domain: &ResidualAxisDomain,
        evidence: &EvidenceStore,
        env: EvidenceEnvironment,
        bindings: &OccurrenceBindings,
        pricing_law_hash: [u8; 32],
        visibility_salt: u64,
        driver_reconcile: bool,
        query_mode: ProjectionQueryMode,
    ) -> Self {
        let mut dh = Sha256::new();
        dh.update(b"seismic.solve.axis-domain.v1\0");
        dh.update((axis_domain.entries.len() as u64).to_le_bytes());
        for (fi, dom) in &axis_domain.entries {
            dh.update(fi.to_le_bytes());
            match dom {
                LegalParamDomain::Unit => dh.update([0u8]),
                LegalParamDomain::Interval { lo, hi } => {
                    dh.update([1u8]);
                    dh.update(lo.to_le_bytes());
                    dh.update(hi.to_le_bytes());
                }
                LegalParamDomain::Explicit(vals) => {
                    dh.update([2u8]);
                    dh.update((vals.len() as u64).to_le_bytes());
                    for &v in vals.iter() {
                        dh.update(v.to_le_bytes());
                    }
                }
            }
        }
        let axis_domain_hash: [u8; 32] = dh.finalize().into();

        let mut vh = Sha256::new();
        vh.update(b"seismic.solve.visibility.v1\0");
        vh.update(bindings.digest());
        vh.update(pricing_law_hash);
        vh.update(visibility_salt.to_le_bytes());
        let visibility_hash: [u8; 32] = vh.finalize().into();

        let extra_refusals = evidence.coupled_refusals_for(&env, space.template.id);
        let coupled_constraint_hash =
            space.coupled_constraint_digest(topology, group, &extra_refusals);

        Self {
            template_id: space.template.id,
            topology,
            group,
            axis_domain_hash,
            evidence_epoch: evidence.epoch_key(env),
            visibility_hash,
            driver_reconcile,
            query_mode,
            coupled_constraint_hash,
        }
    }
}

/// Structural [`AxisProjection`] cache keyed by ALL conclusion dependencies.
#[derive(Clone, Debug, Default)]
pub struct ProjectionCache {
    entries: HashMap<ProjectionCacheKey, AxisProjection>,
    pub hits: usize,
    pub misses: usize,
}

impl ProjectionCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&mut self, key: &ProjectionCacheKey) -> Option<&AxisProjection> {
        if self.entries.contains_key(key) {
            self.hits += 1;
            self.entries.get(key)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: ProjectionCacheKey, value: AxisProjection) {
        self.entries.insert(key, value);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Pluggable choice pricer unifying zero-alloc hardware launch pricing and
/// exact synthetic/analytical test pricing.
pub trait ChoicePricer {
    /// Deterministic digest of the pricing law (target physics + resource graph)
    /// for [`ProjectionCacheKey`].
    fn pricing_law_hash(&self) -> [u8; 32];

    /// Stream and price every live parameter in `(family_idx, axis_family, domain)`,
    /// invoking `emit(param, formed, geom, cost)` on each legal point with ZERO
    /// per-`S` heap allocation on parametric families.
    #[allow(clippy::too_many_arguments)]
    fn stream_family(
        &self,
        group: usize,
        family_idx: u32,
        axis_family: &AxisFamily,
        domain: &LegalParamDomain,
        evidence: &EvidenceStore,
        env: &EvidenceEnvironment,
        emit: &mut dyn FnMut(ParamBinding, Option<FormedKernelResources>, FormationGeometry, ProjectedCost),
        reject: &mut dyn FnMut(String),
    );
}

/// Zero-allocation hardware pricer backed directly by [`PrecomputedLaunchContext`]
/// and [`PrecomputedLaunchContext::price_launch_direct`].
pub struct HardwareLaunchPricer<'a> {
    ctx: &'a PrecomputedLaunchContext<'a>,
    law_hash: [u8; 32],
}

impl<'a> HardwareLaunchPricer<'a> {
    pub fn new(ctx: &'a PrecomputedLaunchContext<'a>) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.solve.hw-pricer.v1\0");
        h.update(ctx.avail_smem_per_cta.to_le_bytes());
        h.update(ctx.max_smem_per_sm.to_le_bytes());
        h.update(ctx.num_sms.to_le_bytes());
        h.update(ctx.required_ctas.to_le_bytes());
        h.update([u8::from(ctx.no_warp_occupancy), u8::from(ctx.use_union_tax)]);
        if let Some(p) = ctx.cpu_packet {
            h.update([1u8]);
            h.update(p.to_le_bytes());
        } else {
            h.update([0u8]);
        }
        Self {
            ctx,
            law_hash: h.finalize().into(),
        }
    }
}

impl ChoicePricer for HardwareLaunchPricer<'_> {
    fn pricing_law_hash(&self) -> [u8; 32] {
        self.law_hash
    }

    #[allow(clippy::too_many_arguments)]
    fn stream_family(
        &self,
        _group: usize,
        _family_idx: u32,
        axis_family: &AxisFamily,
        domain: &LegalParamDomain,
        evidence: &EvidenceStore,
        env: &EvidenceEnvironment,
        emit: &mut dyn FnMut(ParamBinding, Option<FormedKernelResources>, FormationGeometry, ProjectedCost),
        reject: &mut dyn FnMut(String),
    ) {
        match &axis_family.family {
            RealizationFamily::Singleton(coupled) => {
                let param = ParamBinding::Unit;
                if !domain.contains_binding(param) {
                    return;
                }
                if let Some(reason) = evidence.is_family_refused(env, axis_family.code_family, param)
                {
                    reject(reason.to_string());
                    return;
                }
                let formed_launches = evidence.formed_launches(env, axis_family.code_family, param);
                let formed = formed_launches.and_then(|l| l.first().copied());
                let launches = coupled.merged.alternative.launch_payloads();
                let mut nom = WorldPointCost::default();
                let mut fast = WorldPointCost::default();
                let mut slow = WorldPointCost::default();
                let mut shared_world: Option<SharedWorldDemand> = None;
                let mut total_launches = 0u32;
                let mut geom = FormationGeometry {
                    block_threads: coupled.merged.alternative.physical_spec.block_threads,
                    smem_bytes: coupled.merged.alternative.physical_spec.smem_bytes,
                };
                for (li, lp) in launches.iter().enumerate() {
                    let spec = &lp.physical_spec;
                    if li == 0 {
                        geom = FormationGeometry {
                            block_threads: spec.block_threads,
                            smem_bytes: spec.smem_bytes,
                        };
                    }
                    let res = formed_launches
                        .and_then(|l| l.get(li).copied().or_else(|| l.first().copied()))
                        .filter(|r| r.block_threads == spec.block_threads);
                    let inv = match self.ctx.check_family_invariants(spec, res) {
                        Ok(inv) => inv,
                        Err(e) => {
                            reject(e);
                            return;
                        }
                    };
                    let (cn, cf, cs) = match (
                        self.ctx.price_launch_direct(&inv, spec, res, ResponsePoint::Nominal),
                        self.ctx.price_launch_direct(&inv, spec, res, ResponsePoint::Fast),
                        self.ctx.price_launch_direct(&inv, spec, res, ResponsePoint::Slow),
                    ) {
                        (Ok(cn), Ok(cf), Ok(cs)) => (cn, cf, cs),
                        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                            reject(e);
                            return;
                        }
                    };
                    let pn = WorldPointCost::from_breakdown(&cn);
                    let pf = WorldPointCost::from_breakdown(&cf);
                    let ps = WorldPointCost::from_breakdown(&cs);
                    let sw_i = SharedWorldDemand::from_launch(self.ctx, &inv, spec, &cn, &cf, &cs);
                    shared_world = Some(match shared_world {
                        None => sw_i,
                        Some(prev) => prev.combine_serial(sw_i, &nom, &fast, &slow, &pn, &pf, &ps),
                    });
                    nom = if li == 0 { pn } else { nom.chain_serial(pn) };
                    fast = if li == 0 { pf } else { fast.chain_serial(pf) };
                    slow = if li == 0 { ps } else { slow.chain_serial(ps) };
                    total_launches = total_launches.saturating_add(spec.launch_count.max(1));
                }
                emit(
                    param,
                    formed,
                    geom,
                    ProjectedCost {
                        nominal: nom,
                        fast,
                        slow,
                        materialized_bytes: coupled.merged.internal_global_bytes,
                        launch_count: total_launches,
                        hinge: None,
                        shared_world,
                    },
                );
            }
            RealizationFamily::Parametric(fam) => {
                if domain.is_empty() {
                    return;
                }
                // Intersect live residual domain with target-legal subrange in O(1).
                let target_legal =
                    fam.legal_subrange_for_target(self.ctx, self.ctx, self.ctx.physics());
                let active_domain = domain.intersect(&target_legal);
                if active_domain.is_empty() {
                    return;
                }

                // Allocate ONE stack-local `[PhysicalCandidateSpec; 2]` scratch pair
                // reused across ALL split counts `S` — ZERO heap allocs per `S`!
                let (p0, m0) = fam.scratch_specs();
                let mut scratch: [PhysicalCandidateSpec; 2] = [p0, m0];
                let geom = FormationGeometry {
                    block_threads: scratch[0].block_threads,
                    smem_bytes: scratch[0].smem_bytes,
                };

                // Hoist ALL EvidenceStore lookups ONCE outside the `for s` loop
                // (ZERO HashMap lookups and ZERO lowering scans per `S`!).
                let driver_entries = evidence.driver_entries_for(env, axis_family.code_family);
                let has_lowering_infeasible =
                    evidence.has_lowering_infeasible_for(env, axis_family.code_family);

                // Check if a single uniform driver observation covers the entire
                // `active_domain` (the 99.9% hot path for formed or cold families!).
                let uniform_driver: Option<Option<&[FormedKernelResources]>> =
                    if !has_lowering_infeasible {
                        if driver_entries.is_empty() {
                            Some(None)
                        } else if driver_entries.len() == 1 {
                            let (scope, obs) = driver_entries[0];
                            let covers_all = match (&active_domain, &scope.proved_domain) {
                                (
                                    LegalParamDomain::Interval { lo: a0, hi: a1 },
                                    LegalParamDomain::Interval { lo: b0, hi: b1 },
                                ) => *b0 <= *a0 && *b1 >= *a1,
                                _ => false,
                            };
                            if covers_all {
                                match obs {
                                    crate::evidence::DriverObservation::Formed { launches } => {
                                        Some(Some(launches.as_ref()))
                                    }
                                    crate::evidence::DriverObservation::Refused {
                                        coupled_tuple: None,
                                        reason,
                                        ..
                                    } => {
                                        reject(reason.clone());
                                        return;
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                // Fast path: compute S-independent family invariants ONCE outside
                // the `S` loop when a uniform driver observation covers the entire
                // domain; otherwise cache per distinct `formed` slice and clear
                // `cached_inv` on invariant error so stale invariants can NEVER be
                // reused by subsequent split counts `S`!
                let mut cached_res: Option<Option<&[FormedKernelResources]>> = None;
                let mut cached_inv: Option<(FamilyLaunchInvariants, FamilyLaunchInvariants)> = None;
                if let Some(f) = uniform_driver {
                    let rp = f
                        .and_then(|l| l.first().copied())
                        .filter(|r| r.block_threads == scratch[0].block_threads);
                    let rm = f
                        .and_then(|l| l.get(1).copied().or_else(|| l.first().copied()))
                        .filter(|r| r.block_threads == scratch[1].block_threads);
                    match (
                        self.ctx.check_family_invariants(&scratch[0], rp),
                        self.ctx.check_family_invariants(&scratch[1], rm),
                    ) {
                        (Ok(ip), Ok(im)) => {
                            cached_res = Some(f);
                            cached_inv = Some((ip, im));
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            reject(e);
                            return;
                        }
                    }
                }

                for s in active_domain.iter() {
                    let param = ParamBinding::Split(s);
                    let formed: Option<&[FormedKernelResources]> = if let Some(f) = uniform_driver {
                        f
                    } else {
                        if has_lowering_infeasible
                            && evidence
                                .is_family_refused(env, axis_family.code_family, param)
                                .is_some()
                        {
                            continue;
                        }
                        let mut found_formed: Option<&[FormedKernelResources]> = None;
                        let mut refused = false;
                        for &(scope, obs) in &driver_entries {
                            if scope.covers_param(param) {
                                match obs {
                                    crate::evidence::DriverObservation::Formed { launches } => {
                                        found_formed = Some(launches.as_ref());
                                    }
                                    crate::evidence::DriverObservation::Refused {
                                        coupled_tuple: None,
                                        ..
                                    } => {
                                        refused = true;
                                    }
                                    _ => {}
                                }
                                break;
                            }
                        }
                        if refused {
                            continue;
                        }
                        found_formed
                    };
                    if cached_res != Some(formed) {
                        cached_res = Some(formed);
                        let rp = formed
                            .and_then(|l| l.first().copied())
                            .filter(|r| r.block_threads == scratch[0].block_threads);
                        let rm = formed
                            .and_then(|l| l.get(1).copied().or_else(|| l.first().copied()))
                            .filter(|r| r.block_threads == scratch[1].block_threads);
                        match (
                            self.ctx.check_family_invariants(&scratch[0], rp),
                            self.ctx.check_family_invariants(&scratch[1], rm),
                        ) {
                            (Ok(ip), Ok(im)) => {
                                cached_inv = Some((ip, im));
                            }
                            (Err(e), _) | (_, Err(e)) => {
                                cached_inv = None;
                                reject(e);
                                continue;
                            }
                        }
                    }
                    let Some((inv_p, inv_m)) = cached_inv else {
                        continue;
                    };

                    let [ref mut partial, ref mut merge] = scratch;
                    let Some(internal_bytes) = fam.eval_specs_into(s, partial, merge) else {
                        continue;
                    };
                    let rp = inv_p.residency;
                    let rm = inv_m.residency;

                    let Ok((pn_b, pf_b, ps_b, p_deterministic)) =
                        self.ctx.price_launch_envelope_direct(&inv_p, partial, rp)
                    else {
                        continue;
                    };
                    let Ok((mn_b, mf_b, ms_b, m_deterministic)) =
                        self.ctx.price_launch_envelope_direct(&inv_m, merge, rm)
                    else {
                        continue;
                    };

                    let pn_w = WorldPointCost::from_breakdown(&pn_b);
                    let mn_w = WorldPointCost::from_breakdown(&mn_b);
                    let (pf_w, ps_w) = if p_deterministic {
                        (pn_w, pn_w)
                    } else {
                        (
                            WorldPointCost::from_breakdown(&pf_b),
                            WorldPointCost::from_breakdown(&ps_b),
                        )
                    };
                    let (mf_w, ms_w) = if m_deterministic {
                        (mn_w, mn_w)
                    } else {
                        (
                            WorldPointCost::from_breakdown(&mf_b),
                            WorldPointCost::from_breakdown(&ms_b),
                        )
                    };
                    let nom = pn_w.chain_serial(mn_w);
                    let fast = pf_w.chain_serial(mf_w);
                    let slow = ps_w.chain_serial(ms_w);

                    let sw_p =
                        SharedWorldDemand::from_launch(self.ctx, &inv_p, partial, &pn_b, &pf_b, &ps_b);
                    let sw_m =
                        SharedWorldDemand::from_launch(self.ctx, &inv_m, merge, &mn_b, &mf_b, &ms_b);
                    let shared_world = Some(sw_p.combine_serial(
                        sw_m, &pn_w, &pf_w, &ps_w, &mn_w, &mf_w, &ms_w,
                    ));

                    let launch_count = partial
                        .launch_count
                        .max(1)
                        .saturating_add(merge.launch_count.max(1));

                    emit(
                        param,
                        formed.and_then(|l| l.first().copied()),
                        geom,
                        ProjectedCost {
                            nominal: nom,
                            fast,
                            slow,
                            materialized_bytes: internal_bytes,
                            launch_count,
                            hinge: None,
                            shared_world,
                        },
                    );
                }
            }
        }
    }
}

/// Check whether `a` is legally permitted to subsume `b` under Theorem M1f's
/// complete 5-rule Inductive Contextual Dominance contract.
#[allow(clippy::too_many_arguments)]
pub fn can_subsume(
    a: &ProjectedChoice,
    b: &ProjectedChoice,
    space: &FactoredSpace,
    topology: u32,
    group: usize,
    extra_refusals: &[&crate::space::CoupledRefusalKey],
    query_mode: ProjectionQueryMode,
) -> SubsumptionDecision {
    // Fast O(1) non-hinge necessary-condition reject BEFORE comparing heap `BoundaryContract`s!
    if a.cost.hinge.is_none()
        && b.cost.hinge.is_none()
        && (!(a.cost.fast.span_us <= b.cost.fast.span_us
            && a.cost.nominal.span_us <= b.cost.nominal.span_us
            && a.cost.slow.span_us <= b.cost.slow.span_us)
            || a.cost.nominal.service_load.vector_fp32_us
                > b.cost.nominal.service_load.vector_fp32_us
            || a.cost.nominal.service_load.dram_us > b.cost.nominal.service_load.dram_us
            || a.cost.nominal.service_load.occupied_sm_us
                > b.cost.nominal.service_load.occupied_sm_us)
    {
        return SubsumptionDecision::No;
    }

    // Rule 1: Boundary contract equality.
    if a.boundary != b.boundary {
        return SubsumptionDecision::No;
    }

    // Rule 5: Challenger preservation — an excluded incumbent component may
    // NEVER eliminate a non-incumbent challenger!
    match query_mode {
        ProjectionQueryMode::Challenger {
            incumbent_group_key: Some(inc_gk),
            ..
        } => {
            if a.group_exec_key == inc_gk && b.group_exec_key != inc_gk {
                return SubsumptionDecision::No;
            }
        }
        ProjectionQueryMode::Challenger {
            incumbent_group_key: None,
            ..
        } => {
            // When the incumbent's per-axis key is unknown, a single candidate `a`
            // with a distinct `group_exec_key` could itself be the incumbent and
            // cannot unilaterally subsume `b` (2 distinct-key dominators are
            // enforced at the axis projection layer).
            if a.group_exec_key != b.group_exec_key {
                return SubsumptionDecision::No;
            }
        }
        ProjectionQueryMode::Standard | ProjectionQueryMode::FullTies => {}
    }

    // Rule 2a: Driver-certainty transfer.
    // - Driver-certain `a` has no driver refusal world -> transfers certainty to all `b`.
    // - Driver-uncertain `a` can NEVER eliminate driver-certain `b` (since `b` wins in
    //   the world where `a` fails driver formation!).
    // - Driver-uncertain `a` can eliminate driver-uncertain `b` ONLY if they share the
    //   exact same `(code_family, formation_geometry)` (same driver-formation fate,
    //   such as split siblings of one ParametricSplitFamily).
    if !a.is_driver_certain()
        && (b.is_driver_certain()
            || a.code_family != b.code_family
            || a.formation_geometry != b.formation_geometry)
    {
        return SubsumptionDecision::No;
    }

    // Rule 2b: Coupled-refusal & CouplingConstraint completion-support transfer.
    if !space.transfers_coupling_support(
        topology,
        group,
        (a.family_idx, a.param),
        (b.family_idx, b.param),
        extra_refusals,
    ) {
        return SubsumptionDecision::No;
    }

    // Rule 3 & Rule 4: Pointwise dominance + Acyclic strict CanonicalKey tie-break.
    let cost_rel = match compare_projected_cost(&a.cost, &b.cost) {
        PointwiseCostRelation::DoesNotDominate
            if !a.cost.missing().is_empty()
                && a.code_family == b.code_family
                && a.param == b.param
                && exact_cost_fields_eq(&a.cost, &b.cost)
                && a.cost.demand_signature() == b.cost.demand_signature() =>
        {
            // Identical `(code_family, param)` + identical cost & demand signature
            // proves identical unpriced work even under opaque missing flags!
            PointwiseCostRelation::ExactTie
        }
        other => other,
    };
    match cost_rel {
        PointwiseCostRelation::StrictlyDominates => SubsumptionDecision::StrictDominance,
        PointwiseCostRelation::WeaklyDominates => {
            // `a(x) <= b(x)` everywhere and `<` strictly at >= 1 point.
            // If `a` also wins the canonical tie-break at tied points, `a` strictly
            // beats `b` in every world; otherwise `b` stays live for tied worlds.
            if a.canonical_cmp(b) == std::cmp::Ordering::Less {
                SubsumptionDecision::StrictDominance
            } else {
                SubsumptionDecision::No
            }
        }
        PointwiseCostRelation::ExactTie => {
            // Strict total tie-break order forbids mutual elimination!
            if a.canonical_cmp(b) == std::cmp::Ordering::Less {
                SubsumptionDecision::ExactTieSubsumed
            } else {
                SubsumptionDecision::No
            }
        }
        PointwiseCostRelation::DoesNotDominate => SubsumptionDecision::No,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubsumptionDecision {
    No,
    StrictDominance,
    ExactTieSubsumed,
}

/// Project one `(topology, group)` live [`ResidualAxisDomain`] using `pricer`
/// with online Inductive Contextual Dominance (retaining ONLY non-dominated
/// rows even across 4,096-point parametric split streams!).
#[allow(clippy::too_many_arguments)]
pub fn project_axis_uncached<P: ChoicePricer + ?Sized>(
    space: &FactoredSpace,
    topology: u32,
    group: usize,
    axis_domain: &ResidualAxisDomain,
    evidence: &EvidenceStore,
    env: &EvidenceEnvironment,
    pricer: &P,
    query_mode: ProjectionQueryMode,
) -> AxisProjection {
    project_axis_uncached_for_mode(
        space,
        topology,
        group,
        axis_domain,
        evidence,
        env,
        pricer,
        true,
        query_mode,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn project_axis_uncached_for_mode<P: ChoicePricer + ?Sized>(
    space: &FactoredSpace,
    topology: u32,
    group: usize,
    axis_domain: &ResidualAxisDomain,
    evidence: &EvidenceStore,
    env: &EvidenceEnvironment,
    pricer: &P,
    driver_reconcile: bool,
    query_mode: ProjectionQueryMode,
) -> AxisProjection {
    let extra_refusals = evidence.coupled_refusals_for(env, space.template.id);
    let preserve_ties = matches!(query_mode, ProjectionQueryMode::FullTies);
    let template_group = space
        .template
        .topology(topology)
        .map_or(group, |t| t.template_group(group));

    let mut survivors: Vec<ProjectedChoice> = Vec::new();
    let mut total_evaluated = 0usize;
    let mut subsumed_count = 0usize;
    let mut rejected_reasons: Vec<String> = Vec::new();

    for &(family_idx, ref dom) in &axis_domain.entries {
        if dom.is_empty() {
            continue;
        }
        let axis_family = &space.template.groups[template_group].families[family_idx as usize];
        // Precompute family-invariant base execution key ONCE outside the `S` loop!
        let base_exec_key = axis_family.base_group_execution_key();
        pricer.stream_family(
            group,
            family_idx,
            axis_family,
            dom,
            evidence,
            env,
            &mut |param, formed, formation_geometry, cost| {
                total_evaluated += 1;
                insert_streamed_with_contextual_dominance(
                    &mut survivors,
                    family_idx,
                    param,
                    axis_family,
                    base_exec_key,
                    formation_geometry,
                    formed,
                    cost,
                    space,
                    topology,
                    group,
                    &extra_refusals,
                    driver_reconcile,
                    query_mode,
                    preserve_ties,
                    &mut subsumed_count,
                );
            },
            &mut |reason| rejected_reasons.push(reason),
        );
    }

    // Sort surviving non-dominated rows by ascending nominal wall time, then
    // deterministic CanonicalKey order (required by `AxisIntervals` segment tree).
    survivors.sort_by(|a, b| {
        a.cost
            .nominal
            .wall_us()
            .total_cmp(&b.cost.nominal.wall_us())
            .then_with(|| a.canonical_cmp(b))
    });

    AxisProjection {
        topology,
        group,
        rows: survivors,
        total_evaluated,
        subsumed_count,
        rejected_reasons,
    }
}

/// Project one `(topology, group)` axis through the structural [`ProjectionCache`].
#[allow(clippy::too_many_arguments)]
pub fn project_axis_cached<P: ChoicePricer + ?Sized>(
    cache: &mut ProjectionCache,
    space: &FactoredSpace,
    topology: u32,
    group: usize,
    axis_domain: &ResidualAxisDomain,
    evidence: &EvidenceStore,
    env: EvidenceEnvironment,
    bindings: &OccurrenceBindings,
    pricer: &P,
    query_mode: ProjectionQueryMode,
) -> AxisProjection {
    project_axis_cached_with_visibility(
        cache,
        space,
        topology,
        group,
        axis_domain,
        evidence,
        env,
        bindings,
        pricer,
        0,
        query_mode,
    )
}

/// Project one `(topology, group)` axis through the structural [`ProjectionCache`]
/// with an explicit service-visibility digest salt.
#[allow(clippy::too_many_arguments)]
pub fn project_axis_cached_with_visibility<P: ChoicePricer + ?Sized>(
    cache: &mut ProjectionCache,
    space: &FactoredSpace,
    topology: u32,
    group: usize,
    axis_domain: &ResidualAxisDomain,
    evidence: &EvidenceStore,
    env: EvidenceEnvironment,
    bindings: &OccurrenceBindings,
    pricer: &P,
    visibility_salt: u64,
    query_mode: ProjectionQueryMode,
) -> AxisProjection {
    project_axis_cached_for_mode(
        cache,
        space,
        topology,
        group,
        axis_domain,
        evidence,
        env,
        bindings,
        pricer,
        visibility_salt,
        true,
        query_mode,
    )
}

/// Project one `(topology, group)` axis through the structural [`ProjectionCache`]
/// with explicit visibility salt and `driver_reconcile` flag (`false` on Metal /
/// Vulkan / CPU where no driver-residency refusal worlds exist).
#[allow(clippy::too_many_arguments)]
pub fn project_axis_cached_for_mode<P: ChoicePricer + ?Sized>(
    cache: &mut ProjectionCache,
    space: &FactoredSpace,
    topology: u32,
    group: usize,
    axis_domain: &ResidualAxisDomain,
    evidence: &EvidenceStore,
    env: EvidenceEnvironment,
    bindings: &OccurrenceBindings,
    pricer: &P,
    visibility_salt: u64,
    driver_reconcile: bool,
    query_mode: ProjectionQueryMode,
) -> AxisProjection {
    let key = ProjectionCacheKey::build_for_mode(
        space,
        topology,
        group,
        axis_domain,
        evidence,
        env,
        bindings,
        pricer.pricing_law_hash(),
        visibility_salt,
        driver_reconcile,
        query_mode,
    );
    if let Some(hit) = cache.get(&key) {
        return hit.clone();
    }
    let proj = project_axis_uncached_for_mode(
        space,
        topology,
        group,
        axis_domain,
        evidence,
        &env,
        pricer,
        driver_reconcile,
        query_mode,
    );
    cache.insert(key, proj.clone());
    proj
}

/// Zero-alloc fast-path contextual dominance check against an incoming streamed
/// choice BEFORE cloning `BoundaryContract` / `GroupStructuralKey` or hashing
/// `GroupExecutionKey` (critical for 4,096-point parametric split streams!).
#[allow(clippy::too_many_arguments)]
fn insert_streamed_with_contextual_dominance(
    survivors: &mut Vec<ProjectedChoice>,
    family_idx: u32,
    param: ParamBinding,
    axis_family: &AxisFamily,
    base_exec_key: GroupExecutionKey,
    formation_geometry: FormationGeometry,
    formed: Option<FormedKernelResources>,
    cost: ProjectedCost,
    space: &FactoredSpace,
    topology: u32,
    group: usize,
    extra_refusals: &[&crate::space::CoupledRefusalKey],
    driver_reconcile: bool,
    query_mode: ProjectionQueryMode,
    preserve_ties: bool,
    subsumed_count: &mut usize,
) {
    let cand_driver_certain = !driver_reconcile || formed.is_some();
    let is_challenger = matches!(query_mode, ProjectionQueryMode::Challenger { .. });
    let unknown_incumbent_challenger = matches!(
        query_mode,
        ProjectionQueryMode::Challenger {
            incumbent_group_key: None,
            ..
        }
    );
    let cand_exec_key = if is_challenger {
        Some(axis_family.derive_group_execution_key(base_exec_key, param))
    } else {
        None
    };

    let cand_missing = !cost.missing().is_empty();
    let cand_sig = if cand_missing {
        cost.demand_signature()
    } else {
        0
    };

    // 1. Check if any existing survivor legally subsumes this streamed point
    //    WITHOUT cloning `boundary` or `structural_key`!
    //    When `cand_missing` is true, ONLY exact-tie duplicate collapse is
    //    permitted (same `missing` bitmask + proved identical priced AND
    //    unpriced demand via `compare_projected_cost == ExactTie` or identical
    //    `(code_family, param)` + identical cost & `demand_signature`), NEVER
    //    strict/weak dominance or merging distinct unquantified missing work!
    //    Under `Challenger { incumbent_group_key: None }`, retain up to 2
    //    distinct `group_exec_key`s per dominant cost class so the unknown
    //    incumbent component can NEVER erase the true 2nd-best challenger.
    let has_coupling = !space.constraints.is_empty() || !extra_refusals.is_empty();
    let mut first_distinct_dom: Option<GroupExecutionKey> = None;
    for idx in 0..survivors.len() {
        let existing = &mut survivors[idx];
        if existing.cost.hinge.is_none()
            && cost.hinge.is_none()
            && (!(existing.cost.fast.span_us <= cost.fast.span_us
                && existing.cost.nominal.span_us <= cost.nominal.span_us
                && existing.cost.slow.span_us <= cost.slow.span_us)
                || existing.cost.nominal.service_load.vector_fp32_us
                    > cost.nominal.service_load.vector_fp32_us
                || existing.cost.nominal.service_load.dram_us > cost.nominal.service_load.dram_us
                || existing.cost.nominal.service_load.occupied_sm_us
                    > cost.nominal.service_load.occupied_sm_us)
        {
            continue;
        }
        let same_family = existing.family_idx == family_idx;
        if !same_family && existing.boundary != axis_family.boundary {
            continue;
        }
        if let ProjectionQueryMode::Challenger {
            incumbent_group_key: Some(inc_gk),
            ..
        } = query_mode
        {
            if existing.group_exec_key == inc_gk && cand_exec_key != Some(inc_gk) {
                continue;
            }
        }
        if !existing.is_driver_certain()
            && (cand_driver_certain
                || existing.formation_geometry != formation_geometry
                || (!same_family && existing.code_family != axis_family.code_family))
        {
            continue;
        }
        if has_coupling
            && !space.transfers_coupling_support(
                topology,
                group,
                (existing.family_idx, existing.param),
                (family_idx, param),
                extra_refusals,
            )
        {
            continue;
        }
        let cost_rel = match compare_projected_cost(&existing.cost, &cost) {
            PointwiseCostRelation::DoesNotDominate
                if cand_missing
                    && existing.code_family == axis_family.code_family
                    && existing.param == param
                    && exact_cost_fields_eq(&existing.cost, &cost)
                    && existing.cost.demand_signature() == cand_sig =>
            {
                PointwiseCostRelation::ExactTie
            }
            other => other,
        };
        let decision = match cost_rel {
            PointwiseCostRelation::StrictlyDominates => SubsumptionDecision::StrictDominance,
            PointwiseCostRelation::WeaklyDominates => {
                let canon_lt = if same_family {
                    existing.param < param
                } else {
                    existing
                        .structural_key
                        .cmp(&axis_family.structural_key)
                        .then_with(|| existing.param.cmp(&param))
                        .then_with(|| existing.family_idx.cmp(&family_idx))
                        == std::cmp::Ordering::Less
                };
                if canon_lt {
                    SubsumptionDecision::StrictDominance
                } else {
                    SubsumptionDecision::No
                }
            }
            PointwiseCostRelation::ExactTie => {
                let canon_lt = if same_family {
                    existing.param < param
                } else {
                    existing
                        .structural_key
                        .cmp(&axis_family.structural_key)
                        .then_with(|| existing.param.cmp(&param))
                        .then_with(|| existing.family_idx.cmp(&family_idx))
                        == std::cmp::Ordering::Less
                };
                if canon_lt {
                    SubsumptionDecision::ExactTieSubsumed
                } else {
                    SubsumptionDecision::No
                }
            }
            PointwiseCostRelation::DoesNotDominate => SubsumptionDecision::No,
        };
        if decision == SubsumptionDecision::No {
            continue;
        }

        if unknown_incumbent_challenger && Some(existing.group_exec_key) != cand_exec_key {
            match first_distinct_dom {
                None => {
                    first_distinct_dom = Some(existing.group_exec_key);
                    continue;
                }
                Some(prev_gk) if prev_gk == existing.group_exec_key => {
                    continue;
                }
                Some(_) => {
                    // Two distinct `group_exec_key`s both legally subsume this
                    // candidate, so at least one is non-incumbent.
                    *subsumed_count += 1;
                    return;
                }
            }
        }

        if decision == SubsumptionDecision::ExactTieSubsumed && preserve_ties {
            existing.twins.push(TwinWitness {
                family_idx,
                param,
                structural_key: axis_family.structural_key.clone(),
                group_exec_key: cand_exec_key.unwrap_or_else(|| {
                    axis_family.derive_group_execution_key(base_exec_key, param)
                }),
            });
        }
        *subsumed_count += 1;
        if idx > 0 && !unknown_incumbent_challenger {
            survivors.swap(0, idx);
        }
        return;
    }

    // Only materialize a full `ProjectedChoice` when the point actually survives!
    let mut candidate = ProjectedChoice {
        family_idx,
        param,
        code_family: axis_family.code_family,
        boundary: axis_family.boundary.clone(),
        structural_key: axis_family.structural_key.clone(),
        group_exec_key: cand_exec_key
            .unwrap_or_else(|| axis_family.derive_group_execution_key(base_exec_key, param)),
        formation_geometry,
        formed,
        driver_certain: cand_driver_certain,
        cost,
        twins: Vec::new(),
    };

    // 2. Evict any existing survivors legally subsumed by `candidate`
    //    (for `cand_missing`, `can_subsume` only ever permits `ExactTieSubsumed`!).
    let mut i = 0;
    if unknown_incumbent_challenger {
        while i < survivors.len() {
            let dec = can_subsume(
                &candidate,
                &survivors[i],
                space,
                topology,
                group,
                extra_refusals,
                ProjectionQueryMode::Standard,
            );
            if dec == SubsumptionDecision::No {
                i += 1;
                continue;
            }
            let same_exec = candidate.group_exec_key == survivors[i].group_exec_key;
            let has_second_dom = same_exec
                || survivors.iter().enumerate().any(|(j, other)| {
                    j != i
                        && other.group_exec_key != candidate.group_exec_key
                        && can_subsume(
                            other,
                            &survivors[i],
                            space,
                            topology,
                            group,
                            extra_refusals,
                            ProjectionQueryMode::Standard,
                        ) != SubsumptionDecision::No
                });
            if has_second_dom {
                survivors.swap_remove(i);
                *subsumed_count += 1;
            } else {
                i += 1;
            }
        }
    } else {
        while i < survivors.len() {
            match can_subsume(
                &candidate,
                &survivors[i],
                space,
                topology,
                group,
                extra_refusals,
                query_mode,
            ) {
                SubsumptionDecision::StrictDominance => {
                    survivors.swap_remove(i);
                    *subsumed_count += 1;
                }
                SubsumptionDecision::ExactTieSubsumed => {
                    let removed = survivors.swap_remove(i);
                    if preserve_ties {
                        candidate.twins.push(TwinWitness {
                            family_idx: removed.family_idx,
                            param: removed.param,
                            structural_key: removed.structural_key,
                            group_exec_key: removed.group_exec_key,
                        });
                        candidate.twins.extend(removed.twins);
                    }
                    *subsumed_count += 1;
                }
                SubsumptionDecision::No => {
                    i += 1;
                }
            }
        }
    }

    survivors.push(candidate);
}
