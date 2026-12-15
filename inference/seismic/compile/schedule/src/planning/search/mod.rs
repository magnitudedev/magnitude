//! Single-owner exact partition and joint-coupling search engine
//! (`seismic_schedule::planning::search`).
//!
//! Unifies `partition.rs` order-ideal search and `joint_search.rs` S5 factored
//! max-plus pullback under:
//! - ONE discrete separator state ([`UnifiedCutInterface`]) carrying live
//!   producer interfaces, shape predicates, `F2` loaded driver revisions,
//!   per-prefix [`WorkEnvelopeClass`](crate::planning::partition::calibrated::WorkEnvelopeClass),
//!   coupled opening/staging state ([`CouplingState`]), and response-regime
//!   invariance ([`ResponseRegimeState`]).
//! - ONE exact objective law: `JacksonWallBound(P) + terminal_setup_us(coupling(P))`.
//! - Selectable exact execution strategies ([`strategy::ExecutionPlan`]):
//!   - [`backward_bounds`]: outward-rounded `f64` interval backward `D[i, j]`
//!     max-plus difference-bound dominance strictly preserving 2D Jackson
//!     `PrefixServiceProfile::orthant_2d_covered_by`.
//!   - [`transfer`]: repeated-block associative transfer squaring (`WitnessTree`)
//!     and 4-state slot-mask DP.
//!   - [`dfs_bnb`]: stack-safe `O(w)`-RAM iterative DFS exact branch-and-bound
//!     with reverse-topological `FormationFloor` suffix bounds and seamless
//!     mid-DP spill-to-DFS handoff.
//!   - `S5MaxPlusPullback`: exact backward max-plus pullback + verified
//!     `RayCoverCertificate`s when `S5Eligibility` holds.
//!
//! Inviolable contract: zero heuristics, zero beam limits, zero time budgets,
//! and zero silent approximations.

pub mod backward_bounds;
pub mod dfs_bnb;
pub mod strategy;
pub mod transfer;

use std::hash::{Hash, Hasher};

use crate::planner::makespan::PortIncidenceSufficientState;
use crate::planner::{DeviceServiceLoad, FormedKernelResources};
use crate::planning::collective::{
    CollectiveImplementation, CollectiveTarget, CollectiveTransport, CudaExchange,
};
use crate::planning::joint_search::{JointCouplingConfig, JointOpeningPolicy};
use crate::planning::partition::{PartitionError, PrefixShapePredicate, RegionPrice};

/// Borrowed view of the order-ideal cut DAG (`ideals::Cuts`) passed into
/// `search/` submodules without coupling module visibility to `ideals.rs`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CutGraphView<'a> {
    pub(crate) incoming: &'a [Vec<(usize, usize)>],
    pub(crate) order: &'a [usize],
    pub(crate) retire: &'a [Vec<usize>],
}

/// 12 base additive device services plus 4 exact linear shared-workgroup axes
/// (`smem+dram`, `smem+l2`, `smem+ws`, `smem+lsu`) lifted from
/// `DeviceServiceLoad::serialize_workgroup`.
pub(crate) const BASE_SERVICE_COUNT: usize = 12;
pub(crate) const LIFTED_SERVICE_COUNT: usize = 16;

/// Exact linear decomposition of [`DeviceServiceLoad`] into 12 base additive
/// services plus 4 lifted shared-workgroup axes (`smem+dram`, `smem+l2`,
/// `smem+ws`, `smem+lsu`).
#[inline]
pub(crate) fn lifted_service_components(load: DeviceServiceLoad) -> [f64; LIFTED_SERVICE_COUNT] {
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
        load.group_issue_us,
        load.fma_wave_us,
        load.smem_us + load.dram_us,
        load.smem_us + load.l2_us,
        load.smem_us + load.working_set_us,
        load.smem_us + load.lsu_us,
    ]
}

/// Zero out certified-hidden base service axes on a [`DeviceServiceLoad`]
/// before delegating to exact `PrefixServiceProfile::prefix_covered_by`
/// (`orthant_2d_covered_by`) on all remaining non-hidden axes.
#[inline]
pub(crate) fn mask_hidden_service_axes(
    mut load: DeviceServiceLoad,
    hidden_base: &[bool; BASE_SERVICE_COUNT],
) -> DeviceServiceLoad {
    if hidden_base[0] {
        load.vector_fp32_us = 0.0;
    }
    if hidden_base[1] {
        load.scalar_us = 0.0;
    }
    if hidden_base[2] {
        load.matrix_fp_us = 0.0;
    }
    if hidden_base[3] {
        load.matrix_s8_us = 0.0;
    }
    if hidden_base[4] {
        load.dram_us = 0.0;
    }
    if hidden_base[5] {
        load.l2_us = 0.0;
    }
    if hidden_base[6] {
        load.working_set_us = 0.0;
    }
    if hidden_base[7] {
        load.smem_us = 0.0;
    }
    if hidden_base[8] {
        load.lsu_us = 0.0;
    }
    if hidden_base[9] {
        load.occupied_sm_us = 0.0;
    }
    if hidden_base[10] {
        load.group_issue_us = 0.0;
    }
    if hidden_base[11] {
        load.fma_wave_us = 0.0;
    }
    load
}

/// Unified discrete separator for coupled multi-rank openings and shared
/// host-staging / bulk backing capacity.
///
/// When `config.joint_coupling` is `None`, every prefix stays at
/// `CouplingState::default()` (`opening = None, peak_staging_bytes = 0`),
/// adding zero branching overhead to single-device search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CouplingState {
    /// Interned communicator opening index (`None` before the first exchange).
    pub opening: Option<usize>,
    /// Running peak host-staging / bulk backing bytes across exchanges and
    /// directed hop leases along the prefix.
    pub peak_staging_bytes: u64,
}

#[inline]
fn canonical_f64_bits(x: f64) -> u64 {
    if x.is_nan() {
        0x7ff8_0000_0000_0000u64
    } else if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Continuation-affecting response-regime invariants retained on every cut
/// separator so dominance and transfer composition never equate prefixes whose
/// future response laws differ (including `serialize_workgroup`, working-set
/// extrapolation, and exact [`PortIncidenceSufficientState`]).
#[derive(Clone, Debug, Default)]
pub struct ResponseRegimeState {
    /// Whether any launch or transfer in this prefix activated shared
    /// workgroup/memory serialization (`DeviceServiceLoad::serialize_workgroup`).
    pub serialize_workgroup: bool,
    /// Whether working-set response entered endpoint extrapolation.
    pub extrapolated_working_set: bool,
    /// Retained exact physical port-incidence sufficient state across the cut
    /// (per-port accumulated service floors, per-live-output visibility release
    /// intervals, physical port incidence sets, and arbitration observation).
    pub port_incidence: PortIncidenceSufficientState,
}

impl PartialEq for ResponseRegimeState {
    fn eq(&self, other: &Self) -> bool {
        if self.serialize_workgroup != other.serialize_workgroup
            || self.extrapolated_working_set != other.extrapolated_working_set
            || self.port_incidence.arbitration_observed != other.port_incidence.arbitration_observed
            || self.port_incidence.live_ports != other.port_incidence.live_ports
            || self.port_incidence.port_loads_us.len() != other.port_incidence.port_loads_us.len()
            || self.port_incidence.live_release_intervals_us.len()
                != other.port_incidence.live_release_intervals_us.len()
        {
            return false;
        }
        let loads_eq = self
            .port_incidence
            .port_loads_us
            .iter()
            .zip(other.port_incidence.port_loads_us.iter())
            .all(|((kp, vp), (ko, vo))| kp == ko && canonical_f64_bits(*vp) == canonical_f64_bits(*vo));
        if !loads_eq {
            return false;
        }
        self.port_incidence
            .live_release_intervals_us
            .iter()
            .zip(other.port_incidence.live_release_intervals_us.iter())
            .all(|(&(a0, a1), &(b0, b1))| {
                canonical_f64_bits(a0) == canonical_f64_bits(b0)
                    && canonical_f64_bits(a1) == canonical_f64_bits(b1)
            })
    }
}

impl Eq for ResponseRegimeState {}

impl Hash for ResponseRegimeState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.serialize_workgroup.hash(state);
        self.extrapolated_working_set.hash(state);
        self.port_incidence.arbitration_observed.hash(state);
        self.port_incidence.port_loads_us.len().hash(state);
        for (port, &load) in &self.port_incidence.port_loads_us {
            port.hash(state);
            canonical_f64_bits(load).hash(state);
        }
        self.port_incidence.live_release_intervals_us.len().hash(state);
        for &(lo, hi) in &self.port_incidence.live_release_intervals_us {
            canonical_f64_bits(lo).hash(state);
            canonical_f64_bits(hi).hash(state);
        }
        self.port_incidence.live_ports.hash(state);
    }
}

impl ResponseRegimeState {
    #[inline]
    pub fn from_load(
        load: DeviceServiceLoad,
        port_incidence: PortIncidenceSufficientState,
    ) -> Self {
        Self {
            serialize_workgroup: load.serialize_workgroup,
            extrapolated_working_set: load.extrapolated_working_set,
            port_incidence,
        }
    }

    #[inline]
    pub fn compatible_for_dominance(&self, other: &Self) -> bool {
        (!self.serialize_workgroup || other.serialize_workgroup)
            && self.extrapolated_working_set == other.extrapolated_working_set
            && self.port_incidence.dominates(&other.port_incidence)
    }
}

/// Single authoritative discrete separator key at an order-ideal cut `I`.
///
/// Guarantees sufficiency for EVERY legal continuation under the exact same
/// response law:
/// - live wire/publication interfaces,
/// - accumulated shape guard predicates,
/// - `F2` loaded driver resource revisions,
/// - work-envelope / pricing class,
/// - coupled communicator opening & peak staging state,
/// - active response-regime / port-interference state.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct UnifiedCutInterface<P> {
    pub live_producers: Vec<P>,
    pub shape_predicate: PrefixShapePredicate,
    pub loaded_revisions: Option<Vec<Option<FormedKernelResources>>>,
    pub coupling: CouplingState,
    pub response_regime: ResponseRegimeState,
}

/// Exact execution backend chosen by [`strategy::select_execution_plan`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExactStrategyUsed {
    /// Standard order-ideal DP with componentwise/calibrated dominance.
    #[default]
    OrderIdealDp,
    /// Order-ideal DP accelerated by outward-rounded backward `D[i, j]`
    /// max-plus difference-bound dominance (preserving exact 2D Jackson cuts).
    OrderIdealDpWithDiffBounds,
    /// Coupled exact S5 max-plus pullback + verified `RayCoverCertificate`s.
    S5MaxPlusPullback,
    /// Repeated articulation-block associative transfer squaring (`WitnessTree`).
    RepeatedBlockTransfer,
    /// Stack-safe `O(w)`-RAM iterative DFS exact Branch-and-Bound with
    /// reverse-topological `FormationFloor` suffix bounds.
    OOfWRamDfsBnB,
    /// Order-ideal DP that exceeded `target_table_bytes` mid-search and
    /// spilled its open frontier seamlessly into `O(w)`-RAM DFS exact BnB
    /// with zero dropped states.
    OrderIdealDpSpilledToDfsBnB,
}

/// Execution configuration controlling ONLY *how* the exact search runs (memory
/// layout vs streaming recomputation). Never caps beams, never sets timeouts,
/// and never approximates the optimum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchExecutionConfig {
    /// Soft RAM target for tabulated DP / transfer matrices (default: 64 MiB).
    /// Exceeding this threshold NEVER aborts or approximates — open work spills
    /// seamlessly into stack-safe `O(w)`-RAM DFS exact Branch-and-Bound.
    pub target_table_bytes: usize,
    /// Enable backward `D[i, j]` max-plus difference-bound dominance (default: true).
    pub enable_diff_bounds: bool,
    /// Enable repeated-block associative transfer squaring when structurally
    /// certified (default: true).
    pub enable_transfer_squaring: bool,
}

impl Default for SearchExecutionConfig {
    fn default() -> Self {
        Self {
            target_table_bytes: 64 * 1024 * 1024,
            enable_diff_bounds: true,
            enable_transfer_squaring: true,
        }
    }
}

impl SearchExecutionConfig {
    /// Construct a low-RAM execution config that forces `O(w)`-RAM DFS BnB
    /// (at `0`) or mid-DP spill-to-DFS (at a small non-zero byte budget).
    pub fn with_target_table_bytes(target_table_bytes: usize) -> Self {
        Self {
            target_table_bytes,
            ..Self::default()
        }
    }
}

/// Auditable receipt of exact search execution attached to
/// [`GlobalPartitionSearchResult`](crate::planning::partition::GlobalPartitionSearchResult).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionReceipt {
    pub strategy_used: ExactStrategyUsed,
    /// Invariant: MUST be `true` for every `SearchObjective::Optimize` result.
    pub zero_approximations: bool,
    pub states_generated: usize,
    pub pruned_by_componentwise: usize,
    pub pruned_by_diff_bounds: usize,
    pub pruned_by_formation_floor: usize,
    pub pruned_by_s5_quotient: usize,
    pub peak_live_states: usize,
    pub peak_table_bytes: usize,
    pub spilled_to_dfs: bool,
    pub distinct_templates_solved: usize,
    pub blocks_composed: usize,
    pub separator_treewidth_bound: usize,
    pub separator_clique_lower_bound: usize,
}

/// Single authoritative registry for coupled communicator openings, capacity
/// limits, and terminal setup latency (`opening_setup_us + staging_setup_us_per_byte * peak`).
#[derive(Clone, Debug)]
pub(crate) struct CouplingContext {
    targets: Vec<CollectiveTarget>,
    policies: Vec<Option<JointOpeningPolicy>>,
    pub(crate) pinned_opening_id: Option<usize>,
    pub(crate) max_host_staging_bytes: Option<u64>,
}

impl CouplingContext {
    pub(crate) fn from_config(config: &JointCouplingConfig) -> Self {
        let mut ctx = Self {
            targets: Vec::new(),
            policies: Vec::new(),
            pinned_opening_id: None,
            max_host_staging_bytes: config.max_host_staging_bytes,
        };
        for policy in &config.opening_policies {
            let id = ctx.intern_opening(&policy.target);
            ctx.policies[id] = Some(policy.clone());
        }
        if let Some(pinned) = &config.pinned_opening {
            ctx.pinned_opening_id = Some(ctx.intern_opening(pinned));
        }
        ctx
    }

    pub(crate) fn intern_opening(&mut self, target: &CollectiveTarget) -> usize {
        if let Some(pos) = self.targets.iter().position(|t| t.same_opening(target)) {
            return pos;
        }
        let id = self.targets.len();
        self.targets.push(target.clone());
        self.policies.push(None);
        id
    }

    pub(crate) fn opening_max_staging(&self, id: usize) -> Option<u64> {
        self.policies[id]
            .as_ref()
            .and_then(|p| p.max_staging_bytes)
    }

    /// Extract `(opening_id, staging_bytes)` for one region alternative.
    pub(crate) fn price_coupling_delta(&mut self, price: &RegionPrice) -> (Option<usize>, u64) {
        let mut opening_id = None;
        let mut staging_bytes = 0u64;
        if let Some(exchange) = &price.exchange {
            opening_id = Some(self.intern_opening(exchange.target()));
            let uses_host_or_bulk_staging = matches!(
                exchange.algorithm(),
                CollectiveImplementation::CudaAllReduce(CudaExchange::Bulk)
                    | CollectiveImplementation::HostRankOrder
            ) || (matches!(
                exchange.algorithm(),
                CollectiveImplementation::CudaWholeStep(_)
            ) && exchange.transport() == CollectiveTransport::HostStaged);
            if uses_host_or_bulk_staging {
                staging_bytes = staging_bytes.max(exchange.payload_bytes());
            }
        }
        (opening_id, staging_bytes)
    }

    /// Advance `CouplingState` across one transition, checking opening
    /// consistency, pinned opening, global staging cap, and per-opening cap.
    /// Returns `None` if the transition violates any coupling constraint.
    pub(crate) fn advance(
        &self,
        current: CouplingState,
        alt_opening: Option<usize>,
        alt_staging: u64,
        completes_plan: bool,
    ) -> Option<CouplingState> {
        let next_opening = match (current.opening, alt_opening) {
            (Some(prev), Some(curr)) if prev != curr => return None,
            (Some(prev), _) => Some(prev),
            (None, curr) => curr,
        };
        if let Some(pin) = self.pinned_opening_id {
            if let Some(op) = next_opening {
                if op != pin {
                    return None;
                }
            } else if completes_plan {
                return None;
            }
        }
        let next_peak = current.peak_staging_bytes.max(alt_staging);
        if let Some(global_cap) = self.max_host_staging_bytes {
            if next_peak > global_cap {
                return None;
            }
        }
        if let Some(op_id) = next_opening {
            if let Some(op_cap) = self.opening_max_staging(op_id) {
                if next_peak > op_cap {
                    return None;
                }
            }
        }
        Some(CouplingState {
            opening: next_opening,
            peak_staging_bytes: next_peak,
        })
    }

    /// Terminal opening + staging setup latency in microseconds added once to
    /// `JacksonWallBound(P)` at cut `n`.
    pub(crate) fn terminal_setup_us(&self, state: CouplingState) -> Result<f64, PartitionError> {
        let Some(id) = state.opening else {
            return Ok(0.0);
        };
        let Some(policy) = &self.policies[id] else {
            return Ok(0.0);
        };
        let total =
            policy.opening_setup_us + policy.staging_setup_us_per_byte * (state.peak_staging_bytes as f64);
        if !total.is_finite() || total < 0.0 {
            return Err(PartitionError::InvalidProposal {
                detail: format!("non-finite terminal setup latency {total} us"),
            });
        }
        // Validate picosecond representability identically to S5.
        let _ = crate::planning::joint_search::us_to_ps(total)?;
        Ok(total)
    }

    /// Minimum possible terminal setup latency across all legal completions
    /// reachable from `state` (monotone lower bound for DFS-BnB pruning).
    pub(crate) fn min_terminal_setup_us(&self, state: CouplingState) -> f64 {
        if state.opening.is_some() {
            self.terminal_setup_us(state).unwrap_or(0.0)
        } else if let Some(pin) = self.pinned_opening_id {
            self.policies[pin]
                .as_ref()
                .map_or(0.0, |p| p.opening_setup_us)
        } else {
            0.0
        }
    }
}

/// One additive service event with exact release head `head_us`, delivery tail
/// `tail_us`, and additive service load `load` for M3b 2D Jackson equivalence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacksonCutEvent {
    pub head_us: f64,
    pub tail_us: f64,
    pub load: DeviceServiceLoad,
}

/// Conservative interval service event for certifying M3b 2D Jackson equivalence
/// across all legal choices in an alternative envelope without Cartesian expansion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacksonIntervalEvent {
    pub head_lo: f64,
    pub head_hi: f64,
    pub tail_lo: f64,
    pub tail_hi: f64,
    pub load_lo: DeviceServiceLoad,
    pub load_hi: DeviceServiceLoad,
}

/// Exact M3b 1D-vs-2D Jackson agreement evaluation on one world/outcome.
///
/// Let `W_r(h, t)` be the total additive service mass on axis `r` over events
/// with `head >= h` AND `tail >= t`, and
/// `J_1 = max(span, max_{r, h} (h + W_r(h, 0)))`.
/// Exact 1D == 2D Jackson agreement holds **if and only if**
/// `W_r(h, t) <= J_1 - h - t` (equivalently `h + W_r(h, t) + t <= J_1`)
/// for every additive service axis `r` and every supported non-empty joint cut
/// `(h, t)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jackson2DAgreement {
    pub j1_us: f64,
    pub j2_us: f64,
    pub exact_agreement: bool,
}

/// Evaluate exact M3b 1D-vs-2D Jackson agreement on `events` with critical path `span_us`.
pub fn check_2d_jackson_agreement(
    span_us: f64,
    events: &[JacksonCutEvent],
) -> Jackson2DAgreement {
    if !span_us.is_finite() || span_us < 0.0 {
        return Jackson2DAgreement {
            j1_us: f64::INFINITY,
            j2_us: f64::INFINITY,
            exact_agreement: false,
        };
    }
    let any_serialize = events.iter().any(|e| e.load.serialize_workgroup);
    let axis_count = if any_serialize {
        LIFTED_SERVICE_COUNT
    } else {
        BASE_SERVICE_COUNT
    };
    let mut heads: Vec<f64> = Vec::with_capacity(events.len());
    let mut tails: Vec<f64> = Vec::with_capacity(events.len());
    let mut comps: Vec<[f64; LIFTED_SERVICE_COUNT]> = Vec::with_capacity(events.len());
    for ev in events {
        if !ev.head_us.is_finite() || !ev.tail_us.is_finite() {
            return Jackson2DAgreement {
                j1_us: f64::INFINITY,
                j2_us: f64::INFINITY,
                exact_agreement: false,
            };
        }
        heads.push(ev.head_us);
        tails.push(ev.tail_us);
        comps.push(lifted_service_components(ev.load));
    }
    heads.sort_by(f64::total_cmp);
    heads.dedup_by(|a, b| a.to_bits() == b.to_bits());
    tails.sort_by(f64::total_cmp);
    tails.dedup_by(|a, b| a.to_bits() == b.to_bits());

    // J_1 = max(span, max_{r, h} (h + W_r(h, 0))).
    let mut j1_us = span_us;
    for r in 0..axis_count {
        for &h in &heads {
            let mut w_h0 = 0.0f64;
            for (ev, c) in events.iter().zip(&comps) {
                if ev.head_us >= h && c[r] > 0.0 {
                    w_h0 += c[r];
                }
            }
            if w_h0 > 0.0 {
                j1_us = j1_us.max(h + w_h0);
            }
        }
    }

    // Exact 2D condition: W_r(h, t) <= J_1 - h - t for every supported non-empty (h, t).
    let mut j2_us = j1_us;
    let mut exact_agreement = true;
    for r in 0..axis_count {
        for &h in &heads {
            for &t in &tails {
                let mut w_ht = 0.0f64;
                for (ev, c) in events.iter().zip(&comps) {
                    if ev.head_us >= h && ev.tail_us >= t && c[r] > 0.0 {
                        w_ht += c[r];
                    }
                }
                if w_ht > 0.0 {
                    let cut_val = h + w_ht + t;
                    if cut_val > j2_us {
                        j2_us = cut_val;
                    }
                    // Check exact M3b inequality `W_r(h, t) <= J_1 - h - t`.
                    if w_ht > (j1_us - h - t) || cut_val > j1_us {
                        exact_agreement = false;
                    }
                }
            }
        }
    }

    Jackson2DAgreement {
        j1_us,
        j2_us,
        exact_agreement,
    }
}

/// Sound interval-envelope M3b 1D-vs-2D Jackson agreement certificate over a
/// set of [`JacksonIntervalEvent`]s.
///
/// Reduces identically to [`check_2d_jackson_agreement`] when every event has
/// `head_lo == head_hi`, `tail_lo == tail_hi`, and `load_lo == load_hi`.
/// Returns `true` ONLY when every feasible choice in the interval family is
/// certified to satisfy `W_r(h, t) <= J_1 - h - t`.
pub fn check_2d_jackson_interval_agreement(
    span_lo: f64,
    events: &[JacksonIntervalEvent],
) -> bool {
    if !span_lo.is_finite() || span_lo < 0.0 {
        return false;
    }
    let any_serialize = events
        .iter()
        .any(|e| e.load_lo.serialize_workgroup || e.load_hi.serialize_workgroup);
    let axis_count = if any_serialize {
        LIFTED_SERVICE_COUNT
    } else {
        BASE_SERVICE_COUNT
    };

    let mut heads_lo = Vec::with_capacity(events.len());
    let mut heads_hi = Vec::with_capacity(events.len());
    let mut tails_hi = Vec::with_capacity(events.len());
    let mut comps_lo = Vec::with_capacity(events.len());
    let mut comps_hi = Vec::with_capacity(events.len());
    for ev in events {
        if !ev.head_lo.is_finite()
            || !ev.head_hi.is_finite()
            || !ev.tail_lo.is_finite()
            || !ev.tail_hi.is_finite()
        {
            return false;
        }
        heads_lo.push(ev.head_lo);
        heads_hi.push(ev.head_hi);
        tails_hi.push(ev.tail_hi);
        comps_lo.push(lifted_service_components(ev.load_lo));
        comps_hi.push(lifted_service_components(ev.load_hi));
    }
    heads_lo.sort_by(f64::total_cmp);
    heads_lo.dedup_by(|a, b| a.to_bits() == b.to_bits());
    heads_hi.sort_by(f64::total_cmp);
    heads_hi.dedup_by(|a, b| a.to_bits() == b.to_bits());
    tails_hi.sort_by(f64::total_cmp);
    tails_hi.dedup_by(|a, b| a.to_bits() == b.to_bits());

    // Certified lower bound on J_1 across all worlds in the interval family.
    let mut j1_lo = span_lo;
    for r in 0..axis_count {
        for &h in &heads_lo {
            let mut w_lo = 0.0f64;
            for (ev, c) in events.iter().zip(&comps_lo) {
                if ev.head_lo >= h && c[r] > 0.0 {
                    w_lo += c[r];
                }
            }
            if w_lo > 0.0 {
                j1_lo = j1_lo.max(h + w_lo);
            }
        }
    }

    // Check worst-case supported non-empty 2D cut `(h, t)` against `j1_lo`.
    for r in 0..axis_count {
        for &h in &heads_hi {
            for &t in &tails_hi {
                let mut w_hi = 0.0f64;
                for (ev, c) in events.iter().zip(&comps_hi) {
                    if ev.head_hi >= h && ev.tail_hi >= t && c[r] > 0.0 {
                        if !c[r].is_finite() {
                            return false;
                        }
                        w_hi += c[r];
                    }
                }
                if w_hi > 0.0 {
                    let cut_hi = h + w_hi + t;
                    if !cut_hi.is_finite() || w_hi > (j1_lo - h - t) || cut_hi > j1_lo {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Structural eligibility predicate determining whether exact `S5` max-plus
/// pullback (`solve_production_joint_partition`) is sound and applicable for
/// the current search problem.
///
/// Gated strictly on the exact M3b 2D Jackson condition
/// `W_r(h, t) <= J_1 - h - t` for every supported non-empty joint cut `(h, t)`
/// per world and per promised outcome — never a topology-only criterion.
///
/// When `false`, coupled search runs through the unified `OrderIdealDpWithDiffBounds`
/// or `OOfWRamDfsBnB` backend carrying [`CouplingState`] and
/// [`PortIncidenceSufficientState`] directly in [`UnifiedCutInterface`] — never
/// hard-failing on `PendingFormation`, `GUARDED_WORK`, `CACHE_REUSE`, or
/// varying/envelope rates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S5Eligibility {
    pub eligible: bool,
    pub has_pending_formation: bool,
    pub has_non_point_or_varying_rates: bool,
    pub has_2d_jackson_divergence_risk: bool,
}

impl S5Eligibility {
    pub fn evaluate(
        has_coupling: bool,
        is_optimize: bool,
        has_pending_formation: bool,
        has_non_point_or_varying_rates: bool,
        has_2d_jackson_divergence_risk: bool,
    ) -> Self {
        let eligible = has_coupling
            && is_optimize
            && !has_pending_formation
            && !has_non_point_or_varying_rates
            && !has_2d_jackson_divergence_risk;
        Self {
            eligible,
            has_pending_formation,
            has_non_point_or_varying_rates,
            has_2d_jackson_divergence_risk,
        }
    }

    /// Evaluate `S5Eligibility` directly from concrete `(span_us, events)` using
    /// the exact M3b 2D Jackson condition `W_r(h, t) <= J_1 - h - t`.
    pub fn evaluate_from_events(
        has_coupling: bool,
        is_optimize: bool,
        has_pending_formation: bool,
        has_non_point_or_varying_rates: bool,
        span_us: f64,
        events: &[JacksonCutEvent],
    ) -> Self {
        let agreement = check_2d_jackson_agreement(span_us, events);
        Self::evaluate(
            has_coupling,
            is_optimize,
            has_pending_formation,
            has_non_point_or_varying_rates,
            !agreement.exact_agreement,
        )
    }
}

#[cfg(test)]
mod m3b_search_tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    /// M3b fork-join diamond `{0, 1} -> 2`: identical topology with port weight
    /// `1.0` vs `0.5` proves `S5Eligibility` MUST be gated on the exact 2D
    /// Jackson condition `W_r(h, t) <= J_1 - h - t`, NEVER topology alone.
    #[test]
    fn m3b_fork_join_diamond_2d_jackson_s5_gate_distinguishes_weight_1_vs_half() {
        // Diamond `{0, 1} -> 2`, unit durations:
        //   node 0: head = 0, tail = 1, load = w
        //   node 1: head = 0, tail = 1, load = w
        //   node 2: head = 1, tail = 0, load = 0
        //   span = 2.0
        let make_events = |w: f64| -> Vec<JacksonCutEvent> {
            let mut branch_load = DeviceServiceLoad::default();
            branch_load.dram_us = w;
            vec![
                JacksonCutEvent {
                    head_us: 0.0,
                    tail_us: 1.0,
                    load: branch_load,
                },
                JacksonCutEvent {
                    head_us: 0.0,
                    tail_us: 1.0,
                    load: branch_load,
                },
                JacksonCutEvent {
                    head_us: 1.0,
                    tail_us: 0.0,
                    load: DeviceServiceLoad::default(),
                },
            ]
        };

        // Case A: port weight 1.0
        //   J_1 = max(2.0, 0 + 2.0) = 2.0
        //   Joint cut (h=0, t=1): W(0, 1) = 2.0 > J_1 - 0 - 1 = 1.0  =>  J_2 = 3.0 != J_1
        let events_heavy = make_events(1.0);
        let agr_heavy = check_2d_jackson_agreement(2.0, &events_heavy);
        assert_eq!(agr_heavy.j1_us, 2.0);
        assert_eq!(agr_heavy.j2_us, 3.0);
        assert!(!agr_heavy.exact_agreement);
        let elig_heavy = S5Eligibility::evaluate_from_events(true, true, false, false, 2.0, &events_heavy);
        assert!(elig_heavy.has_2d_jackson_divergence_risk);
        assert!(
            !elig_heavy.eligible,
            "fork-join diamond with w=1.0 violates W(0,1) <= J_1 - h - t and MUST NOT be S5-eligible"
        );

        // Case B: identical `{0, 1} -> 2` topology with port weight 0.5
        //   J_1 = max(2.0, 0 + 1.0) = 2.0
        //   Joint cut (h=0, t=1): W(0, 1) = 1.0 <= J_1 - 0 - 1 = 1.0  =>  J_2 = 2.0 == J_1
        let events_light = make_events(0.5);
        let agr_light = check_2d_jackson_agreement(2.0, &events_light);
        assert_eq!(agr_light.j1_us, 2.0);
        assert_eq!(agr_light.j2_us, 2.0);
        assert!(agr_light.exact_agreement);
        let elig_light = S5Eligibility::evaluate_from_events(true, true, false, false, 2.0, &events_light);
        assert!(!elig_light.has_2d_jackson_divergence_risk);
        assert!(
            elig_light.eligible,
            "identical fork-join diamond with w=0.5 satisfies W(h,t) <= J_1 - h - t and MUST be S5-eligible"
        );
    }

    #[test]
    fn unified_cut_interface_retains_port_incidence_sufficient_state() {
        use seismic_measure::PhysicalPortId;

        let p0 = PhysicalPortId::from("dram:read");
        let p1 = PhysicalPortId::from("pcie:write");

        let make_state = |load0: f64, ports: BTreeSet<PhysicalPortId>, obs: bool| {
            let mut port_loads_us = BTreeMap::new();
            port_loads_us.insert(p0.clone(), load0);
            ResponseRegimeState::from_load(
                DeviceServiceLoad::default(),
                PortIncidenceSufficientState {
                    port_loads_us,
                    live_release_intervals_us: vec![(1.0, 2.0)],
                    live_ports: vec![ports],
                    arbitration_observed: obs,
                },
            )
        };

        let set_p0: BTreeSet<_> = [p0.clone()].into_iter().collect();
        let set_p1: BTreeSet<_> = [p1].into_iter().collect();

        let fast_p0 = make_state(1.0, set_p0.clone(), true);
        let slow_p0 = make_state(2.0, set_p0.clone(), true);
        let unobs_p0 = make_state(0.5, set_p0.clone(), false);
        let fast_p1 = make_state(0.5, set_p1, true);

        assert!(fast_p0.compatible_for_dominance(&slow_p0));
        assert!(!slow_p0.compatible_for_dominance(&fast_p0));
        assert!(
            !unobs_p0.compatible_for_dominance(&slow_p0),
            "unobserved arbitration must never dominate observed arbitration"
        );
        assert!(
            !fast_p1.compatible_for_dominance(&slow_p0),
            "differing live physical port incidence sets must never dominate"
        );
    }
}
