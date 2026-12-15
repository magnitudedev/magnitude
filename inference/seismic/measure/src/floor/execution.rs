//! Device-time observations, empirical ranking and conditional resource audits.
//! An observed alternative supplies a comparison for the same workload. It
//! carries no certificate of the optimum. Scope-checked service bounds live in
//! [`super::ServiceTimeBound`] and cannot be constructed from a timing ratio.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

pub use crate::{
    CandidateTraffic, CollectiveTransfer, DeviceEngineWork, EngineWork,
    ExecutionGap as MeasuredExecutionGap, ExecutorKey, FloorError, FloorLedger, FloorRung,
    MeasuredCeilings, PipeKind, StoreKey, TransferRouting,
};

/// Threshold for [`FloorAuditTrigger::NonCompulsoryTrafficTrigger`] (`floor.md` §4 item 1).
pub const NON_COMPULSORY_TRAFFIC_EXCESS_THRESHOLD: f64 = 1.10;

/// Threshold for [`FloorAuditTrigger::OverlapAndLittlesLawTrigger`] (`floor.md` §4 item 4).
pub const OVERLAP_FACTOR2_THRESHOLD: f64 = 1.15;

/// Dynamic identifier for an agent-visible physical storage instance or view.
///
/// Distinguishes distinct physical instances that share identical telemetry
/// labels (e.g., GPU 0 `"VRAM"` vs. GPU 1 `"VRAM"`) as well as distinct views
/// that alias one physical [`ResourcePoolId`] (e.g., Apple UMA CPU & GPU views).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageInstanceId(pub u16);

/// Dynamic identifier for a shared physical capacity and service-rate pool.
///
/// Examples include an Apple UMA pool shared by CPU+GPU, a CUDA L1+SMEM
/// carveout pool, AMD Infinity Cache, Blackwell TMEM, or an NVMe/interconnect
/// link. All accounting and contention aggregation keys strictly on
/// `ResourcePoolId` — human labels are telemetry-only and never branched on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourcePoolId(pub u16);

/// Scope of execution agents that share visibility or residency of a storage
/// instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SharingScope {
    Lane,
    Subgroup,
    Workgroup,
    ComputeUnit,
    Device,
    Host,
    Cluster,
}

/// Whether a resource rate ceiling is a declared architectural datasheet limit
/// or an empirical reference probe (`floor.md` §4 item 5).
///
/// Only `Architectural` ceilings can trigger
/// [`FloorAuditTrigger::BoundaryIntegrityViolation`] when `T_actual < L_arch`;
/// reaching `0.99×` of an `EmpiricalProbe` does not falsify a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RateCeilingKind {
    Architectural,
    EmpiricalProbe,
}

/// Provenance of a work charge against a [`ResourcePoolId`].
///
/// Keeps compulsory lower-bound work, modeled/estimated schedule work, and
/// hardware-observed work strictly separated on every pool row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkEvidenceKind {
    Compulsory,
    Estimated,
    Observed,
}

/// Descriptor for a shared physical resource pool.
///
/// Owns physical capacity (if the pool stores bytes) and service rate ceiling
/// once per physical pool. `label` is strictly for human telemetry and is never
/// used as an identity key or branched on.
#[derive(Clone, Debug, PartialEq)]
pub struct ResourcePoolDescriptor {
    pub id: ResourcePoolId,
    /// Human-readable telemetry label ONLY — never branched on or used as key.
    pub label: String,
    /// Physical storage capacity in bytes (`None` for pure service/compute/link pools).
    pub capacity_bytes: Option<u64>,
    /// Service rate ceiling in base work units per second (e.g. bytes/s, ops/s).
    pub service_rate: f64,
    /// Whether `service_rate` is a certified architectural limit or an empirical probe.
    pub rate_ceiling_kind: RateCeilingKind,
    /// Whether compute engines and copy/DMA engines contend on this shared pool.
    pub shared_across_compute_and_copy: bool,
}

impl ResourcePoolDescriptor {
    /// Construct a validated [`ResourcePoolDescriptor`].
    pub fn new(
        id: ResourcePoolId,
        label: impl Into<String>,
        capacity_bytes: Option<u64>,
        service_rate: f64,
        rate_ceiling_kind: RateCeilingKind,
        shared_across_compute_and_copy: bool,
    ) -> Self {
        assert!(
            service_rate > 0.0 && service_rate.is_finite(),
            "ResourcePoolDescriptor service_rate must be positive and finite, got {service_rate}"
        );
        Self {
            id,
            label: label.into(),
            capacity_bytes,
            service_rate,
            rate_ceiling_kind,
            shared_across_compute_and_copy,
        }
    }

    /// Construct a byte-service pool from decimal GB/s (`1e9 bytes/s`).
    pub fn bytes(
        id: ResourcePoolId,
        label: impl Into<String>,
        capacity_bytes: Option<u64>,
        rate_gb_s: f64,
        rate_ceiling_kind: RateCeilingKind,
        shared_across_compute_and_copy: bool,
    ) -> Self {
        Self::new(
            id,
            label,
            capacity_bytes,
            rate_gb_s * 1e9,
            rate_ceiling_kind,
            shared_across_compute_and_copy,
        )
    }

    /// Construct a compute/op-class service pool from TFLOP/s (`1e12 ops/s`).
    pub fn ops(
        id: ResourcePoolId,
        label: impl Into<String>,
        rate_tflops: f64,
        rate_ceiling_kind: RateCeilingKind,
    ) -> Self {
        Self::new(
            id,
            label,
            None,
            rate_tflops * 1e12,
            rate_ceiling_kind,
            false,
        )
    }
}

/// Descriptor for an agent-visible storage instance backed by a physical
/// [`ResourcePoolId`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageInstanceDescriptor {
    pub id: StorageInstanceId,
    /// Physical resource pool backing this storage view. Multiple views (e.g.,
    /// CPU and GPU views of Apple UMA) alias the same `backing_pool`.
    pub backing_pool: ResourcePoolId,
    /// Scope of agents sharing this storage view.
    pub sharing_scope: SharingScope,
    /// Human-readable telemetry label ONLY — never branched on or used as key.
    pub label: String,
}

impl StorageInstanceDescriptor {
    pub fn new(
        id: StorageInstanceId,
        backing_pool: ResourcePoolId,
        sharing_scope: SharingScope,
        label: impl Into<String>,
    ) -> Self {
        Self {
            id,
            backing_pool,
            sharing_scope,
            label: label.into(),
        }
    }
}

/// Dynamic memory topology mapping [`StorageInstanceId`] views onto physical
/// [`ResourcePoolId`]s.
///
/// Enforces by construction:
/// - Every `ResourcePoolId` and `StorageInstanceId` is unique.
/// - Every `StorageInstanceDescriptor::backing_pool` refers to a registered pool.
/// - Physical capacity is owned once per `ResourcePoolId` (aliasing views never
///   double-count capacity).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryTopology {
    pools: BTreeMap<ResourcePoolId, ResourcePoolDescriptor>,
    storage_instances: BTreeMap<StorageInstanceId, StorageInstanceDescriptor>,
}

impl MemoryTopology {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a physical [`ResourcePoolDescriptor`]. Panics if `pool.id` is
    /// already registered or `pool.service_rate` is invalid.
    pub fn register_pool(&mut self, pool: ResourcePoolDescriptor) -> ResourcePoolId {
        assert!(
            pool.service_rate > 0.0 && pool.service_rate.is_finite(),
            "ResourcePoolDescriptor service_rate must be positive and finite, got {}",
            pool.service_rate
        );
        let id = pool.id;
        assert!(
            self.pools.insert(id, pool).is_none(),
            "duplicate ResourcePoolId({}) in MemoryTopology",
            id.0
        );
        id
    }

    /// Register a [`StorageInstanceDescriptor`]. Panics if `instance.id` is
    /// already registered or `instance.backing_pool` is unregistered.
    pub fn register_storage_instance(
        &mut self,
        instance: StorageInstanceDescriptor,
    ) -> StorageInstanceId {
        assert!(
            self.pools.contains_key(&instance.backing_pool),
            "StorageInstanceId({}) references unregistered backing ResourcePoolId({})",
            instance.id.0,
            instance.backing_pool.0
        );
        let id = instance.id;
        assert!(
            self.storage_instances.insert(id, instance).is_none(),
            "duplicate StorageInstanceId({}) in MemoryTopology",
            id.0
        );
        id
    }

    pub fn pool(&self, id: ResourcePoolId) -> Option<&ResourcePoolDescriptor> {
        self.pools.get(&id)
    }

    pub fn storage_instance(&self, id: StorageInstanceId) -> Option<&StorageInstanceDescriptor> {
        self.storage_instances.get(&id)
    }

    /// Resolve a [`StorageInstanceId`] to its backing physical [`ResourcePoolId`].
    pub fn resolve_pool(&self, id: StorageInstanceId) -> ResourcePoolId {
        self.storage_instances
            .get(&id)
            .unwrap_or_else(|| panic!("unregistered StorageInstanceId({})", id.0))
            .backing_pool
    }

    /// Return all [`StorageInstanceId`] views aliasing `pool` (in deterministic ID order).
    pub fn aliasing_instances(&self, pool: ResourcePoolId) -> Vec<StorageInstanceId> {
        self.storage_instances
            .values()
            .filter(|inst| inst.backing_pool == pool)
            .map(|inst| inst.id)
            .collect()
    }

    /// Total physical storage capacity across unique [`ResourcePoolId`]s.
    /// Aliasing [`StorageInstanceId`] views NEVER double-count capacity.
    pub fn total_physical_capacity_bytes(&self) -> u64 {
        self.pools
            .values()
            .filter_map(|p| p.capacity_bytes)
            .fold(0u64, u64::saturating_add)
    }

    pub fn pools(&self) -> impl Iterator<Item = &ResourcePoolDescriptor> {
        self.pools.values()
    }

    pub fn storage_instances(&self) -> impl Iterator<Item = &StorageInstanceDescriptor> {
        self.storage_instances.values()
    }

    /// Create an empty [`PoolWorkLedger`] bound to this topology.
    pub fn new_work_ledger(&self) -> PoolWorkLedger<'_> {
        PoolWorkLedger::new(self)
    }
}

/// Accumulated work totals for a single [`ResourcePoolId`], separated by
/// [`WorkEvidenceKind`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoolWorkTotals {
    pub compulsory: f64,
    pub estimated: f64,
    pub observed: f64,
    pub has_estimated: bool,
    pub has_observed: bool,
}

/// Crossing-charge accumulator bound to a [`MemoryTopology`].
///
/// Every crossing via [`PoolWorkLedger::charge_storage`] resolves its
/// [`StorageInstanceId`] to the backing [`ResourcePoolId`] and charges that
/// single shared pool row once — separating [`WorkEvidenceKind::Compulsory`],
/// [`WorkEvidenceKind::Estimated`], and [`WorkEvidenceKind::Observed`] while
/// aggregating contending views (e.g. CPU + GPU on UMA) onto the same pool row.
#[derive(Clone, Debug)]
pub struct PoolWorkLedger<'a> {
    topology: &'a MemoryTopology,
    charges: BTreeMap<ResourcePoolId, PoolWorkTotals>,
}

impl<'a> PoolWorkLedger<'a> {
    pub fn new(topology: &'a MemoryTopology) -> Self {
        Self {
            topology,
            charges: BTreeMap::new(),
        }
    }

    /// Charge a crossing originating from `instance` to its backing
    /// [`ResourcePoolId`] row once under `evidence`.
    pub fn charge_storage(
        &mut self,
        instance: StorageInstanceId,
        evidence: WorkEvidenceKind,
        work: f64,
    ) {
        let pool = self.topology.resolve_pool(instance);
        self.charge_pool(pool, evidence, work);
    }

    /// Charge work directly to a registered [`ResourcePoolId`] row under `evidence`.
    pub fn charge_pool(&mut self, pool: ResourcePoolId, evidence: WorkEvidenceKind, work: f64) {
        assert!(
            self.topology.pool(pool).is_some(),
            "cannot charge unregistered ResourcePoolId({})",
            pool.0
        );
        assert!(
            work >= 0.0 && work.is_finite(),
            "PoolWorkLedger work must be non-negative and finite, got {work}"
        );
        let entry = self.charges.entry(pool).or_default();
        match evidence {
            WorkEvidenceKind::Compulsory => entry.compulsory += work,
            WorkEvidenceKind::Estimated => {
                entry.estimated += work;
                entry.has_estimated = true;
            }
            WorkEvidenceKind::Observed => {
                entry.observed += work;
                entry.has_observed = true;
            }
        }
    }

    pub fn totals(&self, pool: ResourcePoolId) -> Option<PoolWorkTotals> {
        self.charges.get(&pool).copied()
    }

    /// Materialize one [`ResourceWorkAudit`] per charged [`ResourcePoolId`]
    /// in deterministic ID order.
    pub fn to_audits(&self) -> Vec<ResourceWorkAudit> {
        self.charges
            .iter()
            .map(|(&pool_id, totals)| {
                let pool = self
                    .topology
                    .pool(pool_id)
                    .expect("charged pool must exist in topology");
                ResourceWorkAudit::from_pool(
                    pool,
                    totals.compulsory,
                    totals.has_estimated.then_some(totals.estimated),
                    totals.has_observed.then_some(totals.observed),
                )
            })
            .collect()
    }
}

/// Per-pool compulsory vs. estimated vs. observed work audit keyed by
/// [`ResourcePoolId`] (`floor.md` §3, §4 item 1).
///
/// Work values are in base resource units (bytes, ops, or launches), and
/// `rate_ceiling` is in matching work units per second (e.g., bytes/s for
/// memory/link pools, ops/s for arithmetic classes).
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceWorkAudit {
    /// Authoritative physical pool identifier (never branched on by `label`).
    pub pool_id: ResourcePoolId,
    /// Human-readable telemetry label copied from [`ResourcePoolDescriptor::label`].
    pub label: String,
    /// Compulsory work lower bound `Work_r*` (`WorkEvidenceKind::Compulsory`).
    pub compulsory_work_star: f64,
    /// Modeled/estimated schedule work (`WorkEvidenceKind::Estimated`), if present.
    pub estimated_work: Option<f64>,
    /// Hardware-observed work (`WorkEvidenceKind::Observed`), if present.
    pub observed_work: Option<f64>,
    /// Authoritative actual work used for ratio & timing (`observed_work`,
    /// falling back to `estimated_work`, then `compulsory_work_star`).
    pub actual_work: f64,
    /// Evidence kind backing `actual_work`.
    pub actual_evidence: WorkEvidenceKind,
    pub excess_ratio: f64,
    pub rate_ceiling: f64,
    pub ceiling_kind: RateCeilingKind,
}

impl ResourceWorkAudit {
    /// Construct a per-pool audit from its [`ResourcePoolDescriptor`] and
    /// separated compulsory / estimated / observed work charges.
    pub fn from_pool(
        pool: &ResourcePoolDescriptor,
        compulsory_work_star: f64,
        estimated_work: Option<f64>,
        observed_work: Option<f64>,
    ) -> Self {
        assert!(
            compulsory_work_star >= 0.0 && compulsory_work_star.is_finite(),
            "ResourceWorkAudit compulsory_work_star must be non-negative and finite, got {compulsory_work_star}"
        );
        if let Some(est) = estimated_work {
            assert!(
                est >= 0.0 && est.is_finite(),
                "ResourceWorkAudit estimated_work must be non-negative and finite, got {est}"
            );
        }
        if let Some(obs) = observed_work {
            assert!(
                obs >= 0.0 && obs.is_finite(),
                "ResourceWorkAudit observed_work must be non-negative and finite, got {obs}"
            );
        }
        assert!(
            pool.service_rate > 0.0 && pool.service_rate.is_finite(),
            "ResourceWorkAudit rate_ceiling must be positive and finite, got {}",
            pool.service_rate
        );
        let (actual_work, actual_evidence) = if let Some(obs) = observed_work {
            (obs, WorkEvidenceKind::Observed)
        } else if let Some(est) = estimated_work {
            (est, WorkEvidenceKind::Estimated)
        } else {
            (compulsory_work_star, WorkEvidenceKind::Compulsory)
        };
        let excess_ratio = if compulsory_work_star > 0.0 {
            actual_work / compulsory_work_star
        } else if actual_work == 0.0 {
            1.0
        } else {
            f64::INFINITY
        };
        Self {
            pool_id: pool.id,
            label: pool.label.clone(),
            compulsory_work_star,
            estimated_work,
            observed_work,
            actual_work,
            actual_evidence,
            excess_ratio,
            rate_ceiling: pool.service_rate,
            ceiling_kind: pool.rate_ceiling_kind,
        }
    }

    /// Compulsory resource lower bound `Work_r* / Rate_r` in microseconds.
    pub fn compulsory_time_us(&self) -> f64 {
        (self.compulsory_work_star / self.rate_ceiling) * 1e6
    }

    /// Actual schedule resource time `Work_r(S) / Rate_r` in microseconds.
    pub fn actual_time_us(&self) -> f64 {
        (self.actual_work / self.rate_ceiling) * 1e6
    }
}

/// Computable compulsory lower bounds vs. actual schedule traffic for an LLM
/// serving step (`floor.md` §3 table, §4 items 2–3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompulsoryStepWork {
    /// Concurrent requests `B` in the step (`B >= 1`).
    pub batch_size: usize,
    /// Compulsory dense & shared weight bytes (`1×` across all tokens in the step).
    pub dense_weight_bytes_star: u64,
    /// Actual dense & shared weight bytes read by the schedule.
    pub actual_dense_weight_bytes: u64,
    /// Compulsory unique shared prefix-tree block bytes (`1×` across the shared prefix tree).
    pub unique_shared_prefix_bytes_star: u64,
    /// Actual shared prefix bytes read by the schedule.
    pub actual_shared_prefix_bytes: u64,
    /// Distinct activated routed partitions `|E|` across the step.
    pub distinct_routed_partitions: usize,
    /// Compulsory routed partition weight bytes (`|E| * b_e`, deduplicated across work items).
    pub routed_partition_bytes_star: u64,
    /// Actual routed partition weight bytes read by the schedule.
    pub actual_routed_partition_bytes: u64,
    /// Physical resource pool where dirty writes are audited.
    pub dirty_write_pool: ResourcePoolId,
    /// Compulsory persistent writes (appended state, updated recurrent state, output tensors).
    pub compulsory_persistent_write_bytes: u64,
    /// Total dirty bytes written to `dirty_write_pool`.
    pub actual_dirty_write_bytes: u64,
}

impl CompulsoryStepWork {
    /// Populate distinct routed partition compulsory work from `|E|` and `b_e`.
    pub fn with_distinct_routed_partitions(
        mut self,
        distinct_partitions: usize,
        bytes_per_partition: u64,
        actual_routed_partition_bytes: u64,
    ) -> Self {
        self.distinct_routed_partitions = distinct_partitions;
        self.routed_partition_bytes_star =
            (distinct_partitions as u64).saturating_mul(bytes_per_partition);
        self.actual_routed_partition_bytes = actual_routed_partition_bytes;
        self
    }

    /// Total compulsory read bytes (`Q_W* + Q_prefix* + Q_routed*`).
    pub const fn compulsory_read_bytes_star(&self) -> u64 {
        self.dense_weight_bytes_star
            .saturating_add(self.unique_shared_prefix_bytes_star)
            .saturating_add(self.routed_partition_bytes_star)
    }

    /// Total actual read bytes across dense weights, shared prefixes, and routed partitions.
    pub const fn actual_read_bytes(&self) -> u64 {
        self.actual_dense_weight_bytes
            .saturating_add(self.actual_shared_prefix_bytes)
            .saturating_add(self.actual_routed_partition_bytes)
    }

    /// Materialized intermediate scratch bytes written to `dirty_write_pool`
    /// beyond compulsory persistent writes (`floor.md` §4 item 2).
    pub const fn materialized_intermediate_write_bytes(&self) -> u64 {
        self.actual_dirty_write_bytes
            .saturating_sub(self.compulsory_persistent_write_bytes)
    }

    pub fn dense_weight_ratio(&self) -> f64 {
        ratio_u64(self.actual_dense_weight_bytes, self.dense_weight_bytes_star)
    }

    pub fn shared_prefix_ratio(&self) -> f64 {
        ratio_u64(
            self.actual_shared_prefix_bytes,
            self.unique_shared_prefix_bytes_star,
        )
    }

    pub fn routed_partition_ratio(&self) -> f64 {
        ratio_u64(
            self.actual_routed_partition_bytes,
            self.routed_partition_bytes_star,
        )
    }

    /// Build a [`ResourceWorkAudit`] on `pool` combining compulsory reads +
    /// persistent writes against actual reads + dirty writes under `actual_evidence`.
    pub fn to_pool_resource_audit(
        &self,
        pool: &ResourcePoolDescriptor,
        actual_evidence: WorkEvidenceKind,
    ) -> ResourceWorkAudit {
        let compulsory = self
            .compulsory_read_bytes_star()
            .saturating_add(self.compulsory_persistent_write_bytes);
        let actual = self
            .actual_read_bytes()
            .saturating_add(self.actual_dirty_write_bytes);
        let (estimated_work, observed_work) = match actual_evidence {
            WorkEvidenceKind::Observed => (None, Some(actual as f64)),
            WorkEvidenceKind::Estimated => (Some(actual as f64), None),
            WorkEvidenceKind::Compulsory => {
                assert_eq!(
                    actual, compulsory,
                    "WorkEvidenceKind::Compulsory requires actual ({actual}) == compulsory ({compulsory})"
                );
                (None, None)
            }
        };
        ResourceWorkAudit::from_pool(pool, compulsory as f64, estimated_work, observed_work)
    }
}

fn ratio_u64(actual: u64, compulsory: u64) -> f64 {
    if compulsory > 0 {
        (actual as f64) / (compulsory as f64)
    } else if actual == 0 {
        1.0
    } else {
        f64::INFINITY
    }
}

/// Little's Law concurrency check for a [`ResourcePoolId`] (`floor.md` §2 Pillar 3, §4 item 4).
///
/// To saturate bandwidth `B_l` across a pool with loaded round-trip latency `L_l`,
/// the schedule must keep at least `C_min = B_l * L_l` bytes in flight concurrently.
#[derive(Clone, Debug, PartialEq)]
pub struct LittlesLawCheck {
    pub pool_id: ResourcePoolId,
    /// Pool bandwidth `B_l` in bytes/second.
    pub bandwidth_bytes_per_s: f64,
    /// Loaded round-trip latency `L_l` in nanoseconds.
    pub loaded_latency_ns: f64,
    /// Actual active in-flight bytes `F`.
    pub in_flight_bytes: f64,
}

impl LittlesLawCheck {
    pub fn new(
        pool_id: ResourcePoolId,
        bandwidth_bytes_per_s: f64,
        loaded_latency_ns: f64,
        in_flight_bytes: f64,
    ) -> Self {
        assert!(
            bandwidth_bytes_per_s > 0.0 && bandwidth_bytes_per_s.is_finite(),
            "LittlesLawCheck bandwidth_bytes_per_s must be positive and finite"
        );
        assert!(
            loaded_latency_ns > 0.0 && loaded_latency_ns.is_finite(),
            "LittlesLawCheck loaded_latency_ns must be positive and finite"
        );
        assert!(
            in_flight_bytes >= 0.0 && in_flight_bytes.is_finite(),
            "LittlesLawCheck in_flight_bytes must be non-negative and finite"
        );
        Self {
            pool_id,
            bandwidth_bytes_per_s,
            loaded_latency_ns,
            in_flight_bytes,
        }
    }

    /// Required in-flight concurrency `C_min = B_l * L_l` in bytes.
    pub fn required_in_flight_bytes(&self) -> f64 {
        self.bandwidth_bytes_per_s * (self.loaded_latency_ns * 1e-9)
    }

    /// Returns `true` when `F < B_l * L_l` (latency-bound cliff below Roofline ceiling).
    pub fn is_latency_cliff(&self) -> bool {
        self.in_flight_bytes < self.required_in_flight_bytes()
    }

    /// Effective bandwidth ceiling `min(B_l, F / L_l)` in bytes/second.
    pub fn effective_bandwidth_bytes_per_s(&self) -> f64 {
        let lat_s = self.loaded_latency_ns * 1e-9;
        (self.in_flight_bytes / lat_s).min(self.bandwidth_bytes_per_s)
    }
}

/// The five built-in `floor.md` §4 investigation triggers.
#[derive(Clone, Debug, PartialEq)]
pub enum FloorAuditTrigger {
    /// §4.1: Binding resource work excess ratio exceeds `1.10`.
    NonCompulsoryTrafficTrigger {
        pool_id: ResourcePoolId,
        label: String,
        excess_ratio: f64,
        actual_work: f64,
        compulsory_work_star: f64,
        evidence: WorkEvidenceKind,
    },
    /// §4.2: Dirty off-chip writes exceed compulsory persistent writes.
    MaterializedIntermediateWriteTrigger {
        pool_id: ResourcePoolId,
        actual_dirty_write_bytes: u64,
        compulsory_persistent_write_bytes: u64,
        materialized_intermediate_bytes: u64,
    },
    /// §4.3: Weight, shared prefix, or distinct routed partition reads scale > `1×` as `B` grows.
    CrossRequestReuseRegressionTrigger {
        batch_size: usize,
        dense_weight_ratio: f64,
        shared_prefix_ratio: f64,
        routed_partition_ratio: f64,
    },
    /// §4.4: Factor 2 overlap/span loss > `1.15` or Little's Law latency cliff (`F < B * L`).
    OverlapAndLittlesLawTrigger {
        factor2_overlap_and_span: f64,
        littles_law_cliffs: Vec<LittlesLawCheck>,
    },
    /// §4.5: `T_actual < L_arch` under declared [`RateCeilingKind::Architectural`]
    /// ceilings (warm cache / residency violation or unbudgeted fidelity spend).
    /// Never fires on [`RateCeilingKind::EmpiricalProbe`] ceilings.
    BoundaryIntegrityViolation {
        actual_us: f64,
        architectural_lower_bound_us: f64,
        violating_pools: Vec<ResourcePoolId>,
    },
}

/// Conditional decomposition of observed time, given the declared resource
/// ceilings, compulsory work and span. The inputs carry no checked scope.
/// An observed alternative cannot certify an upper bound on expected latency.
///
/// When a conditional lower bound is available,
/// `T_actual / L = factor1 * factor2 * factor3` up to rounding.
/// - `factor1_work_reuse_and_relaxation = schedule_overlapped_us / conditional_lower_bound_us`
/// - `factor2_overlap_and_span          = schedule_floor_us / schedule_overlapped_us`
/// - `factor3_kernel_efficiency         = actual_us / schedule_floor_us`
///
/// [`RateCeilingKind::EmpiricalProbe`] ceilings are strictly excluded from
/// `conditional_lower_bound_us` and `conditional_speedup_limit` and tracked separately
/// as `empirical_reference_us` telemetry only.
#[derive(Clone, Debug, PartialEq)]
pub struct ThreeFactorFloorReport {
    /// Conditional lower bound `L(P, H, alpha)` in microseconds, derived
    /// from [`RateCeilingKind::Architectural`] compulsory pool bounds and an
    /// independently justified problem-level `dag_span_us` (`None` when neither
    /// exists). Empirical probes never contribute.
    pub conditional_lower_bound_us: Option<f64>,
    /// Architectural-only lower bound `L_arch` in microseconds (derived solely
    /// from [`RateCeilingKind::Architectural`] audits), used exclusively for
    /// [`FloorAuditTrigger::BoundaryIntegrityViolation`].
    pub architectural_lower_bound_us: Option<f64>,
    /// Empirical reference time in microseconds from [`RateCeilingKind::EmpiricalProbe`]
    /// audits (telemetry/reference only — never contaminates `conditional_lower_bound_us`
    /// or `conditional_speedup_limit`).
    pub empirical_reference_us: Option<f64>,
    /// Ideal-overlap bound on schedule `S`'s own work `T_overlapped(S)` in microseconds.
    pub schedule_overlapped_us: f64,
    /// Conditional schedule floor `T_floor(S)` under `S`'s actual overlap and
    /// barrier structure, in microseconds.
    pub schedule_floor_us: f64,
    /// Measured execution wall time `T_actual` in microseconds.
    pub actual_us: f64,
    /// Observed alternative time on the same workload, in microseconds.
    pub observed_alternative_us: Option<f64>,
    /// Factor 1: `T_overlapped(S) / L` (work/reuse gap + relaxation slack),
    /// present iff `conditional_lower_bound_us` is `Some`.
    pub factor1_work_reuse_and_relaxation: Option<f64>,
    /// Factor 2: `T_floor(S) / T_overlapped(S)` (overlap/span loss + serialization).
    pub factor2_overlap_and_span: f64,
    /// Factor 3: `T_actual / T_floor(S)` (kernel/hardware inefficiency).
    pub factor3_kernel_efficiency: f64,
    /// Observed time ratio, without a guarantee on mean or tail latency.
    pub observed_speedup: Option<f64>,
    /// Upper bound on remaining speedup `T_actual / L`, present iff
    /// `conditional_lower_bound_us` is `Some`.
    pub conditional_speedup_limit: Option<f64>,
    /// Per-resource compulsory vs. actual audits at named tiers (catches
    /// arithmetic-bound regressions even when compulsory bytes == `1.00×`).
    pub per_resource_audits: Vec<ResourceWorkAudit>,
    /// Optional serving-step compulsory work accounting (weights, prefix KV, MoE, dirty writes).
    pub compulsory_step_work: Option<CompulsoryStepWork>,
    /// Optional Little's Law concurrency checks (`F` vs `B_l * L_l`).
    pub littles_law_checks: Vec<LittlesLawCheck>,
}

impl ThreeFactorFloorReport {
    /// Construct a [`ThreeFactorFloorReport`] from per-resource audits, the
    /// data-dependency critical-path span `dag_span_us`, the schedule's
    /// conditional floor `schedule_floor_us`, measured `actual_us`, and an
    /// optional time of another execution in the same comparison.
    pub fn from_audits(
        per_resource_audits: Vec<ResourceWorkAudit>,
        dag_span_us: f64,
        schedule_floor_us: f64,
        actual_us: f64,
        observed_alternative_us: Option<f64>,
    ) -> Self {
        assert!(
            dag_span_us >= 0.0 && dag_span_us.is_finite(),
            "dag_span_us must be non-negative and finite, got {dag_span_us}"
        );
        assert!(
            actual_us > 0.0 && actual_us.is_finite(),
            "actual_us must be positive and finite, got {actual_us}"
        );
        if let Some(u) = observed_alternative_us {
            assert!(
                u > 0.0 && u.is_finite(),
                "observed_alternative_us must be positive and finite, got {u}"
            );
        }

        let mut seen_pools = HashSet::with_capacity(per_resource_audits.len());
        for audit in &per_resource_audits {
            assert!(
                seen_pools.insert(audit.pool_id),
                "duplicate ResourcePoolId({}) in ThreeFactorFloorReport; aggregate contending views onto one pool row via PoolWorkLedger",
                audit.pool_id.0
            );
        }

        // Conditional lower bounds aggregate only architectural compulsory pool
        // bounds and an independently justified problem-level DAG span.
        // EmpiricalProbe ceilings are telemetry-only and never contaminate L
        // or conditional_speedup_limit.
        let arch_max_us = per_resource_audits
            .iter()
            .filter(|a| a.ceiling_kind == RateCeilingKind::Architectural)
            .map(ResourceWorkAudit::compulsory_time_us)
            .fold(0.0_f64, f64::max);
        let architectural_lower_bound_us = if arch_max_us > 0.0 {
            Some(arch_max_us)
        } else {
            None
        };
        let conditional_us = arch_max_us.max(dag_span_us);
        let conditional_lower_bound_us = if conditional_us > 0.0 {
            assert!(
                conditional_us.is_finite(),
                "conditional_lower_bound_us must be finite, got {conditional_us}"
            );
            Some(conditional_us)
        } else {
            None
        };

        let probe_max_us = per_resource_audits
            .iter()
            .filter(|a| a.ceiling_kind == RateCeilingKind::EmpiricalProbe)
            .map(ResourceWorkAudit::compulsory_time_us)
            .fold(0.0_f64, f64::max);
        let empirical_reference_us = if probe_max_us > 0.0 {
            Some(probe_max_us)
        } else {
            None
        };

        let max_actual_resource_us = per_resource_audits
            .iter()
            .map(ResourceWorkAudit::actual_time_us)
            .fold(0.0_f64, f64::max);
        let schedule_overlapped_us = max_actual_resource_us.max(dag_span_us);
        assert!(
            schedule_overlapped_us > 0.0 && schedule_overlapped_us.is_finite(),
            "schedule_overlapped_us must be positive and finite, got {schedule_overlapped_us}"
        );

        assert!(
            schedule_floor_us.is_finite()
                && schedule_floor_us >= schedule_overlapped_us * (1.0 - 1e-12),
            "schedule_floor_us ({schedule_floor_us}) must be >= schedule_overlapped_us ({schedule_overlapped_us})"
        );
        let schedule_floor_us = schedule_floor_us.max(schedule_overlapped_us);

        let factor1_work_reuse_and_relaxation =
            conditional_lower_bound_us.map(|l| schedule_overlapped_us / l);
        let factor2_overlap_and_span = schedule_floor_us / schedule_overlapped_us;
        let factor3_kernel_efficiency = actual_us / schedule_floor_us;
        let conditional_speedup_limit = conditional_lower_bound_us.map(|l| actual_us / l);
        let observed_speedup = observed_alternative_us.map(|u| actual_us / u);

        Self {
            conditional_lower_bound_us,
            architectural_lower_bound_us,
            empirical_reference_us,
            schedule_overlapped_us,
            schedule_floor_us,
            actual_us,
            observed_alternative_us,
            factor1_work_reuse_and_relaxation,
            factor2_overlap_and_span,
            factor3_kernel_efficiency,
            observed_speedup,
            conditional_speedup_limit,
            per_resource_audits,
            compulsory_step_work: None,
            littles_law_checks: Vec::new(),
        }
    }

    /// Attach serving-step compulsory work accounting (weights, prefix KV, MoE,
    /// and dirty vs. compulsory persistent writes).
    pub fn with_compulsory_step_work(mut self, work: CompulsoryStepWork) -> Self {
        self.compulsory_step_work = Some(work);
        self
    }

    /// Attach a Little's Law concurrency check (`F` vs `B_l * L_l`).
    pub fn with_littles_law_check(mut self, check: LittlesLawCheck) -> Self {
        self.littles_law_checks.push(check);
        self
    }

    /// Product `factor1 * factor2 * factor3`, which equals `conditional_speedup_limit`
    /// (`actual_us / conditional_lower_bound_us`) identically up to FP rounding
    /// whenever `conditional_lower_bound_us` is present.
    pub fn telescoping_product(&self) -> Option<f64> {
        self.factor1_work_reuse_and_relaxation
            .map(|f1| f1 * self.factor2_overlap_and_span * self.factor3_kernel_efficiency)
    }

    /// Evaluate all five `floor.md` §4 investigation triggers.
    pub fn evaluate_audit_triggers(&self) -> Vec<FloorAuditTrigger> {
        let mut triggers = Vec::new();

        // 1. NonCompulsoryTrafficTrigger: binding resource excess > 1.10.
        let max_actual_time_us = self
            .per_resource_audits
            .iter()
            .map(ResourceWorkAudit::actual_time_us)
            .fold(0.0_f64, f64::max);
        if max_actual_time_us > 0.0 {
            let binding_cutoff = max_actual_time_us * (1.0 - 1e-9);
            for audit in &self.per_resource_audits {
                if audit.actual_time_us() >= binding_cutoff
                    && audit.excess_ratio > NON_COMPULSORY_TRAFFIC_EXCESS_THRESHOLD
                {
                    triggers.push(FloorAuditTrigger::NonCompulsoryTrafficTrigger {
                        pool_id: audit.pool_id,
                        label: audit.label.clone(),
                        excess_ratio: audit.excess_ratio,
                        actual_work: audit.actual_work,
                        compulsory_work_star: audit.compulsory_work_star,
                        evidence: audit.actual_evidence,
                    });
                }
            }
        }

        // 2. MaterializedIntermediateWriteTrigger: dirty off-chip writes > compulsory persistent writes.
        // 3. CrossRequestReuseRegressionTrigger: weight / prefix-KV / MoE scaling > 1x as B grows.
        if let Some(step) = &self.compulsory_step_work {
            let materialized = step.materialized_intermediate_write_bytes();
            if materialized > 0 {
                triggers.push(FloorAuditTrigger::MaterializedIntermediateWriteTrigger {
                    pool_id: step.dirty_write_pool,
                    actual_dirty_write_bytes: step.actual_dirty_write_bytes,
                    compulsory_persistent_write_bytes: step.compulsory_persistent_write_bytes,
                    materialized_intermediate_bytes: materialized,
                });
            }

            if step.batch_size > 1 {
                let dense_regressed = step.dense_weight_bytes_star > 0
                    && step.actual_dense_weight_bytes > step.dense_weight_bytes_star;
                let prefix_regressed = step.unique_shared_prefix_bytes_star > 0
                    && step.actual_shared_prefix_bytes > step.unique_shared_prefix_bytes_star;
                let routed_regressed = step.routed_partition_bytes_star > 0
                    && step.actual_routed_partition_bytes > step.routed_partition_bytes_star;
                if dense_regressed || prefix_regressed || routed_regressed {
                    triggers.push(FloorAuditTrigger::CrossRequestReuseRegressionTrigger {
                        batch_size: step.batch_size,
                        dense_weight_ratio: step.dense_weight_ratio(),
                        shared_prefix_ratio: step.shared_prefix_ratio(),
                        routed_partition_ratio: step.routed_partition_ratio(),
                    });
                }
            }
        }

        // 4. OverlapAndLittlesLawTrigger: Factor 2 > 1.15 or F < B * L latency cliff.
        let cliffs: Vec<LittlesLawCheck> = self
            .littles_law_checks
            .iter()
            .filter(|c| c.is_latency_cliff())
            .cloned()
            .collect();
        if self.factor2_overlap_and_span > OVERLAP_FACTOR2_THRESHOLD || !cliffs.is_empty() {
            triggers.push(FloorAuditTrigger::OverlapAndLittlesLawTrigger {
                factor2_overlap_and_span: self.factor2_overlap_and_span,
                littles_law_cliffs: cliffs,
            });
        }

        // 5. BoundaryIntegrityViolation: ONLY when T_actual < L_arch under Architectural ceilings.
        if let Some(l_arch) = self.architectural_lower_bound_us {
            if self.actual_us < l_arch * (1.0 - 1e-9) {
                let violating_pools = self
                    .per_resource_audits
                    .iter()
                    .filter(|a| {
                        a.ceiling_kind == RateCeilingKind::Architectural
                            && self.actual_us < a.compulsory_time_us() * (1.0 - 1e-9)
                    })
                    .map(|a| a.pool_id)
                    .collect();
                triggers.push(FloorAuditTrigger::BoundaryIntegrityViolation {
                    actual_us: self.actual_us,
                    architectural_lower_bound_us: l_arch,
                    violating_pools,
                });
            }
        }

        triggers
    }
}

/// Strictly separated host-side compilation & module loading timings (never
/// added to `RetirementReceipt::observed_wall_ns()`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompileTiming {
    pub ptx_emit_ns: f64,
    pub ptxas_ns: f64,
    pub module_load_ns: f64,
}

impl CompileTiming {
    pub fn total_compile_ns(self) -> f64 {
        self.ptx_emit_ns + self.ptxas_ns + self.module_load_ns
    }
}

/// Per-tensor traffic keyed by the caller's original tensor identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorTraffic<K> {
    pub tensor: K,
    pub read_bytes: u64,
    pub write_bytes: u64,
}

/// Immutable work shared between the accounting summary and retirement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrafficTotals<K> {
    bytes: u64,
    per_tensor: Arc<[TensorTraffic<K>]>,
}

impl<K> Default for TrafficTotals<K> {
    fn default() -> Self {
        Self::from_per_tensor(Vec::new())
    }
}

impl<K> TrafficTotals<K> {
    pub fn from_per_tensor(per_tensor: Vec<TensorTraffic<K>>) -> Self {
        let bytes = per_tensor
            .iter()
            .try_fold(0u64, |total, t| {
                total.checked_add(t.read_bytes)?.checked_add(t.write_bytes)
            })
            .expect("reported tensor traffic exceeds u64");
        Self {
            bytes,
            per_tensor: per_tensor.into(),
        }
    }

    pub fn per_tensor(&self) -> &[TensorTraffic<K>] {
        &self.per_tensor
    }

    pub const fn total_bytes(&self) -> u64 {
        self.bytes
    }

    /// Achieved effective bandwidth in decimal GB/s (`bytes / ns`).
    pub fn achieved_gb_s(&self, elapsed_ns: f64) -> f64 {
        if elapsed_ns > 0.0 && elapsed_ns.is_finite() {
            (self.total_bytes() as f64) / elapsed_ns
        } else {
            0.0
        }
    }

    /// Project compulsory logical byte totals into [`crate::FloorLedger`]'s
    /// single-owner `compulsory_bytes_by_store` map for `store`.
    pub fn to_compulsory_bytes_by_store(
        &self,
        store: impl Into<StoreKey>,
    ) -> BTreeMap<StoreKey, u64> {
        let mut map = BTreeMap::new();
        let total = self.total_bytes();
        if total > 0 {
            map.insert(store.into(), total);
        }
        map
    }
}

/// Physical axes in the empirical execution model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloorAxis {
    Bytes,
    Compute,
    Io,
    Launch,
}

/// Independent hardware floor specification for a device.
///
/// Must be constructed from an actual measured device profile (`measured`) or
/// explicitly marked `unmeasured` (in which case `FloorLedger` / `RetirementReceipt`
/// honestly report `ExecutionGap::Unknown`). Zero hardcoded SKU-name tables.
#[derive(Clone, Debug, PartialEq)]
pub struct HardwareFloorSpec {
    pub device_name: String,
    /// Measured peak memory bandwidth in decimal GB/s (bytes per nanosecond), or `None`.
    pub peak_hbm_gb_s: Option<f64>,
    /// Measured peak op-class compute throughput in TFLOP/s, or `None`.
    pub peak_compute_tflops: Option<f64>,
    /// Measured independent host/device I/O transfer time in nanoseconds, or `None`.
    pub io_floor_ns: Option<f64>,
    /// Measured independent dispatch/launch floor in nanoseconds, or `None`.
    pub launch_floor_ns: Option<f64>,
}

impl HardwareFloorSpec {
    /// Construct a floor spec from an actual measured hardware profile.
    pub fn measured(
        device_name: impl Into<String>,
        peak_hbm_gb_s: f64,
        peak_compute_tflops: f64,
        launch_floor_ns: f64,
    ) -> Self {
        assert!(
            peak_hbm_gb_s > 0.0
                && peak_hbm_gb_s.is_finite()
                && peak_compute_tflops > 0.0
                && peak_compute_tflops.is_finite()
                && launch_floor_ns >= 0.0
                && launch_floor_ns.is_finite(),
            "measured HardwareFloorSpec requires positive finite rates"
        );
        Self {
            device_name: device_name.into(),
            peak_hbm_gb_s: Some(peak_hbm_gb_s),
            peak_compute_tflops: Some(peak_compute_tflops),
            io_floor_ns: None,
            launch_floor_ns: Some(launch_floor_ns),
        }
    }

    /// Attach an independent host/device I/O transfer time in nanoseconds.
    pub fn with_io_floor_ns(mut self, io_floor_ns: f64) -> Self {
        assert!(
            io_floor_ns >= 0.0 && io_floor_ns.is_finite(),
            "io_floor_ns must be non-negative and finite"
        );
        self.io_floor_ns = Some(io_floor_ns);
        self
    }

    /// Explicitly mark the device's floor profile as unmeasured (reports `ExecutionGap::Unknown`).
    pub fn unmeasured(device_name: impl Into<String>) -> Self {
        Self {
            device_name: device_name.into(),
            peak_hbm_gb_s: None,
            peak_compute_tflops: None,
            io_floor_ns: None,
            launch_floor_ns: None,
        }
    }

    /// Classify every active physical axis into `(measured_axes, unknown_axes)`.
    ///
    /// An axis is active iff the step performs positive work along that axis
    /// (bytes > 0, flops > 0, positive I/O transfer, or any positive-work launch).
    pub fn classify_axes(&self, total_bytes: u64, flops: u64) -> (Vec<FloorAxis>, Vec<FloorAxis>) {
        let mut measured = Vec::new();
        let mut unknown = Vec::new();

        if total_bytes > 0 {
            if self.peak_hbm_gb_s.is_some_and(|v| v > 0.0 && v.is_finite()) {
                measured.push(FloorAxis::Bytes);
            } else {
                unknown.push(FloorAxis::Bytes);
            }
        }
        if flops > 0 {
            if self
                .peak_compute_tflops
                .is_some_and(|v| v > 0.0 && v.is_finite())
            {
                measured.push(FloorAxis::Compute);
            } else {
                unknown.push(FloorAxis::Compute);
            }
        }
        if let Some(io_ns) = self.io_floor_ns {
            if io_ns > 0.0 && io_ns.is_finite() {
                measured.push(FloorAxis::Io);
            } else if !io_ns.is_finite() || io_ns < 0.0 {
                unknown.push(FloorAxis::Io);
            }
        }
        let has_work = total_bytes > 0
            || flops > 0
            || self.io_floor_ns.is_some_and(|v| v > 0.0 && v.is_finite());
        if has_work {
            if self
                .launch_floor_ns
                .is_some_and(|v| v >= 0.0 && v.is_finite())
            {
                measured.push(FloorAxis::Launch);
            } else {
                unknown.push(FloorAxis::Launch);
            }
        }

        (measured, unknown)
    }

    /// Returns `true` iff EVERY active positive-work axis has a valid measured
    /// hardware bound (fail-closed: any unmeasured active axis returns `false`).
    pub fn has_measured_floor_for(&self, total_bytes: u64, flops: u64) -> bool {
        let (_, unknown) = self.classify_axes(total_bytes, flops);
        unknown.is_empty()
    }
}

/// Register, shared memory, and spill counts reflected from `ptxas -v` or
/// `cuFuncGetAttribute`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PtxasStats {
    pub registers_per_thread: Option<u32>,
    pub static_smem_bytes: Option<u32>,
    pub spill_store_bytes: u32,
    pub spill_load_bytes: u32,
}

impl PtxasStats {
    pub const fn total_spill_bytes(self) -> u32 {
        self.spill_store_bytes.saturating_add(self.spill_load_bytes)
    }
}

/// Parse register, shared memory, and spill counts from `ptxas -v` stderr.
pub fn parse_ptxas_stats(stderr: &str) -> PtxasStats {
    let mut stats = PtxasStats::default();
    for line in stderr.lines() {
        let trimmed = line.trim();
        // Example: `ptxas info    : Used 32 registers, used 0 barriers, 4096 bytes smem`
        if let Some(after_used) = trimmed.split("Used ").nth(1) {
            if let Some(reg_tok) = after_used.split_whitespace().next() {
                if let Ok(regs) = reg_tok.parse::<u32>() {
                    stats.registers_per_thread = Some(regs);
                }
            }
        }
        if trimmed.contains("bytes smem") {
            for part in trimmed.split(',') {
                let p = part.trim();
                if let Some(before_smem) = p.strip_suffix("bytes smem") {
                    if let Ok(bytes) = before_smem.trim().parse::<u32>() {
                        stats.static_smem_bytes = Some(bytes);
                    }
                }
            }
        }
        // Example: `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`
        for part in trimmed.split(',') {
            let p = part.trim();
            if let Some(before) = p.strip_suffix("bytes spill stores") {
                if let Ok(bytes) = before.trim().parse::<u32>() {
                    stats.spill_store_bytes = bytes;
                }
            } else if let Some(before) = p.strip_suffix("bytes spill loads") {
                if let Ok(bytes) = before.trim().parse::<u32>() {
                    stats.spill_load_bytes = bytes;
                }
            }
        }
    }
    stats
}

/// Diagnostic ratio to a reference for this run. A ratio alone never
/// establishes that the reference is a physical lower bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExecutionGap {
    Ratio(f64),
    ZeroWorkOverheadNs(f64),
    Unknown,
}

impl ExecutionGap {
    pub fn from_observation(observed_ns: Option<f64>, reference_ns: f64, has_work: bool) -> Self {
        let Some(ns) = observed_ns.filter(|v| v.is_finite() && *v >= 0.0) else {
            return Self::Unknown;
        };
        if reference_ns.is_finite() && reference_ns > 0.0 {
            Self::Ratio(ns / reference_ns)
        } else if reference_ns == 0.0 && !has_work {
            Self::ZeroWorkOverheadNs(ns)
        } else {
            Self::Unknown
        }
    }
}

/// Timing and selected-plan traffic support empirical ranking only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloorBoundProvenance {
    Unmeasured,
    EmpiricalRanking,
}

/// Per-run execution summary comparing device time to a measured service model.
///
/// Calibrated service pricing is owned by [`crate::FloorLedger`]
/// (attached in [`Self::floor_ledger`] when built via
/// [`Self::from_ceilings`] against `&impl MeasuredCeilings`, such as
/// `DeviceSpec`).
#[derive(Clone, Debug, PartialEq)]
pub struct ExecFloorSummary<K> {
    pub device_name: String,
    pub traffic: TrafficTotals<K>,
    pub flops: u64,
    pub observed_gpu_ns: f64,
    pub unpadded_bytes_floor_ns: f64,
    pub unpadded_compute_floor_ns: f64,
    pub unpadded_io_floor_ns: f64,
    pub launch_floor_ns: f64,
    /// Largest empirical reference across measured axes
    /// (`max(L_bytes, L_ops, L_io, L_launch)`). Surfaced even when
    /// `unknown_axes` is non-empty for diagnostics without claiming a full-axis
    /// [`ExecutionGap::Ratio`].
    pub partial_lower_bound_ns: f64,
    /// Full-axis unpadded reference (`max(L_bytes, L_ops, L_io)`), or `0.0`
    /// when any active positive-work axis is unmeasured.
    pub unpadded_max_ns: f64,
    /// Full-axis empirical reference
    /// (`max(L_bytes, L_ops, L_io, L_launch)`), or `0.0` when any active
    /// positive-work axis is unmeasured. Never adds `L_launch` on top of
    /// independent overlapped resource transfers.
    pub strengthened_lower_bound_ns: f64,
    /// Active physical axes with valid measured bounds.
    pub measured_axes: Vec<FloorAxis>,
    /// Active physical axes missing a valid measurement.
    pub unknown_axes: Vec<FloorAxis>,
    pub achieved_gb_s: f64,
    pub gap: ExecutionGap,
    /// Evidence behind the diagnostic ratio.
    bound_provenance: FloorBoundProvenance,
    pub ptxas: PtxasStats,
    /// Single-owner [`crate::FloorLedger`] when evaluated against
    /// [`MeasuredCeilings`] (e.g., `DeviceSpec` calibration).
    pub floor_ledger: Option<FloorLedger>,
    /// Independent audits must be supplied explicitly. A tensor byte count
    /// cannot establish compulsory work or a physical counter observation.
    pub three_factor: Option<ThreeFactorFloorReport>,
}

impl<K> ExecFloorSummary<K> {
    /// Attach the breakdown used for attribution. A pool label or a
    /// caller-supplied span cannot certify an independent physical bound.
    pub fn with_three_factor_report(mut self, report: ThreeFactorFloorReport) -> Self {
        self.three_factor = Some(report);
        self
    }

    /// Evaluate all five `floor.md` §4 investigation triggers on this summary's
    /// [`ThreeFactorFloorReport`] (empty when unmeasured / absent).
    pub fn evaluate_audit_triggers(&self) -> Vec<FloorAuditTrigger> {
        self.three_factor
            .as_ref()
            .map(ThreeFactorFloorReport::evaluate_audit_triggers)
            .unwrap_or_default()
    }

    pub fn bound_provenance(&self) -> FloorBoundProvenance {
        self.bound_provenance
    }

    /// Price the declared work against a measured device profile.
    pub fn from_profile(
        spec: HardwareFloorSpec,
        traffic: TrafficTotals<K>,
        flops: u64,
        observed_gpu_ns: f64,
        ptxas: PtxasStats,
    ) -> Self {
        let total_bytes = traffic.total_bytes();
        let io_floor_ns = match spec.io_floor_ns {
            Some(ns) if ns > 0.0 && ns.is_finite() => ns,
            _ => 0.0,
        };
        let has_work = total_bytes > 0 || flops > 0 || io_floor_ns > 0.0;
        let (measured_axes, unknown_axes) = spec.classify_axes(total_bytes, flops);
        let all_axes_measured = unknown_axes.is_empty();

        let bytes_floor_ns = match spec.peak_hbm_gb_s {
            Some(gb_s) if gb_s > 0.0 && gb_s.is_finite() => (total_bytes as f64) / gb_s,
            _ => 0.0,
        };
        // peak_compute_tflops = 1e12 FLOP/s = 1e3 FLOP/ns
        let compute_floor_ns = match spec.peak_compute_tflops {
            Some(tflops) if tflops > 0.0 && tflops.is_finite() => {
                (flops as f64) / (tflops * 1_000.0)
            }
            _ => 0.0,
        };
        let launch_floor_ns = match spec.launch_floor_ns {
            Some(launch_ns) if has_work && launch_ns >= 0.0 && launch_ns.is_finite() => launch_ns,
            _ => 0.0,
        };

        // Empirical comparison: max(L_bytes, L_ops, L_io, L_launch).
        // Never add launch_floor_ns on top of independent overlapped resource transfers.
        let partial_unpadded_max_ns = bytes_floor_ns.max(compute_floor_ns).max(io_floor_ns);
        let partial_lower_bound_ns = if has_work {
            partial_unpadded_max_ns.max(launch_floor_ns)
        } else {
            0.0
        };

        let (unpadded_max_ns, strengthened_lower_bound_ns) = if all_axes_measured {
            (partial_unpadded_max_ns, partial_lower_bound_ns)
        } else {
            (0.0, 0.0)
        };

        let achieved_gb_s = traffic.achieved_gb_s(observed_gpu_ns);
        let gap = ExecutionGap::from_observation(
            Some(observed_gpu_ns),
            strengthened_lower_bound_ns,
            has_work || !all_axes_measured,
        );
        let bound_provenance = if all_axes_measured && has_work {
            FloorBoundProvenance::EmpiricalRanking
        } else {
            FloorBoundProvenance::Unmeasured
        };

        Self {
            device_name: spec.device_name,
            traffic,
            flops,
            observed_gpu_ns,
            unpadded_bytes_floor_ns: bytes_floor_ns,
            unpadded_compute_floor_ns: compute_floor_ns,
            unpadded_io_floor_ns: io_floor_ns,
            launch_floor_ns,
            partial_lower_bound_ns,
            unpadded_max_ns,
            strengthened_lower_bound_ns,
            measured_axes,
            unknown_axes,
            achieved_gb_s,
            gap,
            bound_provenance,
            ptxas,
            floor_ledger: None,

            three_factor: None,
        }
    }

    /// Price explicit workload axes through the existing calibration ledger.
    #[allow(clippy::too_many_arguments)]
    pub fn from_ceilings<C: MeasuredCeilings>(
        ceilings: &C,
        device_name: impl Into<String>,
        executor: &ExecutorKey,
        store: &StoreKey,
        pipe: &PipeKind,
        rung: FloorRung,
        traffic: TrafficTotals<K>,
        flops: u64,
        observed_gpu_ns: f64,
        launch_boundary_us: f64,
        ptxas: PtxasStats,
    ) -> Result<Self, FloorError> {
        let total_bytes = traffic.total_bytes();
        let has_work = total_bytes > 0 || flops > 0;
        let compulsory_bytes = traffic.to_compulsory_bytes_by_store(store.clone());
        let compute_work = if flops > 0 {
            vec![EngineWork {
                pipe: pipe.clone(),
                compulsory_ops: flops as f64,
            }]
        } else {
            Vec::new()
        };
        let dispatch_count = u32::from(has_work);
        let measured_gap = MeasuredExecutionGap::from_components(
            dispatch_count,
            launch_boundary_us,
            0.0,
            0.0,
            0.0,
        )?;
        let measured_ledger = FloorLedger::compute(
            rung,
            ceilings,
            executor,
            compulsory_bytes,
            &compute_work,
            0.0,
            measured_gap,
        )?;

        let bytes_floor_ns = measured_ledger.l_bytes_ms * 1e6;
        let compute_floor_ns = measured_ledger.l_compute_ms * 1e6;
        let io_floor_ns = measured_ledger.l_comm_ms * 1e6;
        let launch_floor_ns = if has_work {
            launch_boundary_us * 1e3
        } else {
            0.0
        };
        let unpadded_max_ns = measured_ledger.l_floor_ms * 1e6;
        let strengthened_lower_bound_ns = if has_work {
            unpadded_max_ns.max(launch_floor_ns)
        } else {
            0.0
        };

        let mut measured_axes = Vec::new();
        if total_bytes > 0 {
            measured_axes.push(FloorAxis::Bytes);
        }
        if flops > 0 {
            measured_axes.push(FloorAxis::Compute);
        }
        if io_floor_ns > 0.0 {
            measured_axes.push(FloorAxis::Io);
        }
        if has_work {
            measured_axes.push(FloorAxis::Launch);
        }

        let achieved_gb_s = traffic.achieved_gb_s(observed_gpu_ns);
        let gap = ExecutionGap::from_observation(
            Some(observed_gpu_ns),
            strengthened_lower_bound_ns,
            has_work,
        );
        Ok(Self {
            device_name: device_name.into(),
            traffic,
            flops,
            observed_gpu_ns,
            unpadded_bytes_floor_ns: bytes_floor_ns,
            unpadded_compute_floor_ns: compute_floor_ns,
            unpadded_io_floor_ns: io_floor_ns,
            launch_floor_ns,
            partial_lower_bound_ns: strengthened_lower_bound_ns,
            unpadded_max_ns,
            strengthened_lower_bound_ns,
            measured_axes,
            unknown_axes: Vec::new(),
            achieved_gb_s,
            gap,
            bound_provenance: if has_work {
                FloorBoundProvenance::EmpiricalRanking
            } else {
                FloorBoundProvenance::Unmeasured
            },
            ptxas,
            floor_ledger: Some(measured_ledger),
            three_factor: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worked_example_from_floor_md_section3_telescopes_and_exposes_hidden_gaps() {
        // floor.md §3 worked example:
        // - 400 GB/s DRAM device, 8 concurrent requests sharing an 8K-token system prompt
        // - Compulsory: 2.0 GB unique KV prefix + 4.0 GB active dense/MoE weights = 6.0 GB -> L = 15 ms (15_000 us)
        // - Actual: 16.0 GB prefix KV (8x) + 8.0 GB weights (2x) = 24.0 GB -> T_overlapped = 60 ms (60_000 us)
        // - Serial 20 ms streamed expert transfer -> T_floor = 80 ms (80_000 us)
        // - Actual wall time = 81.6 ms (81_600 us) -> Factor 3 = 1.02
        // - An alternative took 18 ms, an observed ratio of 4.5333x.
        const GB: u64 = 1_000_000_000;
        let dram_pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "device_dram",
            Some(64 * GB),
            400.0,
            RateCeilingKind::Architectural,
            false,
        );
        let step_work = CompulsoryStepWork {
            batch_size: 8,
            dense_weight_bytes_star: 2 * GB,
            actual_dense_weight_bytes: 4 * GB,
            unique_shared_prefix_bytes_star: 2 * GB,
            actual_shared_prefix_bytes: 16 * GB,
            distinct_routed_partitions: 4,
            routed_partition_bytes_star: 2 * GB,
            actual_routed_partition_bytes: 4 * GB,
            dirty_write_pool: dram_pool.id,
            compulsory_persistent_write_bytes: 0,
            actual_dirty_write_bytes: 0,
        };
        let dram_audit = step_work.to_pool_resource_audit(&dram_pool, WorkEvidenceKind::Observed);
        assert!((dram_audit.compulsory_time_us() - 15_000.0).abs() < 1e-6);
        assert!((dram_audit.actual_time_us() - 60_000.0).abs() < 1e-6);
        assert!((dram_audit.excess_ratio - 4.0).abs() < 1e-12);

        let report = ThreeFactorFloorReport::from_audits(
            vec![dram_audit],
            0.0,
            80_000.0,
            81_600.0,
            Some(18_000.0),
        )
        .with_compulsory_step_work(step_work);

        assert!((report.conditional_lower_bound_us.unwrap() - 15_000.0).abs() < 1e-6);
        assert_eq!(report.empirical_reference_us, None);
        assert!((report.schedule_overlapped_us - 60_000.0).abs() < 1e-6);
        assert!((report.schedule_floor_us - 80_000.0).abs() < 1e-6);
        assert!((report.actual_us - 81_600.0).abs() < 1e-6);
        assert_eq!(report.observed_alternative_us, Some(18_000.0));

        assert!((report.factor1_work_reuse_and_relaxation.unwrap() - 4.0).abs() < 1e-12);
        assert!((report.factor2_overlap_and_span - (4.0 / 3.0)).abs() < 1e-12);
        assert!((report.factor3_kernel_efficiency - 1.02).abs() < 1e-12);

        // Exact telescoping identity: 4.0 * 1.3333... * 1.02 = 5.44 == 81.6 / 15.0.
        assert!((report.conditional_speedup_limit.unwrap() - 5.44).abs() < 1e-12);
        assert!(
            (report.telescoping_product().unwrap() - report.conditional_speedup_limit.unwrap())
                .abs()
                < 1e-12
        );

        // Observed ratio of 81.6 / 18.0.
        let observed_speedup = report.observed_speedup.expect("alternative observed");
        assert!((observed_speedup - (81.6 / 18.0)).abs() < 1e-12);
        assert!((observed_speedup - 4.533_333_333_333_333).abs() < 1e-9);

        let triggers = report.evaluate_audit_triggers();
        assert!(
            triggers.iter().any(|t| matches!(
                t,
                FloorAuditTrigger::NonCompulsoryTrafficTrigger {
                    pool_id,
                    excess_ratio,
                    evidence: WorkEvidenceKind::Observed,
                    ..
                } if *pool_id == dram_pool.id && (*excess_ratio - 4.0).abs() < 1e-12
            )),
            "expected NonCompulsoryTrafficTrigger for 4.0x DRAM excess, got {triggers:?}"
        );
        assert!(
            triggers.iter().any(|t| matches!(
                t,
                FloorAuditTrigger::CrossRequestReuseRegressionTrigger {
                    batch_size: 8,
                    shared_prefix_ratio,
                    ..
                } if (*shared_prefix_ratio - 8.0).abs() < 1e-12
            )),
            "expected CrossRequestReuseRegressionTrigger for 8x prefix KV, got {triggers:?}"
        );
        assert!(
            triggers.iter().any(|t| matches!(
                t,
                FloorAuditTrigger::OverlapAndLittlesLawTrigger {
                    factor2_overlap_and_span,
                    ..
                } if (*factor2_overlap_and_span - (4.0 / 3.0)).abs() < 1e-12
            )),
            "expected OverlapAndLittlesLawTrigger for 1.333x Factor 2, got {triggers:?}"
        );
        assert!(
            !triggers
                .iter()
                .any(|t| matches!(t, FloorAuditTrigger::BoundaryIntegrityViolation { .. })),
            "must NOT fire BoundaryIntegrityViolation when T_actual >= L_arch"
        );
    }

    #[test]
    fn two_transfer_counterexample_has_exact_model_ratios_and_zero_integrity_violation() {
        // floor.md §1 & §3: two unit transfers share one unit-capacity link and both must
        // finish before a unit kernel starts -> L = max(link load 2, DAG span 2) = 2,
        // T_overlapped = 2, T_floor = T_actual = 3 -> model ratios (1.0, 1.5, 1.0) with
        // zero BoundaryIntegrityViolation.
        let link_pool = ResourcePoolDescriptor::new(
            ResourcePoolId(7),
            "shared_link",
            None,
            1e6, // 1 unit per microsecond -> 2.0 us
            RateCeilingKind::Architectural,
            true,
        );
        let link_audit = ResourceWorkAudit::from_pool(&link_pool, 2.0, None, Some(2.0));
        let report = ThreeFactorFloorReport::from_audits(
            vec![link_audit],
            2.0, // DAG span = 2.0 us
            3.0, // T_floor = 3.0 us
            3.0, // T_actual = 3.0 us
            Some(3.0),
        );

        assert!((report.conditional_lower_bound_us.unwrap() - 2.0).abs() < 1e-12);
        assert!((report.schedule_overlapped_us - 2.0).abs() < 1e-12);
        assert!((report.schedule_floor_us - 3.0).abs() < 1e-12);
        assert!((report.factor1_work_reuse_and_relaxation.unwrap() - 1.0).abs() < 1e-12);
        assert!((report.factor2_overlap_and_span - 1.5).abs() < 1e-12);
        assert!((report.factor3_kernel_efficiency - 1.0).abs() < 1e-12);
        assert!((report.telescoping_product().unwrap() - 1.5).abs() < 1e-12);
        assert!((report.conditional_speedup_limit.unwrap() - 1.5).abs() < 1e-12);
        assert_eq!(report.observed_speedup, Some(1.0));

        let triggers = report.evaluate_audit_triggers();
        assert!(
            !triggers
                .iter()
                .any(|t| matches!(t, FloorAuditTrigger::BoundaryIntegrityViolation { .. })),
            "Astra counterexample must have zero BoundaryIntegrityViolation, got {triggers:?}"
        );
        assert!(
            !triggers
                .iter()
                .any(|t| matches!(t, FloorAuditTrigger::NonCompulsoryTrafficTrigger { .. })),
            "Astra counterexample has 1.0x work ratio, got {triggers:?}"
        );
    }

    #[test]
    fn empirical_probe_099x_does_not_trigger_boundary_integrity_while_architectural_095x_does() {
        // 100 MB at 1000 GB/s -> 100 us compulsory.
        let probe_pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(10),
            "dram_probe",
            None,
            1_000.0,
            RateCeilingKind::EmpiricalProbe,
            false,
        );
        let probe_audit =
            ResourceWorkAudit::from_pool(&probe_pool, 100_000_000.0, None, Some(100_000_000.0));
        let probe_report = ThreeFactorFloorReport::from_audits(
            vec![probe_audit.clone()],
            0.0,
            100.0,
            99.0, // 0.99x of EmpiricalProbe
            None,
        );
        // Empirical probes cannot establish conditional_lower_bound_us
        // or fabricate conditional_speedup_limit < 1.0 (e.g. 0.99x).
        assert_eq!(probe_report.conditional_lower_bound_us, None);
        assert_eq!(probe_report.architectural_lower_bound_us, None);
        assert_eq!(probe_report.factor1_work_reuse_and_relaxation, None);
        assert_eq!(probe_report.conditional_speedup_limit, None);
        assert_eq!(probe_report.telescoping_product(), None);
        assert_eq!(probe_report.empirical_reference_us, Some(100.0));
        let probe_triggers = probe_report.evaluate_audit_triggers();
        assert!(
            !probe_triggers
                .iter()
                .any(|t| matches!(t, FloorAuditTrigger::BoundaryIntegrityViolation { .. })),
            "0.99x of EmpiricalProbe must NOT trigger BoundaryIntegrityViolation, got {probe_triggers:?}"
        );

        // Mixed witness: an architectural pool (50 us) + an EmpiricalProbe pool (100 us)
        // with actual_us = 99 us must derive conditional_lower_bound_us strictly from the
        // architectural pool (50 us) and keep empirical_reference_us = Some(100.0).
        let arch_fast_pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(12),
            "dram_arch_50us",
            None,
            2_000.0, // 100 MB at 2000 GB/s -> 50 us compulsory
            RateCeilingKind::Architectural,
            false,
        );
        let arch_fast_audit =
            ResourceWorkAudit::from_pool(&arch_fast_pool, 100_000_000.0, None, Some(100_000_000.0));
        let mixed_report = ThreeFactorFloorReport::from_audits(
            vec![probe_audit, arch_fast_audit],
            0.0,
            100.0,
            99.0,
            None,
        );
        assert_eq!(mixed_report.conditional_lower_bound_us, Some(50.0));
        assert_eq!(mixed_report.architectural_lower_bound_us, Some(50.0));
        assert_eq!(mixed_report.empirical_reference_us, Some(100.0));
        assert!((mixed_report.conditional_speedup_limit.unwrap() - (99.0 / 50.0)).abs() < 1e-12);
        assert!(mixed_report.conditional_speedup_limit.unwrap() >= 1.0);
        assert!(
            (mixed_report.telescoping_product().unwrap()
                - mixed_report.conditional_speedup_limit.unwrap())
            .abs()
                < 1e-12
        );

        let arch_pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(11),
            "dram_datasheet",
            None,
            1_000.0,
            RateCeilingKind::Architectural,
            false,
        );
        let arch_audit =
            ResourceWorkAudit::from_pool(&arch_pool, 100_000_000.0, None, Some(100_000_000.0));
        // A user-supplied span can raise the conditional estimate. It cannot
        // change what the architectural pool by itself implies.
        let longer_span = ThreeFactorFloorReport::from_audits(
            vec![arch_audit.clone()],
            120.0,
            120.0,
            110.0,
            Some(90.0),
        );
        assert_eq!(longer_span.conditional_lower_bound_us, Some(120.0));
        assert_eq!(longer_span.architectural_lower_bound_us, Some(100.0));
        assert_eq!(longer_span.observed_speedup, Some(110.0 / 90.0));
        assert!(
            !longer_span
                .evaluate_audit_triggers()
                .iter()
                .any(|trigger| matches!(
                    trigger,
                    FloorAuditTrigger::BoundaryIntegrityViolation { .. }
                ))
        );
        let arch_report = ThreeFactorFloorReport::from_audits(
            vec![arch_audit],
            0.0,
            100.0,
            95.0, // 0.95x of Architectural ceiling -> impossible without residency/fidelity violation
            None,
        );
        assert_eq!(arch_report.architectural_lower_bound_us, Some(100.0));
        let arch_triggers = arch_report.evaluate_audit_triggers();
        assert!(
            arch_triggers.iter().any(|t| matches!(
                t,
                FloorAuditTrigger::BoundaryIntegrityViolation {
                    actual_us,
                    architectural_lower_bound_us,
                    violating_pools,
                } if (*actual_us - 95.0).abs() < 1e-9
                    && (*architectural_lower_bound_us - 100.0).abs() < 1e-9
                    && violating_pools == &vec![ResourcePoolId(11)]
            )),
            "0.95x of Architectural ceiling MUST trigger BoundaryIntegrityViolation, got {arch_triggers:?}"
        );
    }

    #[test]
    fn per_resource_audit_catches_arithmetic_regression_when_compulsory_bytes_is_1x() {
        // DRAM bytes are exact 1.00x (10 us), but extra MMA ops are 3.00x (10 us -> 30 us).
        let dram_pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "dram_bytes",
            None,
            1_000.0,
            RateCeilingKind::Architectural,
            false,
        );
        let mma_pool = ResourcePoolDescriptor::ops(
            ResourcePoolId(1),
            "mma_ops",
            100.0,
            RateCeilingKind::Architectural,
        );
        let dram = ResourceWorkAudit::from_pool(&dram_pool, 10_000_000.0, None, Some(10_000_000.0));
        let mma =
            ResourceWorkAudit::from_pool(&mma_pool, 1_000_000_000.0, None, Some(3_000_000_000.0));
        let report = ThreeFactorFloorReport::from_audits(vec![dram, mma], 0.0, 30.0, 30.0, None);
        assert!((report.factor1_work_reuse_and_relaxation.unwrap() - 3.0).abs() < 1e-12);
        let triggers = report.evaluate_audit_triggers();
        assert!(
            triggers.iter().any(|t| matches!(
                t,
                FloorAuditTrigger::NonCompulsoryTrafficTrigger {
                    pool_id,
                    label,
                    excess_ratio,
                    ..
                } if *pool_id == ResourcePoolId(1)
                    && label == "mma_ops"
                    && (*excess_ratio - 3.0).abs() < 1e-12
            )),
            "expected NonCompulsoryTrafficTrigger on binding mma_ops pool, got {triggers:?}"
        );
    }

    #[test]
    fn two_gpus_with_identical_vram_labels_audit_independently() {
        const GB: u64 = 1_000_000_000;
        const GIB: u64 = 1 << 30;

        let mut topology = MemoryTopology::new();
        let gpu0_pool = topology.register_pool(ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "VRAM",
            Some(24 * GIB),
            1_000.0,
            RateCeilingKind::Architectural,
            false,
        ));
        let gpu1_pool = topology.register_pool(ResourcePoolDescriptor::bytes(
            ResourcePoolId(1),
            "VRAM",
            Some(24 * GIB),
            1_000.0,
            RateCeilingKind::Architectural,
            false,
        ));
        let gpu0_storage = topology.register_storage_instance(StorageInstanceDescriptor::new(
            StorageInstanceId(0),
            gpu0_pool,
            SharingScope::Device,
            "VRAM",
        ));
        let gpu1_storage = topology.register_storage_instance(StorageInstanceDescriptor::new(
            StorageInstanceId(1),
            gpu1_pool,
            SharingScope::Device,
            "VRAM",
        ));

        // Two independent physical pools: combined capacity is 48 GiB.
        assert_eq!(topology.total_physical_capacity_bytes(), 48 * GIB);
        assert_eq!(topology.resolve_pool(gpu0_storage), ResourcePoolId(0));
        assert_eq!(topology.resolve_pool(gpu1_storage), ResourcePoolId(1));

        // GPU 0 is clean (1.0x excess); GPU 1 has 2.5x non-compulsory traffic.
        let mut ledger = topology.new_work_ledger();
        ledger.charge_storage(gpu0_storage, WorkEvidenceKind::Compulsory, (10 * GB) as f64);
        ledger.charge_storage(gpu0_storage, WorkEvidenceKind::Estimated, (10 * GB) as f64);
        ledger.charge_storage(gpu0_storage, WorkEvidenceKind::Observed, (10 * GB) as f64);

        ledger.charge_storage(gpu1_storage, WorkEvidenceKind::Compulsory, (10 * GB) as f64);
        ledger.charge_storage(gpu1_storage, WorkEvidenceKind::Estimated, (12 * GB) as f64);
        ledger.charge_storage(gpu1_storage, WorkEvidenceKind::Observed, (25 * GB) as f64);

        let audits = ledger.to_audits();
        assert_eq!(audits.len(), 2, "identical labels must never collide");
        assert_eq!(audits[0].pool_id, ResourcePoolId(0));
        assert_eq!(audits[0].label, "VRAM");
        assert!((audits[0].excess_ratio - 1.0).abs() < 1e-12);
        assert_eq!(audits[0].estimated_work, Some((10 * GB) as f64));
        assert_eq!(audits[0].observed_work, Some((10 * GB) as f64));

        assert_eq!(audits[1].pool_id, ResourcePoolId(1));
        assert_eq!(audits[1].label, "VRAM");
        assert!((audits[1].excess_ratio - 2.5).abs() < 1e-12);
        assert_eq!(audits[1].estimated_work, Some((12 * GB) as f64));
        assert_eq!(audits[1].observed_work, Some((25 * GB) as f64));

        // 25 GB / 1000 GB/s = 25_000 us binding on GPU 1.
        let report =
            ThreeFactorFloorReport::from_audits(audits.clone(), 0.0, 25_000.0, 25_000.0, None);
        assert!((report.conditional_lower_bound_us.unwrap() - 10_000.0).abs() < 1e-6);
        assert!((report.schedule_overlapped_us - 25_000.0).abs() < 1e-6);

        let triggers = report.evaluate_audit_triggers();
        let non_compulsory: Vec<_> = triggers
            .iter()
            .filter(|t| matches!(t, FloorAuditTrigger::NonCompulsoryTrafficTrigger { .. }))
            .collect();
        assert_eq!(
            non_compulsory.len(),
            1,
            "only GPU 1 should fire NonCompulsoryTrafficTrigger, got {non_compulsory:?}"
        );
        assert!(matches!(
            non_compulsory[0],
            FloorAuditTrigger::NonCompulsoryTrafficTrigger {
                pool_id: ResourcePoolId(1),
                label,
                excess_ratio,
                evidence: WorkEvidenceKind::Observed,
                ..
            } if label == "VRAM" && (*excess_ratio - 2.5).abs() < 1e-12
        ));

        // BoundaryIntegrityViolation reports both violating ResourcePoolIds unambiguously.
        let impossible = ThreeFactorFloorReport::from_audits(audits, 0.0, 25_000.0, 9_000.0, None);
        let bi_triggers = impossible.evaluate_audit_triggers();
        assert!(bi_triggers.iter().any(|t| matches!(
            t,
            FloorAuditTrigger::BoundaryIntegrityViolation {
                violating_pools,
                ..
            } if violating_pools == &vec![ResourcePoolId(0), ResourcePoolId(1)]
        )));
    }

    #[test]
    fn shared_uma_pool_aggregates_contending_cpu_and_gpu_views_once() {
        const GB: u64 = 1_000_000_000;
        const GIB: u64 = 1 << 30;

        let mut topology = MemoryTopology::new();
        let uma_pool = topology.register_pool(ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "Apple UMA",
            Some(64 * GIB),
            400.0, // 400 GB/s shared fabric
            RateCeilingKind::Architectural,
            true,
        ));
        let cpu_view = topology.register_storage_instance(StorageInstanceDescriptor::new(
            StorageInstanceId(0),
            uma_pool,
            SharingScope::Host,
            "CPU-UMA",
        ));
        let gpu_view = topology.register_storage_instance(StorageInstanceDescriptor::new(
            StorageInstanceId(1),
            uma_pool,
            SharingScope::Device,
            "GPU-UMA",
        ));

        // Aliasing views NEVER double-count physical capacity.
        assert_eq!(topology.total_physical_capacity_bytes(), 64 * GIB);
        assert_eq!(
            topology.aliasing_instances(uma_pool),
            vec![StorageInstanceId(0), StorageInstanceId(1)]
        );

        // Contending CPU + GPU crossings charge the SAME shared ResourcePoolId row once:
        // - Compulsory: 2 GB (CPU) + 4 GB (GPU) = 6 GB -> 15_000 us (NOT max(5_000, 10_000)!)
        // - Estimated:  2.5 GB (CPU) + 5.5 GB (GPU) = 8 GB
        // - Observed:   3 GB (CPU) + 9 GB (GPU) = 12 GB -> 30_000 us (NOT max(7_500, 22_500)!)
        let mut ledger = topology.new_work_ledger();
        ledger.charge_storage(cpu_view, WorkEvidenceKind::Compulsory, (2 * GB) as f64);
        ledger.charge_storage(cpu_view, WorkEvidenceKind::Estimated, 2.5 * (GB as f64));
        ledger.charge_storage(cpu_view, WorkEvidenceKind::Observed, (3 * GB) as f64);

        ledger.charge_storage(gpu_view, WorkEvidenceKind::Compulsory, (4 * GB) as f64);
        ledger.charge_storage(gpu_view, WorkEvidenceKind::Estimated, 5.5 * (GB as f64));
        ledger.charge_storage(gpu_view, WorkEvidenceKind::Observed, (9 * GB) as f64);

        let audits = ledger.to_audits();
        assert_eq!(
            audits.len(),
            1,
            "CPU and GPU views aliasing one UMA pool must collapse to a single pool row"
        );
        let uma_audit = &audits[0];
        assert_eq!(uma_audit.pool_id, ResourcePoolId(0));
        assert!((uma_audit.compulsory_work_star - (6 * GB) as f64).abs() < 1e-6);
        assert_eq!(uma_audit.estimated_work, Some(8.0 * (GB as f64)));
        assert_eq!(uma_audit.observed_work, Some((12 * GB) as f64));
        assert_eq!(uma_audit.actual_evidence, WorkEvidenceKind::Observed);
        assert!((uma_audit.excess_ratio - 2.0).abs() < 1e-12);

        let report = ThreeFactorFloorReport::from_audits(audits, 0.0, 30_000.0, 33_000.0, None);
        assert!((report.conditional_lower_bound_us.unwrap() - 15_000.0).abs() < 1e-6);
        assert!((report.schedule_overlapped_us - 30_000.0).abs() < 1e-6);
        assert!((report.factor1_work_reuse_and_relaxation.unwrap() - 2.0).abs() < 1e-12);
        assert!((report.factor2_overlap_and_span - 1.0).abs() < 1e-12);
        assert!((report.factor3_kernel_efficiency - 1.1).abs() < 1e-12);
        assert!(
            (report.telescoping_product().unwrap() - report.conditional_speedup_limit.unwrap())
                .abs()
                < 1e-12
        );

        let triggers = report.evaluate_audit_triggers();
        assert!(
            triggers.iter().any(|t| matches!(
                t,
                FloorAuditTrigger::NonCompulsoryTrafficTrigger {
                    pool_id: ResourcePoolId(0),
                    excess_ratio,
                    evidence: WorkEvidenceKind::Observed,
                    ..
                } if (*excess_ratio - 2.0).abs() < 1e-12
            )),
            "expected NonCompulsoryTrafficTrigger on shared UMA pool, got {triggers:?}"
        );
    }

    #[test]
    #[should_panic(expected = "duplicate ResourcePoolId(0)")]
    fn duplicate_resource_pool_id_in_three_factor_report_is_rejected() {
        let pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "UMA",
            None,
            400.0,
            RateCeilingKind::Architectural,
            true,
        );
        let a = ResourceWorkAudit::from_pool(&pool, 1_000.0, None, Some(1_000.0));
        let b = ResourceWorkAudit::from_pool(&pool, 2_000.0, None, Some(2_000.0));
        let _ = ThreeFactorFloorReport::from_audits(vec![a, b], 0.0, 1.0, 1.0, None);
    }

    #[test]
    fn empirical_timing_does_not_invent_compulsory_work_or_a_span() {
        let summary = ExecFloorSummary::from_profile(
            HardwareFloorSpec::measured("probe", 50.0, 100.0, 10.0),
            TrafficTotals::from_per_tensor(vec![TensorTraffic {
                tensor: 7,
                read_bytes: 1000,
                write_bytes: 0,
            }]),
            0,
            40.0,
            PtxasStats::default(),
        );
        assert_eq!(summary.gap, ExecutionGap::Ratio(2.0));
        assert_eq!(
            summary.bound_provenance(),
            FloorBoundProvenance::EmpiricalRanking
        );
        assert!(summary.three_factor.is_none());
        assert!(summary.evaluate_audit_triggers().is_empty());
        for t in [f64::NAN, f64::INFINITY, -1.0] {
            assert_eq!(
                ExecutionGap::from_observation(Some(t), 1.0, true),
                ExecutionGap::Unknown
            );
        }
    }

    #[test]
    fn three_factor_does_not_clamp_when_conditional_lower_bound_exceeds_schedule() {
        let pool = ResourcePoolDescriptor::bytes(
            ResourcePoolId(0),
            "HBM",
            None,
            1_000.0,
            RateCeilingKind::Architectural,
            true,
        );
        // Compulsory lower bound = 2 MB / 1000 GB/s = 2.0 us, while observed
        // schedule work is only 1 MB -> 1.0 us (a lower-bound violation that
        // must surface as factor1 < 1.0 rather than being clamped away).
        let audit = ResourceWorkAudit::from_pool(
            &pool,
            2_000_000.0,
            None,
            Some(1_000_000.0),
        );
        let report = ThreeFactorFloorReport::from_audits(vec![audit], 0.0, 1.0, 1.0, None);
        assert!((report.conditional_lower_bound_us.unwrap() - 2.0).abs() < 1e-12);
        assert!((report.schedule_overlapped_us - 1.0).abs() < 1e-12);
        assert!(report.factor1_work_reuse_and_relaxation.unwrap() < 1.0);
    }
}
