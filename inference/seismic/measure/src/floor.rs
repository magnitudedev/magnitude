//! Conditional service bounds, empirical estimates and an offline paging reference.
//!
//! [`ServiceTimeBound`] inverts a [`ServiceEnvelope`] declared for the same
//! problem and service window as its exact demand. A sustained rate alone
//! leaves finite elapsed time unknown.
//!
//! [`FloorLedger`] prices caller-supplied mandatory work with [`MeasuredCeilings`].
//! Its historical `l_*` fields are empirical estimates. A probe can undershoot
//! achievable bandwidth, and measured pipe overlap depends on the workload.
//! Neither establishes an architectural upper rate or a certified lower bound.
//!
//! Sum work on the same physical resource. Take the maximum across distinct
//! resources and a supplied dependency span as an optimistic overlap model.
//! This does not establish that the resources can overlap in execution.
//! [`ExecutionGap`] and [`CandidateTraffic`] describe additional scheduled work.

pub mod execution;
mod service;
pub use service::{
    check_scope_match, ComparisonScope, ComputeOpConvention, ComputeServiceAxis,
    FloorComparison, MeasuredExecutionTime, PhysicalTensorSlice, ProblemIdentity,
    ResidencyScope, Service, ServiceDemand, ServiceEnvelope, ServiceRatio, ServiceTimeBound, ServiceWindow,
    TimingBoundary, UnknownGapReason,
};
pub use execution::RateCeilingKind;

pub use crate::calibration::TransferHop;
use crate::calibration::{
    CalibrationError, ContentionDomainKey, ExecutorKey, MeasuredCeilings, PipeKind,
    SharedExecutionUnit, StoreKey, TransferRouteKey,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

/// Errors returned when constructing an [`ExecutionGap`] or computing a [`FloorLedger`].
#[derive(Clone, Debug, PartialEq)]
pub enum FloorError {
    /// Invalid input parameter (e.g., negative, non-finite, or zero `k`).
    InvalidInput(String),
    /// Underlying calibrated hardware ceiling lookup or validation error.
    Calibration(CalibrationError),
}

impl fmt::Display for FloorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => f.write_str(msg),
            Self::Calibration(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for FloorError {}

impl From<CalibrationError> for FloorError {
    fn from(err: CalibrationError) -> Self {
        Self::Calibration(err)
    }
}

/// Workload description for the measurement window. Callers supply the
/// actual unpadded work for this contract. The tag cannot infer compression,
/// reuse or acceptance, so reported times cover the window as a whole.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FloorRung {
    /// Exact single-row workload.
    Rung0ExactM1,
    /// Amortized `M=k` contract (speculative verify / batching): active weights amortized across `k` tokens.
    Rung1AmortizedMk { k: u32 },
    /// Alpha-relaxed contract (precision, operand packing, KV narrowing, sparsity).
    Rung2AlphaRelaxed { alpha: f64 },
}

/// Compulsory compute work attributed to an orthogonal [`PipeKind`].
#[derive(Debug, Clone, PartialEq)]
pub struct EngineWork {
    pub pipe: PipeKind,
    /// Total compulsory operations (e.g. FLOPs or integer MACs).
    pub compulsory_ops: f64,
}

/// Compulsory compute work attributed to a specific [`ExecutorKey`] in a multi-device system.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceEngineWork {
    pub executor: ExecutorKey,
    pub work: EngineWork,
}

/// Explicit routing specification for a [`CollectiveTransfer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransferRouting {
    /// Single direct transfer `(src -> dst)` on `bus_domain`.
    Direct {
        src: StoreKey,
        dst: StoreKey,
        bus_domain: ContentionDomainKey,
    },
    /// Explicitly staged multi-hop transfer (e.g., `GPU0 -> HostRam -> GPU1`),
    /// declared structurally rather than inferred from adjacent slice entries.
    ExplicitStaged { hops: Vec<TransferHop> },
    /// End-to-end transfer `(src -> dst)` whose estimated duration comes from the measured
    /// directed pair curve `ceilings.transfer_us(src, dst, ...)` while shared-bus byte
    /// accounting (e.g. `2B` across an intermediate `HostRam` staging store) is charged
    /// across the explicit physical `hops`.
    MeasuredStaged {
        src: StoreKey,
        dst: StoreKey,
        hops: Vec<TransferHop>,
    },
}

/// Compulsory inter-device / collective transfer attributed to an explicit direct link
/// or explicitly staged hop chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectiveTransfer {
    pub routing: TransferRouting,
    /// Compulsory payload bytes transferred.
    pub compulsory_bytes: u64,
    /// Queue depth used to query the measured `(size, QD)` [`TransferCurve`](crate::calibration::TransferCurve).
    pub queue_depth: u32,
}

impl CollectiveTransfer {
    /// Construct a direct single-hop collective transfer `(src -> dst)` on `bus_domain`.
    pub fn direct(
        src: StoreKey,
        dst: StoreKey,
        bus_domain: ContentionDomainKey,
        compulsory_bytes: u64,
        queue_depth: u32,
    ) -> Self {
        Self {
            routing: TransferRouting::Direct {
                src,
                dst,
                bus_domain,
            },
            compulsory_bytes,
            queue_depth,
        }
    }

    /// Construct an explicitly staged multi-hop collective transfer.
    pub fn staged(hops: Vec<TransferHop>, compulsory_bytes: u64, queue_depth: u32) -> Self {
        Self {
            routing: TransferRouting::ExplicitStaged { hops },
            compulsory_bytes,
            queue_depth,
        }
    }

    /// Construct a staged transfer whose route duration uses the measured directed
    /// `(src -> dst)` curve while shared-bus byte accounting is charged across `hops`.
    pub fn measured_staged(
        src: StoreKey,
        dst: StoreKey,
        hops: Vec<TransferHop>,
        compulsory_bytes: u64,
        queue_depth: u32,
    ) -> Self {
        Self {
            routing: TransferRouting::MeasuredStaged { src, dst, hops },
            compulsory_bytes,
            queue_depth,
        }
    }
}

/// Mandatory bytes on a physical bus or memory pool. Retain distinct
/// routes for the optional execution-gap calculation.
#[derive(Default)]
struct DomainTraffic<'a> {
    bytes: u64,
    routes: BTreeSet<(&'a StoreKey, &'a StoreKey)>,
    explicit_bus: bool,
}

#[derive(Default)]
struct TransferTraffic<'a> {
    // A measured size/queue-depth curve is queried once per directed route.
    routes: BTreeMap<(&'a StoreKey, &'a StoreKey), (u64, u32)>,
    domains: BTreeMap<&'a ContentionDomainKey, DomainTraffic<'a>>,
}

impl<'a> TransferTraffic<'a> {
    fn collect<C: MeasuredCeilings>(
        ceilings: &'a C,
        transfers: &'a [CollectiveTransfer],
    ) -> Result<Self, FloorError> {
        let mut traffic = Self::default();
        for t in transfers.iter().filter(|t| t.compulsory_bytes > 0) {
            match &t.routing {
                TransferRouting::Direct {
                    src,
                    dst,
                    bus_domain,
                } => {
                    if src != dst {
                        traffic.route(src, dst, t)?;
                        traffic.hop(ceilings, src, dst, bus_domain, t.compulsory_bytes)?;
                    }
                }
                TransferRouting::ExplicitStaged { hops }
                | TransferRouting::MeasuredStaged { hops, .. } => {
                    if hops.is_empty()
                        || hops.iter().any(|hop| hop.src == hop.dst)
                        || hops.windows(2).any(|w| w[0].dst != w[1].src)
                    {
                        return Err(FloorError::InvalidInput(
                            "staged routes require a nonempty contiguous chain of physical hops"
                                .into(),
                        ));
                    }
                    if let TransferRouting::MeasuredStaged { src, dst, .. } = &t.routing {
                        if *src != hops[0].src || *dst != hops[hops.len() - 1].dst || src == dst {
                            return Err(FloorError::InvalidInput(
                                "measured route endpoints disagree with staged hops".into(),
                            ));
                        }
                        traffic.route(src, dst, t)?;
                    }
                    for hop in hops {
                        if matches!(t.routing, TransferRouting::ExplicitStaged { .. }) {
                            traffic.route(&hop.src, &hop.dst, t)?;
                        }
                        traffic.hop(
                            ceilings,
                            &hop.src,
                            &hop.dst,
                            &hop.bus_domain,
                            t.compulsory_bytes,
                        )?;
                    }
                }
            }
        }
        Ok(traffic)
    }

    fn route(
        &mut self,
        src: &'a StoreKey,
        dst: &'a StoreKey,
        t: &CollectiveTransfer,
    ) -> Result<(), FloorError> {
        let (bytes, depth) = self.routes.entry((src, dst)).or_insert((0, t.queue_depth));
        if *depth == 0 || *depth != t.queue_depth {
            return Err(FloorError::InvalidInput(format!(
                "aggregate {src} -> {dst} requires one positive queue depth"
            )));
        }
        *bytes = bytes
            .checked_add(t.compulsory_bytes)
            .ok_or_else(|| FloorError::InvalidInput("route byte count overflow".into()))?;
        Ok(())
    }

    fn hop<C: MeasuredCeilings>(
        &mut self,
        ceilings: &'a C,
        src: &'a StoreKey,
        dst: &'a StoreKey,
        bus: &'a ContentionDomainKey,
        bytes: u64,
    ) -> Result<(), FloorError> {
        // Each hop traverses the bus once. A distinct endpoint pool also
        // services a read or write. Do not count a bus alias twice.
        let pools = [
            ceilings.store_shared_pool_domain(src),
            ceilings.store_shared_pool_domain(dst),
        ];
        for domain in std::iter::once(bus).chain(pools.into_iter().flatten().filter(|d| *d != bus))
        {
            let load = self.domains.entry(domain).or_default();
            load.bytes = load
                .bytes
                .checked_add(bytes)
                .ok_or_else(|| FloorError::InvalidInput("domain byte count overflow".into()))?;
            load.routes.insert((src, dst));
            load.explicit_bus |= domain == bus;
        }
        Ok(())
    }
}

/// Padded / physical candidate traffic kept strictly separate from unpadded
/// compulsory logical work (`FloorLedger::compulsory_bytes_by_store`).
///
/// Alignment padding, tile-rounding overread, scratch spill, and speculative
/// candidate traffic live here and NEVER alter [`FloorLedger::l_bytes_ms`] or
/// [`FloorLedger::l_floor_ms`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CandidateTraffic {
    /// Total physical bytes moved by a specific candidate per store (including
    /// compulsory bytes plus any alignment/tile padding or spills).
    pub physical_bytes_by_store: BTreeMap<StoreKey, u64>,
    /// Extra padded / non-compulsory bytes per store (`physical.saturating_sub(compulsory)`).
    pub padding_bytes_by_store: BTreeMap<StoreKey, u64>,
    /// Additional time (ms) attributable strictly to padded/non-compulsory traffic
    /// above the unpadded compulsory `l_bytes_ms`.
    pub padding_overhead_ms: f64,
}

impl CandidateTraffic {
    /// Compute [`CandidateTraffic`] by comparing candidate `physical_bytes_by_store`
    /// against unpadded `compulsory_bytes_by_store` under `ceilings`.
    ///
    /// Guarantees `padding_overhead_ms >= 0.0` and never mutates compulsory work.
    pub fn from_physical_bytes<C: MeasuredCeilings>(
        ceilings: &C,
        compulsory_bytes_by_store: &BTreeMap<StoreKey, u64>,
        physical_bytes_by_store: BTreeMap<StoreKey, u64>,
    ) -> Result<Self, FloorError> {
        let mut padding_bytes_by_store = BTreeMap::new();
        for (store, &phys) in &physical_bytes_by_store {
            let comp = compulsory_bytes_by_store.get(store).copied().unwrap_or(0);
            let pad = phys.saturating_sub(comp);
            if pad > 0 {
                padding_bytes_by_store.insert(store.clone(), pad);
            }
        }
        let unpadded_ms = store_service_ms(ceilings, compulsory_bytes_by_store)?.0;
        let physical_ms = store_service_ms(ceilings, &physical_bytes_by_store)?.0;
        let padding_overhead_ms = (physical_ms - unpadded_ms).max(0.0);
        Ok(Self {
            physical_bytes_by_store,
            padding_bytes_by_store,
            padding_overhead_ms,
        })
    }

    /// Total padded/non-compulsory bytes across all stores.
    pub fn total_padding_bytes(&self) -> u64 {
        self.padding_bytes_by_store
            .values()
            .fold(0u64, |acc, &b| acc.saturating_add(b))
    }
}

fn store_service_ms<C: MeasuredCeilings>(
    ceilings: &C,
    bytes_by_store: &BTreeMap<StoreKey, u64>,
) -> Result<(f64, BTreeMap<ContentionDomainKey, u128>), FloorError> {
    let mut l_bytes_ms = 0.0f64;
    let mut shared_pool_bytes: BTreeMap<ContentionDomainKey, u128> = BTreeMap::new();
    for (store, &bytes) in bytes_by_store {
        if bytes == 0 {
            continue;
        }
        let bw_gbs = ceilings.store_peak_bw_gbs(store)?.get().get();
        if !bw_gbs.is_finite() || bw_gbs <= 0.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field: "MeasuredCeilings.store_peak_bw_gbs",
                value: bw_gbs,
            }
            .into());
        }
        let port_ms = bytes as f64 / (bw_gbs * 1e6);
        if port_ms > l_bytes_ms {
            l_bytes_ms = port_ms;
        }
        if let Some(pool_domain) = ceilings.store_shared_pool_domain(store) {
            *shared_pool_bytes.entry(pool_domain.clone()).or_insert(0) += u128::from(bytes);
        }
    }
    for (pool_domain, &total_bytes) in &shared_pool_bytes {
        if let Some(pool_bw) = ceilings.shared_pool_bw_gbs(pool_domain)? {
            let pool_bw_gbs = pool_bw.get().get();
            if !pool_bw_gbs.is_finite() || pool_bw_gbs <= 0.0 {
                return Err(CalibrationError::InvalidMeasurement {
                    field: "MeasuredCeilings.shared_pool_bw_gbs",
                    value: pool_bw_gbs,
                }
                .into());
            }
            let pool_ms = total_bytes as f64 / (pool_bw_gbs * 1e6);
            if pool_ms > l_bytes_ms {
                l_bytes_ms = pool_ms;
            }
        }
    }
    Ok((l_bytes_ms, shared_pool_bytes))
}

/// Compute the explicit bus-contention gap (ms) incurred when `>= 2` distinct directed
/// collective transfers contend on the same shared [`ContentionDomainKey`].
///
/// This penalty belongs in [`ExecutionGap::bus_contention_ms`] and is NEVER folded into
/// [`FloorLedger::l_comm_ms`] or [`FloorLedger::l_floor_ms`].
pub fn collective_bus_contention_gap_ms<C: MeasuredCeilings>(
    ceilings: &C,
    transfers: &[CollectiveTransfer],
) -> Result<f64, FloorError> {
    let traffic = TransferTraffic::collect(ceilings, transfers)?;
    let mut max_penalty_ms = 0.0f64;
    for (domain, load) in traffic.domains {
        if !load.explicit_bus || load.routes.len() < 2 {
            continue;
        }
        let total_bytes = load.bytes;
        let spec = ceilings.contention_domain(domain)?;
        spec.validate()?;
        let unpadded_ms = total_bytes as f64 / (spec.peak_bw_gbs.get().get() * 1e6);
        let contended_ms = total_bytes as f64 / (spec.effective_concurrent_bw_gbs() * 1e6);
        let penalty_ms = (contended_ms - unpadded_ms).max(0.0);
        if penalty_ms > max_penalty_ms {
            max_penalty_ms = penalty_ms;
        }
    }
    Ok(max_penalty_ms)
}

/// Compute the explicit bus-contention gap (ms) across causally **serial** communication phases,
/// where transfers inside each phase execute concurrently and distinct phases execute serially.
pub fn collective_phases_bus_contention_gap_ms<C: MeasuredCeilings>(
    ceilings: &C,
    phases: &[&[CollectiveTransfer]],
) -> Result<f64, FloorError> {
    let mut total_penalty_ms = 0.0f64;
    for phase in phases {
        total_penalty_ms += collective_bus_contention_gap_ms(ceilings, phase)?;
    }
    Ok(total_penalty_ms)
}

/// Explicit execution gap above the modeled service time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExecutionGap {
    pub dispatch_count: u32,
    pub launch_boundary_us: f64,
    /// `dispatch_count * launch_boundary_us / 1e3` (never hidden in `l_bytes_ms`).
    pub dispatch_overhead_ms: f64,
    /// Host synchronization / command-buffer commit stalls (ms).
    pub host_sync_ms: f64,
    /// Shared-bus contention collision penalty (ms).
    pub bus_contention_ms: f64,
    /// Residual kernel under-utilization gap (ms).
    pub underutilization_ms: f64,
    /// Extra time (ms) from padded / non-compulsory candidate traffic (never hidden in `l_bytes_ms`).
    pub padding_overhead_ms: f64,
}

impl ExecutionGap {
    /// Construct an `ExecutionGap` deriving `dispatch_overhead_ms` directly from
    /// `(dispatch_count, launch_boundary_us)` with `padding_overhead_ms = 0.0`.
    pub fn from_components(
        dispatch_count: u32,
        launch_boundary_us: f64,
        host_sync_ms: f64,
        bus_contention_ms: f64,
        underutilization_ms: f64,
    ) -> Result<Self, FloorError> {
        for (name, val) in [
            ("launch_boundary_us", launch_boundary_us),
            ("host_sync_ms", host_sync_ms),
            ("bus_contention_ms", bus_contention_ms),
            ("underutilization_ms", underutilization_ms),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FloorError::InvalidInput(format!(
                    "ExecutionGap.{name} must be finite and >= 0, got {val}"
                )));
            }
        }
        let dispatch_overhead_ms = (dispatch_count as f64 * launch_boundary_us) / 1e3;
        Ok(Self {
            dispatch_count,
            launch_boundary_us,
            dispatch_overhead_ms,
            host_sync_ms,
            bus_contention_ms,
            underutilization_ms,
            padding_overhead_ms: 0.0,
        })
    }

    /// Attach explicit padding/candidate-traffic overhead (ms), keeping it strictly
    /// in [`ExecutionGap`] and never in [`FloorLedger::l_floor_ms`].
    pub fn with_padding_overhead_ms(
        mut self,
        padding_overhead_ms: f64,
    ) -> Result<Self, FloorError> {
        if !padding_overhead_ms.is_finite() || padding_overhead_ms < 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "ExecutionGap.padding_overhead_ms must be finite and >= 0, got {padding_overhead_ms}"
            )));
        }
        self.padding_overhead_ms = padding_overhead_ms;
        Ok(self)
    }

    /// Total execution gap above the modeled service time (ms).
    pub fn total_gap_ms(&self) -> f64 {
        self.dispatch_overhead_ms
            + self.host_sync_ms
            + self.bus_contention_ms
            + self.underutilization_ms
            + self.padding_overhead_ms
    }
}

/// Empirical service estimates in milliseconds for a single measurement
/// window. The caller supplies distinct local work and transfer payloads.
/// Counting copy traffic in both inputs would charge the same bytes twice.
#[derive(Debug, Clone, PartialEq)]
pub struct FloorLedger {
    pub rung: FloorRung,
    /// Local compulsory bytes, excluding traffic already described by transfers.
    pub compulsory_bytes_by_store: BTreeMap<StoreKey, u64>,
    /// Optional physical traffic kept separate from compulsory work.
    pub candidate_traffic: Option<CandidateTraffic>,
    /// Transfer bytes on each declared bus and shared endpoint pool.
    pub collective_bytes_by_domain: BTreeMap<ContentionDomainKey, u64>,
    /// Memory service, including all simultaneous users of each active store pool.
    pub l_bytes_ms: f64,
    /// Measured pipe service with measured ALU/MMA overlap when available.
    pub l_compute_ms: f64,
    /// Transfer service across directed routes and contention domains.
    pub l_comm_ms: f64,
    /// Caller-supplied dependency span.
    pub critical_path_ms: f64,
    /// Maximum empirical service time and span. A faster execution is possible.
    pub l_floor_ms: f64,
    /// Explicit execution gap (dispatch overhead, host sync, bus contention, underutilization, padding).
    pub gap: ExecutionGap,
}

impl FloorLedger {
    /// Compute a single-executor (`P == 1`) `FloorLedger` from unpadded compulsory work,
    /// strictly [`MeasuredCeilings`], and an explicit [`ExecutionGap`].
    pub fn compute<C: MeasuredCeilings>(
        rung: FloorRung,
        ceilings: &C,
        executor: &ExecutorKey,
        compulsory_bytes_by_store: BTreeMap<StoreKey, u64>,
        compute_work: &[EngineWork],
        critical_path_ms: f64,
        gap: ExecutionGap,
    ) -> Result<Self, FloorError> {
        ceilings.check_executor(executor)?;
        let device_work: Vec<DeviceEngineWork> = compute_work
            .iter()
            .cloned()
            .map(|work| DeviceEngineWork {
                executor: executor.clone(),
                work,
            })
            .collect();
        Self::compute_multi_device(
            rung,
            ceilings,
            compulsory_bytes_by_store,
            &device_work,
            &[],
            critical_path_ms,
            gap,
        )
    }

    /// Compute a unified `FloorLedger` for both `P == 1` and `P >= 2` executors,
    /// accounting for per-store unpadded logical traffic, per-executor compute work, and directed
    /// inter-device [`CollectiveTransfer`]s across shared physical contention domains.
    pub fn compute_multi_device<C: MeasuredCeilings>(
        rung: FloorRung,
        ceilings: &C,
        compulsory_bytes_by_store: BTreeMap<StoreKey, u64>,
        compute_work: &[DeviceEngineWork],
        collective_transfers: &[CollectiveTransfer],
        critical_path_ms: f64,
        gap: ExecutionGap,
    ) -> Result<Self, FloorError> {
        match rung {
            FloorRung::Rung0ExactM1 => {}
            FloorRung::Rung1AmortizedMk { k } => {
                if k == 0 {
                    return Err(FloorError::InvalidInput(
                        "FloorRung::Rung1AmortizedMk requires k > 0".to_string(),
                    ));
                }
            }
            FloorRung::Rung2AlphaRelaxed { alpha } => {
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(FloorError::InvalidInput(format!(
                        "FloorRung::Rung2AlphaRelaxed requires finite alpha > 0, got {alpha}"
                    )));
                }
            }
        }
        if !critical_path_ms.is_finite() || critical_path_ms < 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "critical_path_ms must be finite and >= 0, got {critical_path_ms}"
            )));
        }

        // Retain pool loads for the joint store and transfer service estimate.
        let (mut l_bytes_ms, store_pool_bytes) =
            store_service_ms(ceilings, &compulsory_bytes_by_store)?;

        // Estimate per-executor service from measured ALU/MMA concurrency `alpha in [0, 1]`.
        let mut ops_by_exec: BTreeMap<ExecutorKey, BTreeMap<PipeKind, f64>> = BTreeMap::new();
        for dw in compute_work {
            if !dw.work.compulsory_ops.is_finite() || dw.work.compulsory_ops < 0.0 {
                return Err(FloorError::InvalidInput(format!(
                    "compulsory_ops for ({}, {:?}) must be finite and >= 0, got {}",
                    dw.executor, dw.work.pipe, dw.work.compulsory_ops
                )));
            }
            if dw.work.compulsory_ops == 0.0 {
                continue;
            }
            *ops_by_exec
                .entry(dw.executor.clone())
                .or_default()
                .entry(dw.work.pipe.clone())
                .or_insert(0.0) += dw.work.compulsory_ops;
        }
        let mut l_compute_ms = 0.0f64;
        for (executor, pipe_ops) in ops_by_exec {
            let alpha = match ceilings.alu_matrix_concurrency(&executor)? {
                Some(measured) => {
                    let a = measured.get().get();
                    if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                        return Err(CalibrationError::InvalidMeasurement {
                            field: "PipeRateMap.alu_matrix_concurrency",
                            value: a,
                        }
                        .into());
                    }
                    a
                }
                None => 1.0,
            };
            let mut t_vec_ms = 0.0f64;
            let mut t_mat_ms = 0.0f64;
            for (pipe, &total_ops) in &pipe_ops {
                if !total_ops.is_finite() {
                    return Err(FloorError::InvalidInput(
                        "aggregate operation count overflow".into(),
                    ));
                }
                let rate_gops = ceilings.pipe_rate_gops(&executor, pipe)?.get().get();
                if !rate_gops.is_finite() || rate_gops <= 0.0 {
                    return Err(CalibrationError::InvalidMeasurement {
                        field: "PipeRateMap.rate_gops",
                        value: rate_gops,
                    }
                    .into());
                }
                let op_ms = total_ops / (rate_gops * 1e6);
                match pipe {
                    PipeKind::Matrix(_) => {
                        if op_ms > t_mat_ms {
                            t_mat_ms = op_ms;
                        }
                    }
                    _ => {
                        if op_ms > t_vec_ms {
                            t_vec_ms = op_ms;
                        }
                    }
                }
            }
            let mut exec_compute_ms =
                t_vec_ms.max(t_mat_ms) + (1.0 - alpha) * t_vec_ms.min(t_mat_ms);
            // Enforce joint throughput inequalities for every shared physical
            // execution unit (M3: never take `max` over pipes sharing one unit).
            for unit in ceilings.shared_execution_units(&executor)? {
                unit.validate()?;
                let mut normalized_ms = 0.0_f64;
                for (pipe, rate) in &unit.pipe_rates_gops {
                    if let Some(&ops) = pipe_ops.get(pipe) {
                        normalized_ms += ops / (rate.get().get() * 1e6);
                    }
                }
                let unit_ms = normalized_ms / unit.joint_capacity.get().get();
                if unit_ms > exec_compute_ms {
                    exec_compute_ms = unit_ms;
                }
            }
            if exec_compute_ms > l_compute_ms {
                l_compute_ms = exec_compute_ms;
            }
        }

        // Price one aggregate per measured route. Fragmenting the input
        // ledger cannot manufacture additional fixed startup latencies.
        // For explicit stages these are per-hop service demands. A required
        // sequence of stages belongs in the supplied dependency span.
        let traffic = TransferTraffic::collect(ceilings, collective_transfers)?;
        let mut l_comm_ms = 0.0f64;
        let mut port_participants: Vec<(TransferRouteKey, u64)> = Vec::new();
        for ((src, dst), (bytes, depth)) in traffic.routes {
            let transfer_us = ceilings.transfer_us(src, dst, bytes, depth)?;
            if !transfer_us.is_finite() || transfer_us <= 0.0 {
                return Err(CalibrationError::InvalidMeasurement {
                    field: "MeasuredCeilings.transfer_us",
                    value: transfer_us,
                }
                .into());
            }
            l_comm_ms = l_comm_ms.max(transfer_us / 1e3);
            port_participants.push((TransferRouteKey::new(src.clone(), dst.clone()), bytes));
        }
        // Apply topology-derived PortServiceModel directional/aggregate port cuts
        // whenever registered routes are present on `ceilings.port_service_model()`.
        if let Some(port_model) = ceilings.port_service_model() {
            let registered: Vec<(TransferRouteKey, u64)> = port_participants
                .iter()
                .filter(|(route, _)| port_model.incidences.contains_key(route))
                .cloned()
                .collect();
            if !registered.is_empty() {
                let eval = port_model
                    .evaluate_concurrent_set(&registered)
                    .map_err(|err| FloorError::InvalidInput(err.to_string()))?;
                l_comm_ms = l_comm_ms.max(eval.aggregate_service_floor_us / 1e3);
            }
        }
        let mut collective_bytes_by_domain = BTreeMap::new();
        for (domain, load) in traffic.domains {
            let bw = if load.explicit_bus {
                let spec = ceilings.contention_domain(domain)?;
                spec.validate()?;
                if let Some(port_model) = &spec.port_service_model {
                    let registered: Vec<(TransferRouteKey, u64)> = port_participants
                        .iter()
                        .filter(|(route, _)| port_model.incidences.contains_key(route))
                        .cloned()
                        .collect();
                    if !registered.is_empty() {
                        let eval = port_model
                            .evaluate_concurrent_set(&registered)
                            .map_err(|err| FloorError::InvalidInput(err.to_string()))?;
                        l_comm_ms = l_comm_ms.max(eval.aggregate_service_floor_us / 1e3);
                    }
                }
                spec.peak_bw_gbs.get().get()
            } else {
                ceilings
                    .shared_pool_bw_gbs(domain)?
                    .ok_or_else(|| CalibrationError::MissingContentionDomain(domain.clone()))?
                    .get()
                    .get()
            };
            if !bw.is_finite() || bw <= 0.0 {
                return Err(CalibrationError::InvalidMeasurement {
                    field: "shared domain bandwidth",
                    value: bw,
                }
                .into());
            }
            let bytes = u128::from(load.bytes);
            l_comm_ms = l_comm_ms.max(bytes as f64 / (bw * 1e6));
            if let Some(&store_bytes) = store_pool_bytes.get(domain) {
                // The store and copy engine share this physical service.
                l_bytes_ms = l_bytes_ms.max((store_bytes + bytes) as f64 / (bw * 1e6));
            }
            collective_bytes_by_domain.insert(domain.clone(), load.bytes);
        }

        let l_floor_ms = l_bytes_ms
            .max(l_compute_ms)
            .max(l_comm_ms)
            .max(critical_path_ms);
        if !l_floor_ms.is_finite() {
            return Err(FloorError::InvalidInput(
                "empirical service time overflow".into(),
            ));
        }

        Ok(Self {
            rung,
            compulsory_bytes_by_store,
            candidate_traffic: None,
            collective_bytes_by_domain,
            l_bytes_ms,
            l_compute_ms,
            l_comm_ms,
            critical_path_ms,
            l_floor_ms,
            gap,
        })
    }

    /// Attach candidate physical/padded traffic to this ledger while keeping
    /// [`Self::compulsory_bytes_by_store`], [`Self::l_bytes_ms`], and
    /// [`Self::l_floor_ms`] strictly unchanged.
    ///
    /// Charges the excess `padding_overhead_ms` into [`ExecutionGap::padding_overhead_ms`].
    pub fn with_candidate_traffic<C: MeasuredCeilings>(
        mut self,
        ceilings: &C,
        physical_bytes_by_store: BTreeMap<StoreKey, u64>,
    ) -> Result<Self, FloorError> {
        let traffic = CandidateTraffic::from_physical_bytes(
            ceilings,
            &self.compulsory_bytes_by_store,
            physical_bytes_by_store,
        )?;
        self.gap = self
            .gap
            .with_padding_overhead_ms(traffic.padding_overhead_ms)?;
        self.candidate_traffic = Some(traffic);
        Ok(self)
    }

    /// Predicted wall time from empirical service and explicit execution gap, in ms.
    pub fn predicted_wall_ms(&self) -> f64 {
        self.l_floor_ms + self.gap.total_gap_ms()
    }

    /// Fraction of the modeled wall time attributed to service and span.
    pub fn efficiency_ratio(&self) -> f64 {
        let wall = self.predicted_wall_ms();
        if wall <= 0.0 {
            1.0
        } else {
            self.l_floor_ms / wall
        }
    }
}

/// Canonicalize and merge overlapping or adjacent physical backing slices by
/// `(backing_id, byte_offset, byte_len)` interval union so shared weights or
/// state slices are deduplicated cleanly and charged at most once.
pub fn normalize_physical_slices(
    slices: &[PhysicalTensorSlice],
) -> Result<Vec<PhysicalTensorSlice>, FloorError> {
    if slices.is_empty() {
        return Ok(Vec::new());
    }
    let mut ranges: Vec<(u64, u64, u64)> = Vec::with_capacity(slices.len());
    for s in slices {
        if s.byte_len == 0 {
            continue;
        }
        let end = s.byte_offset.checked_add(s.byte_len).ok_or_else(|| {
            FloorError::InvalidInput("PhysicalTensorSlice byte_offset + byte_len overflow".into())
        })?;
        ranges.push((s.backing_id, s.byte_offset, end));
    }
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64, u64)> = Vec::with_capacity(ranges.len());
    for (id, start, end) in ranges {
        if let Some(last) = merged.last_mut() {
            if last.0 == id && start <= last.2 {
                last.2 = last.2.max(end);
                continue;
            }
        }
        merged.push((id, start, end));
    }
    Ok(merged
        .into_iter()
        .map(|(backing_id, start, end)| PhysicalTensorSlice {
            backing_id,
            byte_offset: start,
            byte_len: end - start,
        })
        .collect())
}

/// Merge overlapping or aliased physical backing slices by `(backing_id, byte_range)`
/// interval union and return the exact deduplicated byte footprint.
fn union_physical_slices_bytes(slices: &[PhysicalTensorSlice]) -> Result<u128, FloorError> {
    let merged = normalize_physical_slices(slices)?;
    let mut total: u128 = 0;
    for s in merged {
        total = total.checked_add(u128::from(s.byte_len)).ok_or_else(|| {
            FloorError::InvalidInput("whole-step compulsory external byte footprint overflow".into())
        })?;
    }
    Ok(total)
}

/// Whole-step compulsory external I/O demand across the step boundary.
///
/// Enforces the one-way simulation invariant (`L_step <= inf_{p legal} T(p | S, C)`):
/// ONLY tensors that EVERY legal schedule (including full-step megakernel fusion)
/// must read from or write to external memory belong here:
/// - `weight_read_slices`: read-only model weights required by the step,
/// - `state_read_slices`: cross-step persistent state / step inputs read at entry,
/// - `state_write_slices`: cross-step persistent state / step outputs written at exit.
///
/// Intermediate activations produced and consumed within the step are NEVER
/// included because a legal fused schedule can keep them entirely on-chip.
/// All read slices (`weights U state_reads`) are deduplicated by physical
/// `(backing_id, byte_offset, byte_len)` interval union so weights/state shared
/// across launches are charged AT MOST ONCE.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepExternalIoDemand {
    pub weight_read_slices: Vec<PhysicalTensorSlice>,
    pub state_read_slices: Vec<PhysicalTensorSlice>,
    pub state_write_slices: Vec<PhysicalTensorSlice>,
}

impl StepExternalIoDemand {
    /// Exact deduplicated external read bytes (`union(weights, state_reads)`).
    pub fn compulsory_read_bytes(&self) -> Result<u128, FloorError> {
        let mut all_reads =
            Vec::with_capacity(self.weight_read_slices.len() + self.state_read_slices.len());
        all_reads.extend_from_slice(&self.weight_read_slices);
        all_reads.extend_from_slice(&self.state_read_slices);
        union_physical_slices_bytes(&all_reads)
    }

    /// Exact deduplicated external write bytes (`union(state_writes)`).
    pub fn compulsory_write_bytes(&self) -> Result<u128, FloorError> {
        union_physical_slices_bytes(&self.state_write_slices)
    }
}

/// Whole-step compulsory arithmetic work that EVERY legal realization under the
/// semantic & precision contract must execute.
///
/// Leave a field `0` whenever the contract allows an algebraic shortcut that
/// avoids those operations. Never populate from a single chosen provider's
/// padded tile work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepComputeDemand {
    /// Compulsory matrix/contraction FLOPs (2 FLOPs per MAC) required by every legal realization.
    pub compulsory_matrix_flops: u128,
    /// Compulsory vector/elementwise FLOPs required by every legal realization.
    pub compulsory_vector_flops: u128,
}

/// Provenance of a physical-service lower bound (M3).
///
/// Any bound relying on empirical peak throughput, a restricted route family,
/// or a bounded residency assumption MUST be explicitly tagged `Conditional`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundProvenance {
    /// Holds unconditionally from architectural limits across all legal realizations.
    Unconditional,
    /// Conditional on the explicitly listed physical or modeling premises.
    Conditional { premises: Vec<String> },
}

impl BoundProvenance {
    pub fn is_conditional(&self) -> bool {
        matches!(self, Self::Conditional { .. })
    }

    pub fn premises(&self) -> &[String] {
        match self {
            Self::Unconditional => &[],
            Self::Conditional { premises } => premises.as_slice(),
        }
    }
}

/// Admissible initial residency across an external memory cut (M3).
///
/// Across a memory cut where `Q` required bytes must reach the consumer and at
/// most `C` can already reside on its side, at least `max(0, Q - C)` bytes must
/// cross the cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidencyCut {
    /// Cold external memory (`C = 0` initially resident).
    ColdDram,
    /// At most `max_resident_bytes` (`C`) can initially reside on-chip; at least
    /// `max(0, Q - C)` bytes must cross the memory cut.
    BoundedOnChip { max_resident_bytes: u128 },
    /// Unbounded warm cache (no cold DRAM crossing forced).
    UnboundedWarmCache,
}

impl From<ResidencyScope> for ResidencyCut {
    fn from(scope: ResidencyScope) -> Self {
        match scope {
            ResidencyScope::ColdDram => Self::ColdDram,
            ResidencyScope::WarmCache => Self::UnboundedWarmCache,
        }
    }
}

impl ResidencyCut {
    /// Exact unavoidable bytes crossing the memory cut: `max(0, Q - C)`.
    pub const fn crossing_bytes(self, required_bytes: u128) -> u128 {
        match self {
            Self::ColdDram => required_bytes,
            Self::BoundedOnChip { max_resident_bytes } => {
                required_bytes.saturating_sub(max_resident_bytes)
            }
            Self::UnboundedWarmCache => 0,
        }
    }

    pub const fn to_residency_scope(self) -> ResidencyScope {
        match self {
            Self::ColdDram => ResidencyScope::ColdDram,
            Self::BoundedOnChip { .. } | Self::UnboundedWarmCache => ResidencyScope::WarmCache,
        }
    }
}

/// One physical-service cut certificate (M3):
/// - Demand lower bound over all legal realizations: `y . d(p) >= b_y` (`demand_lower_bound`)
/// - Joint physical-service upper bound over all machine histories:
///   `y . d(p) <= c_y * T(p) + a_y` (`rate_per_us * T + initial_credit`)
/// yielding `T* >= max(0, (b_y - a_y) / c_y)`.
///
/// For steady state over `N` completed steps (`steps >= 1`), `b_y(N)` bounds the
/// `N`-step common interval and `a_y` is spent ONCE (never `N` cold starts):
/// `T_step* >= max(0, (b_y(N) - a_y) / (N * c_y))`.
#[derive(Clone, Debug, PartialEq)]
pub struct ServiceCutCertificate {
    pub label: String,
    pub demand_lower_bound: f64,
    pub initial_credit: f64,
    pub rate_per_us: f64,
    pub steps: u64,
    pub provenance: BoundProvenance,
}

impl ServiceCutCertificate {
    pub fn validate(&self) -> Result<(), FloorError> {
        if self.label.trim().is_empty() {
            return Err(FloorError::InvalidInput(
                "ServiceCutCertificate.label must be non-empty".into(),
            ));
        }
        if !self.demand_lower_bound.is_finite() || self.demand_lower_bound < 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "ServiceCutCertificate '{}' demand_lower_bound must be finite and >= 0, got {}",
                self.label, self.demand_lower_bound
            )));
        }
        if !self.initial_credit.is_finite() || self.initial_credit < 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "ServiceCutCertificate '{}' initial_credit must be finite and >= 0, got {}",
                self.label, self.initial_credit
            )));
        }
        if !self.rate_per_us.is_finite() || self.rate_per_us <= 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "ServiceCutCertificate '{}' rate_per_us must be finite and > 0, got {}",
                self.label, self.rate_per_us
            )));
        }
        if self.steps == 0 {
            return Err(FloorError::InvalidInput(format!(
                "ServiceCutCertificate '{}' steps must be >= 1",
                self.label
            )));
        }
        Ok(())
    }

    /// Per-step certified lower bound `max(0, (b_y - a_y) / (N * c_y))` in microseconds.
    pub fn per_step_floor_us(&self) -> Result<f64, FloorError> {
        self.validate()?;
        let net = (self.demand_lower_bound - self.initial_credit).max(0.0);
        let us = net / (self.steps as f64 * self.rate_per_us);
        if !us.is_finite() || us < 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "ServiceCutCertificate '{}' produced non-finite bound {us}",
                self.label
            )));
        }
        Ok(us)
    }
}

/// Independent hardware peak rate envelope for [`StepSemanticFloor`].
///
/// Explicitly separates [`RateCeilingKind::Architectural`] (independent datasheet
/// / physical port ceiling) from [`RateCeilingKind::EmpiricalProbe`] (conditional
/// reference derived from measured service rates).
///
/// Supports separate directional Read and Write external memory channels (permitting
/// full-duplex overlap), adding a shared `external_mem_peak_gb_s` aggregate cap only
/// where physically warranted, plus optional `shared_compute_unit_capacity` (`gamma`)
/// for a joint throughput inequality when Matrix and Vector share one physical unit.
#[derive(Clone, Debug, PartialEq)]
pub struct StepHardwarePeakEnvelope {
    /// Shared aggregate external memory bandwidth in decimal GB/s (`1e9 B/s = 1e3 B/us`).
    /// Set ONLY when a shared Read+Write aggregate cap is physically warranted.
    pub external_mem_peak_gb_s: Option<f64>,
    /// Separate external memory Read channel peak bandwidth in decimal GB/s (full-duplex).
    pub external_mem_read_peak_gb_s: Option<f64>,
    /// Separate external memory Write channel peak bandwidth in decimal GB/s (full-duplex).
    pub external_mem_write_peak_gb_s: Option<f64>,
    /// Peak matrix compute throughput in decimal TFLOP/s (`1e12 FLOPs/s = 1e6 FLOPs/us`).
    pub matrix_compute_peak_tflop_s: Option<f64>,
    /// Peak vector compute throughput in decimal TFLOP/s (`1e12 FLOPs/s = 1e6 FLOPs/us`).
    pub vector_compute_peak_tflop_s: Option<f64>,
    /// Optional joint simultaneous-issue capacity factor `gamma in (0, 2]` when Matrix
    /// and Vector share one physical execution unit:
    /// `matrix_flops / R_mat + vector_flops / R_vec <= gamma * T`.
    pub shared_compute_unit_capacity: Option<f64>,
    /// Architectural physical ceiling vs conditional empirical probe ceiling.
    pub ceiling_kind: RateCeilingKind,
    /// Human-readable provenance of these peak ceilings.
    pub envelope_assumption: String,
}

impl StepHardwarePeakEnvelope {
    /// Construct an envelope from aggregate external memory + compute pipe peaks.
    pub fn from_aggregate_and_pipes(
        external_mem_peak_gb_s: Option<f64>,
        matrix_compute_peak_tflop_s: Option<f64>,
        vector_compute_peak_tflop_s: Option<f64>,
        ceiling_kind: RateCeilingKind,
        envelope_assumption: impl Into<String>,
    ) -> Self {
        Self {
            external_mem_peak_gb_s,
            external_mem_read_peak_gb_s: None,
            external_mem_write_peak_gb_s: None,
            matrix_compute_peak_tflop_s,
            vector_compute_peak_tflop_s,
            shared_compute_unit_capacity: None,
            ceiling_kind,
            envelope_assumption: envelope_assumption.into(),
        }
    }

    /// Configure separate directional Read and Write external memory channels
    /// with an optional physically warranted shared aggregate cap.
    pub fn with_directional_memory(
        mut self,
        read_peak_gb_s: Option<f64>,
        write_peak_gb_s: Option<f64>,
        aggregate_peak_gb_s: Option<f64>,
    ) -> Self {
        self.external_mem_read_peak_gb_s = read_peak_gb_s;
        self.external_mem_write_peak_gb_s = write_peak_gb_s;
        self.external_mem_peak_gb_s = aggregate_peak_gb_s;
        self
    }

    /// Attach a joint simultaneous-issue capacity factor `gamma in (0, 2]` for a
    /// physical execution unit shared by Matrix and Vector pipes.
    pub fn with_shared_compute_unit(mut self, joint_capacity: f64) -> Self {
        self.shared_compute_unit_capacity = Some(joint_capacity);
        self
    }

    pub fn validate(&self) -> Result<(), FloorError> {
        if self.envelope_assumption.trim().is_empty() {
            return Err(FloorError::InvalidInput(
                "StepHardwarePeakEnvelope.envelope_assumption must be non-empty".into(),
            ));
        }
        for (name, opt) in [
            ("external_mem_peak_gb_s", self.external_mem_peak_gb_s),
            ("external_mem_read_peak_gb_s", self.external_mem_read_peak_gb_s),
            ("external_mem_write_peak_gb_s", self.external_mem_write_peak_gb_s),
            ("matrix_compute_peak_tflop_s", self.matrix_compute_peak_tflop_s),
            ("vector_compute_peak_tflop_s", self.vector_compute_peak_tflop_s),
        ] {
            if let Some(v) = opt {
                if !v.is_finite() || v <= 0.0 {
                    return Err(FloorError::InvalidInput(format!(
                        "StepHardwarePeakEnvelope.{name} must be finite and > 0, got {v}"
                    )));
                }
            }
        }
        if let Some(gamma) = self.shared_compute_unit_capacity {
            if !gamma.is_finite() || gamma <= 0.0 || gamma > 2.0 {
                return Err(FloorError::InvalidInput(format!(
                    "StepHardwarePeakEnvelope.shared_compute_unit_capacity must be in (0, 2], got {gamma}"
                )));
            }
        }
        Ok(())
    }

    pub fn is_architectural(&self) -> bool {
        self.ceiling_kind == RateCeilingKind::Architectural
    }
}

/// One legal realization route in an alternative-route relaxation (M3).
///
/// When a computation can legally run on Matrix OR Vector paths, or as a fused
/// single-issue instruction rather than two separate issues, enumerate the legal
/// routes and pass them to [`StepSemanticFloor::compute_over_legal_routes`] so
/// the floor minimizes across all legal routes and never bills one fused
/// instruction as two mandatory physical issues.
#[derive(Clone, Debug, PartialEq)]
pub struct StepRouteAlternative {
    pub label: String,
    pub io: StepExternalIoDemand,
    pub compute: StepComputeDemand,
    pub unavoidable_causal_span_us: f64,
    pub extra_cuts: Vec<ServiceCutCertificate>,
}

/// Dominant binding axis of a [`StepSemanticFloor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepFloorAxis {
    ExternalMemory,
    MatrixCompute,
    VectorCompute,
    SharedComputeUnit,
    CausalSpan,
    ServiceCut,
    Unbounded,
}

/// Independent whole-step semantic lower bound `L_step <= inf_{p legal} T(p | S, C)`.
///
/// Independent sibling of the realization pricer sharing only hardware peaks:
/// changing a provider or pricer never changes `L_step`.
///
/// Computed strictly from whole-step compulsory external I/O (weights + cross-step
/// state reads/writes, excluding fusion-eliminable intermediate activations) under
/// residency cuts `max(0, Q - C)`, steady-state `N`-step credit amortization
/// `(b_y(N) - a_y) / (N * c_y)`, directional duplex/aggregate memory channels,
/// shared execution unit joint throughput inequalities, extra physical-service
/// cut certificates, and proved unavoidable causal span.
///
/// NEVER constructed by summing per-launch floors (`launch_floor_sum_us`).
#[derive(Clone, Debug, PartialEq)]
pub struct StepSemanticFloor {
    pub residency: ResidencyScope,
    pub residency_cut: ResidencyCut,
    pub timing_boundary: TimingBoundary,
    pub ceiling_kind: RateCeilingKind,
    pub provenance: BoundProvenance,
    pub steps: u64,
    pub initial_credit_bytes: u128,
    pub compulsory_external_read_bytes: u128,
    pub compulsory_external_write_bytes: u128,
    /// Total compulsory external bytes charged across the `steps` window after
    /// subtracting admissible initial residency `C` once (`max(0, Q - C)`).
    pub compulsory_external_bytes: u128,
    pub compulsory_matrix_flops: u128,
    pub compulsory_vector_flops: u128,
    pub memory_floor_us: Option<f64>,
    pub matrix_compute_floor_us: Option<f64>,
    pub vector_compute_floor_us: Option<f64>,
    pub shared_compute_unit_floor_us: Option<f64>,
    pub causal_span_us: f64,
    pub cuts: Vec<ServiceCutCertificate>,
    /// Whole-step lower bound `L_step = max(max_y max(0, (b_y - a_y)/(N c_y)), causal_span_us)`.
    pub step_floor_us: f64,
    pub dominant_axis: StepFloorAxis,
    pub envelope_assumption: String,
}

/// Evaluation of a [`StepSemanticFloor`] against a measured whole-step execution
/// duration `U_actual ± uncertainty_us` at a declared [`TimingBoundary`].
///
/// `step_floor_fraction = step_floor_us / actual_step_us` is NEVER clamped to `1.0`.
/// Whenever `actual_step_us + uncertainty_us < step_floor_us`, `falsified` is `true`
/// and `gap_reason` is `Some(UnknownGapReason::MeasurementBelowBound)`.
#[derive(Clone, Debug, PartialEq)]
pub struct StepFloorEvaluation {
    pub floor: StepSemanticFloor,
    pub actual_step_us: f64,
    pub uncertainty_us: f64,
    pub measured_boundary: TimingBoundary,
    /// Unclamped ratio `L_step / U_actual` (may exceed `1.0` when falsified).
    pub step_floor_fraction: f64,
    /// True iff `U_actual + uncertainty_us < L_step` (on matching timing boundary).
    pub falsified: bool,
    pub gap_reason: Option<UnknownGapReason>,
}

impl StepSemanticFloor {
    /// Compute the independent whole-step semantic lower bound `L_step` for 1 step.
    ///
    /// Returns `Err` if the envelope is invalid or if no positive certified axis
    /// exists for the demanded work.
    pub fn compute(
        io: &StepExternalIoDemand,
        compute: StepComputeDemand,
        envelope: &StepHardwarePeakEnvelope,
        residency: ResidencyScope,
        timing_boundary: TimingBoundary,
    ) -> Result<Self, FloorError> {
        Self::compute_with_cuts(
            io,
            compute,
            envelope,
            ResidencyCut::from(residency),
            timing_boundary,
            1,
            0,
            0.0,
            &[],
            false,
        )
    }

    /// Compute the full M3 physical-service cut lower bound over `steps` (`N >= 1`)
    /// completed steps with admissible initial residency `residency_cut` (`max(0, Q - C)`),
    /// initial burst credit `initial_credit_bytes` spent ONCE across `N` steps,
    /// directional Read/Write vs optional aggregate memory channels, shared compute
    /// unit joint throughput inequality, extra [`ServiceCutCertificate`]s, and
    /// proved `unavoidable_causal_span_us`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_with_cuts(
        io: &StepExternalIoDemand,
        compute: StepComputeDemand,
        envelope: &StepHardwarePeakEnvelope,
        residency_cut: ResidencyCut,
        timing_boundary: TimingBoundary,
        steps: u64,
        initial_credit_bytes: u128,
        unavoidable_causal_span_us: f64,
        extra_cuts: &[ServiceCutCertificate],
        restricted_route_family: bool,
    ) -> Result<Self, FloorError> {
        envelope.validate()?;
        if steps == 0 {
            return Err(FloorError::InvalidInput(
                "StepSemanticFloor requires steps >= 1".into(),
            ));
        }
        if !unavoidable_causal_span_us.is_finite() || unavoidable_causal_span_us < 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "unavoidable_causal_span_us must be finite and >= 0, got {unavoidable_causal_span_us}"
            )));
        }

        let mut premises = Vec::new();
        if envelope.ceiling_kind == RateCeilingKind::EmpiricalProbe {
            premises.push(format!(
                "empirical_peak_ceiling: {}",
                envelope.envelope_assumption
            ));
        }
        if restricted_route_family {
            premises.push("restricted_route_family".into());
        }
        if let ResidencyCut::BoundedOnChip { max_resident_bytes } = residency_cut {
            premises.push(format!("bounded_on_chip_residency<={max_resident_bytes}B"));
        }
        for c in extra_cuts {
            c.validate()?;
            if let BoundProvenance::Conditional { premises: p } = &c.provenance {
                premises.extend(p.iter().cloned());
            }
        }
        let base_provenance = if premises.is_empty() {
            BoundProvenance::Unconditional
        } else {
            BoundProvenance::Conditional {
                premises: premises.clone(),
            }
        };

        let read_bytes = io.compulsory_read_bytes()?;
        let write_bytes = io.compulsory_write_bytes()?;
        let raw_external_bytes = read_bytes.checked_add(write_bytes).ok_or_else(|| {
            FloorError::InvalidInput("compulsory external read + write bytes overflow".into())
        })?;
        // Residency cut `max(0, Q - C)` across the N-step common interval:
        // initial residency `C` is spent ONCE over all `steps` (never N cold starts).
        let read_crossing_bytes = residency_cut.crossing_bytes(read_bytes);
        let write_crossing_bytes = match residency_cut {
            ResidencyCut::UnboundedWarmCache => 0,
            ResidencyCut::ColdDram | ResidencyCut::BoundedOnChip { .. } => write_bytes,
        };
        let compulsory_external_bytes = residency_cut.crossing_bytes(raw_external_bytes);

        let mut cuts = Vec::new();
        let mut memory_floor_us: Option<f64> = None;
        let mut push_mem_cut = |label: &str, crossing: u128, gb_s: f64| -> Result<(), FloorError> {
            let cert = ServiceCutCertificate {
                label: label.to_owned(),
                demand_lower_bound: crossing as f64,
                initial_credit: initial_credit_bytes as f64,
                rate_per_us: gb_s * 1e3,
                steps,
                provenance: base_provenance.clone(),
            };
            let us = cert.per_step_floor_us()?;
            memory_floor_us = Some(memory_floor_us.map_or(us, |prev| prev.max(us)));
            cuts.push(cert);
            Ok(())
        };

        // Separate directional channels permit full-duplex Read||Write overlap.
        if let Some(read_gb_s) = envelope.external_mem_read_peak_gb_s {
            if read_crossing_bytes > 0 {
                push_mem_cut("external_memory_read", read_crossing_bytes, read_gb_s)?;
            }
        }
        if let Some(write_gb_s) = envelope.external_mem_write_peak_gb_s {
            if write_crossing_bytes > 0 {
                push_mem_cut("external_memory_write", write_crossing_bytes, write_gb_s)?;
            }
        }
        // Shared aggregate Read+Write cap applies ONLY when explicitly provided.
        if let Some(agg_gb_s) = envelope.external_mem_peak_gb_s {
            if compulsory_external_bytes > 0 {
                push_mem_cut(
                    "external_memory_aggregate",
                    compulsory_external_bytes,
                    agg_gb_s,
                )?;
            }
        }

        // For compute pipes, divide by the fastest legal rate that can execute
        // the work so a faster legal pipe can never beat the floor relaxation.
        let effective_matrix_tflop_s = match (
            envelope.matrix_compute_peak_tflop_s,
            envelope.vector_compute_peak_tflop_s,
        ) {
            (Some(m), Some(v)) => Some(m.max(v)),
            (Some(m), None) => Some(m),
            (None, Some(v)) => Some(v),
            (None, None) => None,
        };
        let matrix_compute_floor_us =
            match (compute.compulsory_matrix_flops, effective_matrix_tflop_s) {
                (0, _) | (_, None) => None,
                (flops, Some(tflop_s)) => {
                    let cert = ServiceCutCertificate {
                        label: "matrix_compute".into(),
                        demand_lower_bound: flops as f64,
                        initial_credit: 0.0,
                        rate_per_us: tflop_s * 1e6,
                        steps,
                        provenance: base_provenance.clone(),
                    };
                    let us = cert.per_step_floor_us()?;
                    cuts.push(cert);
                    Some(us)
                }
            };
        let vector_compute_floor_us =
            match (compute.compulsory_vector_flops, envelope.vector_compute_peak_tflop_s) {
                (0, _) | (_, None) => None,
                (flops, Some(tflop_s)) => {
                    let cert = ServiceCutCertificate {
                        label: "vector_compute".into(),
                        demand_lower_bound: flops as f64,
                        initial_credit: 0.0,
                        rate_per_us: tflop_s * 1e6,
                        steps,
                        provenance: base_provenance.clone(),
                    };
                    let us = cert.per_step_floor_us()?;
                    cuts.push(cert);
                    Some(us)
                }
            };

        // Shared execution unit joint throughput inequality (M3):
        // `(mat_flops / R_mat + vec_flops / R_vec) <= gamma * T`.
        let shared_compute_unit_floor_us = match (
            envelope.shared_compute_unit_capacity,
            envelope.matrix_compute_peak_tflop_s,
            envelope.vector_compute_peak_tflop_s,
        ) {
            (Some(gamma), Some(m_tflop_s), Some(v_tflop_s))
                if compute.compulsory_matrix_flops > 0 || compute.compulsory_vector_flops > 0 =>
            {
                let norm_us = (compute.compulsory_matrix_flops as f64) / (m_tflop_s * 1e6)
                    + (compute.compulsory_vector_flops as f64) / (v_tflop_s * 1e6);
                let cert = ServiceCutCertificate {
                    label: "shared_compute_unit_joint".into(),
                    demand_lower_bound: norm_us,
                    initial_credit: 0.0,
                    rate_per_us: gamma,
                    steps,
                    provenance: base_provenance.clone(),
                };
                let us = cert.per_step_floor_us()?;
                cuts.push(cert);
                Some(us)
            }
            _ => None,
        };

        let mut extra_cut_floor_us: Option<f64> = None;
        for cert in extra_cuts {
            let us = cert.per_step_floor_us()?;
            extra_cut_floor_us = Some(extra_cut_floor_us.map_or(us, |prev| prev.max(us)));
            cuts.push(cert.clone());
        }

        let mut step_floor_us = 0.0_f64;
        let mut dominant_axis = StepFloorAxis::Unbounded;
        let mut has_certified_axis = false;
        for (axis, candidate) in [
            (StepFloorAxis::ExternalMemory, memory_floor_us),
            (StepFloorAxis::MatrixCompute, matrix_compute_floor_us),
            (StepFloorAxis::VectorCompute, vector_compute_floor_us),
            (StepFloorAxis::SharedComputeUnit, shared_compute_unit_floor_us),
            (StepFloorAxis::ServiceCut, extra_cut_floor_us),
            (
                StepFloorAxis::CausalSpan,
                (unavoidable_causal_span_us > 0.0).then_some(unavoidable_causal_span_us),
            ),
        ] {
            if let Some(us) = candidate {
                if !us.is_finite() || us < 0.0 {
                    return Err(FloorError::InvalidInput(format!(
                        "non-finite StepSemanticFloor component on {axis:?}: {us}"
                    )));
                }
                has_certified_axis = true;
                if us > step_floor_us || (dominant_axis == StepFloorAxis::Unbounded && us == 0.0) {
                    step_floor_us = us;
                    dominant_axis = axis;
                }
            }
        }
        if !has_certified_axis {
            return Err(FloorError::InvalidInput(
                "StepSemanticFloor has no certified positive compulsory axis under this residency and envelope"
                    .into(),
            ));
        }

        Ok(Self {
            residency: residency_cut.to_residency_scope(),
            residency_cut,
            timing_boundary,
            ceiling_kind: envelope.ceiling_kind,
            provenance: base_provenance,
            steps,
            initial_credit_bytes,
            compulsory_external_read_bytes: read_bytes,
            compulsory_external_write_bytes: write_bytes,
            compulsory_external_bytes,
            compulsory_matrix_flops: compute.compulsory_matrix_flops,
            compulsory_vector_flops: compute.compulsory_vector_flops,
            memory_floor_us,
            matrix_compute_floor_us,
            vector_compute_floor_us,
            shared_compute_unit_floor_us,
            causal_span_us: unavoidable_causal_span_us,
            cuts,
            step_floor_us,
            dominant_axis,
            envelope_assumption: envelope.envelope_assumption.clone(),
        })
    }

    /// Minimize the physical-service cut floor over a set of legal alternative
    /// routes (M3: e.g. Matrix vs Vector path, or fused single-issue vs unfused).
    ///
    /// Returns the minimum `L_step` across all legal routes so no legal route can
    /// undercut the bound. Sets `Conditional` provenance whenever
    /// `!exhaustive_over_all_legal_realizations`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_over_legal_routes(
        routes: &[StepRouteAlternative],
        envelope: &StepHardwarePeakEnvelope,
        residency_cut: ResidencyCut,
        timing_boundary: TimingBoundary,
        steps: u64,
        initial_credit_bytes: u128,
        exhaustive_over_all_legal_realizations: bool,
    ) -> Result<Self, FloorError> {
        if routes.is_empty() {
            return Err(FloorError::InvalidInput(
                "StepSemanticFloor::compute_over_legal_routes requires >= 1 legal route".into(),
            ));
        }
        let mut best: Option<Self> = None;
        for route in routes {
            let candidate = Self::compute_with_cuts(
                &route.io,
                route.compute,
                envelope,
                residency_cut,
                timing_boundary,
                steps,
                initial_credit_bytes,
                route.unavoidable_causal_span_us,
                &route.extra_cuts,
                !exhaustive_over_all_legal_realizations,
            )?;
            best = Some(match best {
                None => candidate,
                Some(prev) if candidate.step_floor_us < prev.step_floor_us => candidate,
                Some(prev) => prev,
            });
        }
        Ok(best.expect("non-empty legal routes"))
    }

    /// Compare this whole-step semantic floor `L_step` against a measured step
    /// duration `actual_step_us ± uncertainty_us` at `measured_boundary`.
    ///
    /// - Never clamps `step_floor_fraction` to `1.0`.
    /// - Fails closed with `UnknownGapReason::TimingBoundaryMismatch` when
    ///   `measured_boundary != self.timing_boundary`.
    /// - Flags `falsified = true` + `UnknownGapReason::MeasurementBelowBound`
    ///   whenever `actual_step_us + uncertainty_us < self.step_floor_us`.
    pub fn evaluate_against_measured(
        &self,
        actual_step_us: f64,
        uncertainty_us: f64,
        measured_boundary: TimingBoundary,
    ) -> Result<StepFloorEvaluation, FloorError> {
        if !actual_step_us.is_finite() || actual_step_us <= 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "actual_step_us must be finite and > 0, got {actual_step_us}"
            )));
        }
        if !uncertainty_us.is_finite() || uncertainty_us < 0.0 {
            return Err(FloorError::InvalidInput(format!(
                "uncertainty_us must be finite and >= 0, got {uncertainty_us}"
            )));
        }
        let step_floor_fraction = self.step_floor_us / actual_step_us;
        if measured_boundary != self.timing_boundary {
            return Ok(StepFloorEvaluation {
                floor: self.clone(),
                actual_step_us,
                uncertainty_us,
                measured_boundary,
                step_floor_fraction,
                falsified: false,
                gap_reason: Some(UnknownGapReason::TimingBoundaryMismatch {
                    floor_boundary: self.timing_boundary,
                    measured_boundary,
                }),
            });
        }
        let falsified = (actual_step_us + uncertainty_us) < self.step_floor_us;
        let gap_reason = falsified.then_some(UnknownGapReason::MeasurementBelowBound);
        Ok(StepFloorEvaluation {
            floor: self.clone(),
            actual_step_us,
            uncertainty_us,
            measured_boundary,
            step_floor_fraction,
            falsified,
            gap_reason,
        })
    }

    /// Machine-readable scope label distinguishing architectural physical floors
    /// from conditional empirical floors.
    pub const fn scope_label(&self) -> &'static str {
        match self.ceiling_kind {
            RateCeilingKind::Architectural => "whole_step_architectural_floor",
            RateCeilingKind::EmpiricalProbe => "whole_step_conditional_empirical_floor",
        }
    }

    /// Machine-readable label for the dominant binding axis of this floor.
    pub const fn dominant_axis_label(&self) -> &'static str {
        match self.dominant_axis {
            StepFloorAxis::ExternalMemory => "external_memory",
            StepFloorAxis::MatrixCompute => "matrix_compute",
            StepFloorAxis::VectorCompute => "vector_compute",
            StepFloorAxis::SharedComputeUnit => "shared_compute_unit",
            StepFloorAxis::CausalSpan => "causal_span",
            StepFloorAxis::ServiceCut => "service_cut",
            StepFloorAxis::Unbounded => "unbounded",
        }
    }
}

/// Exact offline misses for a cold cache serving one equal-size page per
/// request. A zero-slot scalar stream fetches every item without retaining it.
pub fn belady_min_cold_misses(capacity_slots: usize, trace: &[u32]) -> usize {
    if capacity_slots == 0 {
        return trace.len();
    }
    offline_misses(capacity_slots, &[], trace.iter().map(std::slice::from_ref))
        .expect("each singleton request fits an initially empty positive-capacity cache")
}

/// Optimistic scalar MIN with *free choice* of initial pages. This grants
/// clairvoyant preload of the first K distinct pages. Once those pages have
/// all appeared, the cache contents coincide with cold MIN. For a known
/// initial state use [`belady_min_resident_misses`] instead.
pub fn belady_min_misses(capacity_slots: usize, trace: &[u32]) -> usize {
    let cold = belady_min_cold_misses(capacity_slots, trace);
    let mut unique = BTreeSet::new();
    for &item in trace {
        if unique.len() == capacity_slots {
            break;
        }
        unique.insert(item);
    }
    cold - unique.len()
}

/// Offline MIN for fixed initial residency and simultaneous demand sets.
/// Each ID occupies one slot and every fill costs one miss. All distinct
/// IDs in a request must be resident together. Hits stay pinned until the
/// request completes. An impossible initial state or demand returns an error.
///
/// This exact count assumes known future demands, no bypass and no pinned
/// pages between requests. It does not price variable-size experts, transfer
/// paths, deadlines, or a predictor with bounded lookahead.
pub fn belady_min_resident_misses(
    capacity_slots: usize,
    initial_resident: &[u32],
    requests: &[&[u32]],
) -> Result<usize, FloorError> {
    offline_misses(capacity_slots, initial_resident, requests.iter().copied())
}

fn offline_misses<'a>(
    capacity_slots: usize,
    initial_resident: &[u32],
    requests: impl DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator,
) -> Result<usize, FloorError> {
    if initial_resident.len() > capacity_slots {
        return Err(FloorError::InvalidInput(
            "initial residency exceeds capacity".into(),
        ));
    }

    // One record per distinct (request, page). Reverse traversal records
    // the next request for that page, never another alias in this request.
    let mut events = Vec::new();
    let mut first_use = HashMap::new();
    for (step, demand) in requests.enumerate().rev() {
        for &page in demand {
            let next = first_use.insert(page, step).unwrap_or(usize::MAX);
            if next != step {
                events.push((step, page, next));
            }
        }
    }

    let mut cache = BTreeSet::new();
    for &page in initial_resident {
        let next = first_use.get(&page).copied().unwrap_or(usize::MAX);
        if !cache.insert((next, page)) {
            return Err(FloorError::InvalidInput("duplicate initial page".into()));
        }
    }

    let mut misses = 0;
    for group in events.chunk_by(|a, b| a.0 == b.0).rev() {
        let spare = capacity_slots.checked_sub(group.len()).ok_or_else(|| {
            FloorError::InvalidInput("simultaneous demand exceeds capacity".into())
        })?;
        // Reserve the whole request before eviction. Among unpinned pages
        // retaining the earliest next uses is optimal by the MIN exchange
        // argument: replacing a later use by an earlier one loses no hit.
        for &(step, page, _) in group {
            misses += usize::from(!cache.remove(&(step, page)));
        }
        while cache.len() > spare {
            cache.pop_last();
        }
        cache.extend(group.iter().map(|&(_, page, next)| (next, page)));
    }
    Ok(misses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{
        ContentionPhysics, GigaBytesPerSec, GigaOpsPerSec, MatrixKey, Measured, MemoryTierPhysics,
        Microseconds, Nanoseconds, PipeRateMap, Ratio, TransferCurve, TransferRouteKey,
        TransferSample,
    };

    #[derive(Default)]
    struct TestCeilings {
        stores: BTreeMap<StoreKey, MemoryTierPhysics>,
        executors: BTreeMap<ExecutorKey, PipeRateMap>,
        transfers: BTreeMap<TransferRouteKey, TransferCurve>,
        contention_domains: BTreeMap<ContentionDomainKey, ContentionPhysics>,
        port_model: Option<crate::probes::PortServiceModel>,
    }

    impl MeasuredCeilings for TestCeilings {
        fn check_executor(&self, executor: &ExecutorKey) -> Result<(), CalibrationError> {
            self.executors
                .get(executor)
                .map(|_| ())
                .ok_or_else(|| CalibrationError::MissingExecutor(executor.clone()))
        }

        fn store_peak_bw_gbs(
            &self,
            store: &StoreKey,
        ) -> Result<Measured<GigaBytesPerSec>, CalibrationError> {
            let tier = self
                .stores
                .get(store)
                .ok_or_else(|| CalibrationError::MissingStore(store.clone()))?;
            tier.validate()?;
            tier.peak_bw_gbs
                .ok_or_else(|| CalibrationError::MissingStorePeakBandwidth(store.clone()))
        }

        fn store_shared_pool_domain(&self, store: &StoreKey) -> Option<&ContentionDomainKey> {
            self.stores
                .get(store)
                .and_then(|s| s.shared_pool_domain.as_ref())
        }

        fn shared_pool_bw_gbs(
            &self,
            pool_domain: &ContentionDomainKey,
        ) -> Result<Option<Measured<GigaBytesPerSec>>, CalibrationError> {
            if let Some(spec) = self.contention_domains.get(pool_domain) {
                spec.validate()?;
                Ok(Some(spec.peak_bw_gbs))
            } else {
                Ok(self
                    .stores
                    .values()
                    .filter(|s| s.shared_pool_domain.as_ref() == Some(pool_domain))
                    .map(|s| s.sustained_bw_gbs)
                    .max_by(|a, b| a.get().get().total_cmp(&b.get().get())))
            }
        }

        fn alu_matrix_concurrency(
            &self,
            executor: &ExecutorKey,
        ) -> Result<Option<Measured<Ratio>>, CalibrationError> {
            let pipes = self
                .executors
                .get(executor)
                .ok_or_else(|| CalibrationError::MissingExecutor(executor.clone()))?;
            Ok(pipes.alu_matrix_concurrency)
        }

        fn pipe_rate_gops(
            &self,
            executor: &ExecutorKey,
            pipe: &PipeKind,
        ) -> Result<Measured<GigaOpsPerSec>, CalibrationError> {
            let pipes = self
                .executors
                .get(executor)
                .ok_or_else(|| CalibrationError::MissingExecutor(executor.clone()))?;
            pipes.try_rate_gops(executor, pipe).copied()
        }

        fn transfer_us(
            &self,
            src: &StoreKey,
            dst: &StoreKey,
            transfer_bytes: u64,
            queue_depth: u32,
        ) -> Result<f64, CalibrationError> {
            if transfer_bytes == 0 || src == dst {
                return Ok(0.0);
            }
            let curve = self
                .transfers
                .get(&TransferRouteKey::new(src.clone(), dst.clone()))
                .ok_or_else(|| CalibrationError::MissingRoute {
                    src: src.clone(),
                    dst: dst.clone(),
                })?;
            curve.try_transfer_us(src, dst, transfer_bytes, queue_depth)
        }

        fn contention_domain(
            &self,
            domain: &ContentionDomainKey,
        ) -> Result<&ContentionPhysics, CalibrationError> {
            let spec = self
                .contention_domains
                .get(domain)
                .ok_or_else(|| CalibrationError::MissingContentionDomain(domain.clone()))?;
            spec.validate()?;
            Ok(spec)
        }

        fn shared_execution_units(
            &self,
            executor: &ExecutorKey,
        ) -> Result<&[SharedExecutionUnit], CalibrationError> {
            let pipes = self
                .executors
                .get(executor)
                .ok_or_else(|| CalibrationError::MissingExecutor(executor.clone()))?;
            Ok(pipes.shared_units.as_slice())
        }

        fn port_service_model(&self) -> Option<&crate::probes::PortServiceModel> {
            self.port_model.as_ref()
        }
    }

    fn make_pipes(scalar_gops: f64) -> PipeRateMap {
        let mut rates_gops = BTreeMap::new();
        rates_gops.insert(
            PipeKind::ScalarF32Fma,
            Measured::for_test(GigaOpsPerSec(scalar_gops)),
        );
        PipeRateMap {
            rates_gops,
            ..PipeRateMap::default()
        }
    }

    fn uma_ceilings(host_bw: f64, vram_bw: f64, pool_bw: Option<f64>) -> TestCeilings {
        let mut ceilings = TestCeilings::default();
        let uma_dom = ContentionDomainKey::from("uma-dram:0");
        ceilings.stores.insert(
            StoreKey::from("host-ram"),
            MemoryTierPhysics {
                sustained_bw_gbs: Measured::for_test(GigaBytesPerSec(host_bw)),
                peak_bw_gbs: Some(Measured::for_test(GigaBytesPerSec(host_bw))),
                unloaded_latency_ns: Some(Measured::for_test(Nanoseconds(80.0))),
                cache_knees: Vec::new(),
                shared_pool_domain: Some(uma_dom.clone()),
            },
        );
        ceilings.stores.insert(
            StoreKey::from("device-memory:gpu0"),
            MemoryTierPhysics {
                sustained_bw_gbs: Measured::for_test(GigaBytesPerSec(vram_bw)),
                peak_bw_gbs: Some(Measured::for_test(GigaBytesPerSec(vram_bw))),
                unloaded_latency_ns: Some(Measured::for_test(Nanoseconds(90.0))),
                cache_knees: Vec::new(),
                shared_pool_domain: Some(uma_dom.clone()),
            },
        );
        if let Some(bw) = pool_bw {
            ceilings.contention_domains.insert(
                uma_dom,
                ContentionPhysics {
                    peak_bw_gbs: Measured::for_test(GigaBytesPerSec(bw)),
                    joint_contention_eta: Measured::for_test(Ratio(0.9)),
                    effective_aggregate_bw_gbs: None,
                    member_routes: Vec::new(),
                    port_service_model: None,
                },
            );
        }
        ceilings
            .executors
            .insert(ExecutorKey::from("metal:0"), make_pipes(10_000.0));
        ceilings
    }

    #[test]
    fn uma_floor_is_strictly_monotonic_unpadded_and_separates_padded_candidate_traffic() {
        let ceilings = uma_ceilings(10.0, 100.0, None);
        let exec = ExecutorKey::from("metal:0");
        let gap = ExecutionGap::from_components(50, 2.0, 1.5, 0.0, 0.0).unwrap();

        let host_only = BTreeMap::from([(StoreKey::from("host-ram"), 1_000_000_000u64)]);
        let ledger_host = FloorLedger::compute(
            FloorRung::Rung0ExactM1,
            &ceilings,
            &exec,
            host_only,
            &[],
            0.0,
            gap,
        )
        .unwrap();
        assert!((ledger_host.l_bytes_ms - 100.0).abs() < 1e-9);
        assert!((ledger_host.l_floor_ms - 100.0).abs() < 1e-9);
        assert!((ledger_host.gap.dispatch_overhead_ms - 0.1).abs() < 1e-9);
        assert!((ledger_host.predicted_wall_ms() - 101.6).abs() < 1e-9);

        // Attaching padded candidate traffic (1.2 GB physical vs 1.0 GB compulsory)
        // MUST keep l_bytes_ms and l_floor_ms strictly unchanged at 100.0 ms,
        // charging the +20.0 ms padding strictly into CandidateTraffic & ExecutionGap!
        let with_padding = ledger_host
            .clone()
            .with_candidate_traffic(
                &ceilings,
                BTreeMap::from([(StoreKey::from("host-ram"), 1_200_000_000u64)]),
            )
            .unwrap();
        assert!((with_padding.l_bytes_ms - 100.0).abs() < 1e-9);
        assert!((with_padding.l_floor_ms - 100.0).abs() < 1e-9);
        assert!((with_padding.gap.padding_overhead_ms - 20.0).abs() < 1e-9);
        let traffic = with_padding.candidate_traffic.as_ref().unwrap();
        assert_eq!(traffic.total_padding_bytes(), 200_000_000);
        assert!((with_padding.predicted_wall_ms() - 121.6).abs() < 1e-9);

        // Adding 1 byte on faster UMA alias must never decrease l_bytes_ms.
        let both = BTreeMap::from([
            (StoreKey::from("host-ram"), 1_000_000_000u64),
            (StoreKey::from("device-memory:gpu0"), 1u64),
        ]);
        let ledger_both = FloorLedger::compute(
            FloorRung::Rung0ExactM1,
            &ceilings,
            &exec,
            both,
            &[],
            0.0,
            gap,
        )
        .unwrap();
        assert!(ledger_both.l_bytes_ms >= ledger_host.l_bytes_ms);

        // Symmetric UMA shared pool sums contending traffic across both aliases.
        let sym = uma_ceilings(200.0, 200.0, Some(200.0));
        let sym_bytes = BTreeMap::from([
            (StoreKey::from("host-ram"), 1_000_000_000u64),
            (StoreKey::from("device-memory:gpu0"), 1_000_000_000u64),
        ]);
        let ledger_sym = FloorLedger::compute(
            FloorRung::Rung0ExactM1,
            &sym,
            &exec,
            sym_bytes,
            &[],
            0.0,
            gap,
        )
        .unwrap();
        assert!((ledger_sym.l_bytes_ms - 10.0).abs() < 1e-9);
    }

    #[test]
    fn multi_device_floor_and_serial_collective_contention_phases() {
        let mut ceilings = TestCeilings::default();
        let vram0 = StoreKey::from("device-memory:gpu0");
        let vram1 = StoreKey::from("device-memory:gpu1");
        let gpu0 = ExecutorKey::from("cuda:0");
        let gpu1 = ExecutorKey::from("cuda:1");
        let nvlink = ContentionDomainKey::from("nvlink:0");

        ceilings.stores.insert(
            vram0.clone(),
            MemoryTierPhysics {
                sustained_bw_gbs: Measured::for_test(GigaBytesPerSec(1000.0)),
                peak_bw_gbs: Some(Measured::for_test(GigaBytesPerSec(1000.0))),
                unloaded_latency_ns: Some(Measured::for_test(Nanoseconds(200.0))),
                cache_knees: Vec::new(),
                shared_pool_domain: None,
            },
        );
        ceilings.stores.insert(
            vram1.clone(),
            MemoryTierPhysics {
                sustained_bw_gbs: Measured::for_test(GigaBytesPerSec(500.0)),
                peak_bw_gbs: Some(Measured::for_test(GigaBytesPerSec(500.0))),
                unloaded_latency_ns: Some(Measured::for_test(Nanoseconds(220.0))),
                cache_knees: Vec::new(),
                shared_pool_domain: None,
            },
        );
        ceilings
            .executors
            .insert(gpu0.clone(), make_pipes(40_000.0));
        ceilings
            .executors
            .insert(gpu1.clone(), make_pipes(20_000.0));

        let r01 = TransferRouteKey::new(vram0.clone(), vram1.clone());
        let r10 = TransferRouteKey::new(vram1.clone(), vram0.clone());
        let sample = TransferSample {
            transfer_bytes: 100_000_000,
            queue_depth: 1,
            latency_us: Measured::for_test(Microseconds(500.0)),
            achieved_bw_gbs: Measured::for_test(GigaBytesPerSec(200.0)),
        };
        ceilings.transfers.insert(
            r01.clone(),
            TransferCurve::from_samples(vec![sample], Some(nvlink.clone())),
        );
        ceilings.transfers.insert(
            r10.clone(),
            TransferCurve::from_samples(vec![sample], Some(nvlink.clone())),
        );
        ceilings.contention_domains.insert(
            nvlink.clone(),
            ContentionPhysics {
                peak_bw_gbs: Measured::for_test(GigaBytesPerSec(200.0)),
                joint_contention_eta: Measured::for_test(Ratio(0.8)),
                effective_aggregate_bw_gbs: None,
                member_routes: vec![r01, r10],
                port_service_model: None,
            },
        );

        let transfers = vec![
            CollectiveTransfer::direct(
                vram0.clone(),
                vram1.clone(),
                nvlink.clone(),
                100_000_000,
                1,
            ),
            CollectiveTransfer::direct(
                vram1.clone(),
                vram0.clone(),
                nvlink.clone(),
                100_000_000,
                1,
            ),
        ];

        let conc_gap = collective_bus_contention_gap_ms(&ceilings, &transfers).unwrap();
        assert!((conc_gap - 0.25).abs() < 1e-9);

        let serial_gap = collective_phases_bus_contention_gap_ms(
            &ceilings,
            &[&transfers[0..1], &transfers[1..2]],
        )
        .unwrap();
        assert_eq!(serial_gap, 0.0);

        let gap = ExecutionGap::from_components(4, 3.0, 0.0, conc_gap, 0.0).unwrap();
        let ledger = FloorLedger::compute_multi_device(
            FloorRung::Rung0ExactM1,
            &ceilings,
            BTreeMap::from([(vram0, 500_000_000u64), (vram1, 250_000_000u64)]),
            &[
                DeviceEngineWork {
                    executor: gpu0,
                    work: EngineWork {
                        pipe: PipeKind::ScalarF32Fma,
                        compulsory_ops: 20_000_000_000.0,
                    },
                },
                DeviceEngineWork {
                    executor: gpu1,
                    work: EngineWork {
                        pipe: PipeKind::ScalarF32Fma,
                        compulsory_ops: 20_000_000_000.0,
                    },
                },
            ],
            &transfers,
            0.1,
            gap,
        )
        .unwrap();

        assert!((ledger.l_bytes_ms - 0.5).abs() < 1e-9);
        assert!((ledger.l_compute_ms - 1.0).abs() < 1e-9);
        assert!((ledger.l_comm_ms - 1.0).abs() < 1e-9);
        assert!((ledger.l_floor_ms - 1.0).abs() < 1e-9);
        assert!((ledger.gap.bus_contention_ms - 0.25).abs() < 1e-9);

        let missing_transfer = CollectiveTransfer::direct(
            StoreKey::from("device-memory:gpu0"),
            StoreKey::from("device-memory:gpu2"),
            nvlink,
            1_000_000,
            1,
        );
        let err = FloorLedger::compute_multi_device(
            FloorRung::Rung0ExactM1,
            &ceilings,
            BTreeMap::new(),
            &[],
            &[missing_transfer],
            0.0,
            gap,
        )
        .unwrap_err();
        assert_eq!(
            err,
            FloorError::Calibration(CalibrationError::MissingRoute {
                src: StoreKey::from("device-memory:gpu0"),
                dst: StoreKey::from("device-memory:gpu2"),
            })
        );
    }

    #[test]
    fn duplex_contention_domain_does_not_double_charge_eta() {
        let a = StoreKey::from("device-memory:gpu0");
        let b = StoreKey::from("device-memory:gpu1");
        let r01 = TransferRouteKey::new(a.clone(), b.clone());
        let r10 = TransferRouteKey::new(b.clone(), a.clone());

        let domain_key = ContentionDomainKey::from("duplex-nvlink:gpu0-gpu1");
        let physics = ContentionPhysics {
            peak_bw_gbs: Measured::for_test(GigaBytesPerSec(160.0)),
            joint_contention_eta: Measured::for_test(Ratio(0.80)),
            effective_aggregate_bw_gbs: Some(Measured::for_test(GigaBytesPerSec(160.0))),
            member_routes: vec![r01.clone(), r10.clone()],
            port_service_model: None,
        };
        assert!((physics.peak_bw_gbs.get().get() - 160.0).abs() < 1e-9);
        assert!((physics.joint_contention_eta.get().get() - 0.80).abs() < 1e-9);
        assert!((physics.effective_concurrent_bw_gbs() - 160.0).abs() < 1e-9);

        let mut ceilings = TestCeilings::default();
        let solo_100 = TransferCurve::from_samples(
            vec![TransferSample {
                transfer_bytes: 80_000_000,
                queue_depth: 1,
                latency_us: Measured::for_test(Microseconds(800.0)),
                achieved_bw_gbs: Measured::for_test(GigaBytesPerSec(100.0)),
            }],
            Some(domain_key.clone()),
        );
        ceilings.transfers.insert(r01, solo_100.clone());
        ceilings.transfers.insert(r10, solo_100);
        ceilings
            .contention_domains
            .insert(domain_key.clone(), physics);

        let transfers = vec![
            CollectiveTransfer::direct(a.clone(), b.clone(), domain_key.clone(), 80_000_000, 1),
            CollectiveTransfer::direct(b, a, domain_key, 80_000_000, 1),
        ];

        let bus_gap = collective_bus_contention_gap_ms(&ceilings, &transfers).unwrap();
        assert!(bus_gap.abs() < 1e-9);
        let gap = ExecutionGap::from_components(0, 0.0, 0.0, bus_gap, 0.0).unwrap();
        let ledger = FloorLedger::compute_multi_device(
            FloorRung::Rung0ExactM1,
            &ceilings,
            BTreeMap::new(),
            &[],
            &transfers,
            0.0,
            gap,
        )
        .unwrap();
        assert!((ledger.l_comm_ms - 1.000).abs() < 1e-9);
        assert!((ledger.l_floor_ms + ledger.gap.total_gap_ms() - 1.000).abs() < 1e-9);
    }

    #[test]
    fn compute_floor_accounts_for_alu_matrix_concurrency_alpha() {
        let exec_key = ExecutorKey::from("cuda:0");
        let mat_pipe = PipeKind::Matrix(MatrixKey::new(16, 16, 16, "f16", "f16", "f32"));
        let gap = ExecutionGap::from_components(1, 1.0, 0.0, 0.0, 0.0).unwrap();

        let run_with_alpha = |alpha: f64| -> f64 {
            let mut ceilings = TestCeilings::default();
            let mut pipes = make_pipes(10_000.0);
            pipes.rates_gops.insert(
                mat_pipe.clone(),
                Measured::for_test(GigaOpsPerSec(10_000.0)),
            );
            pipes.alu_matrix_concurrency = Some(Measured::for_test(Ratio(alpha)));
            ceilings.executors.insert(exec_key.clone(), pipes);

            let ledger = FloorLedger::compute(
                FloorRung::Rung0ExactM1,
                &ceilings,
                &exec_key,
                BTreeMap::new(),
                &[
                    EngineWork {
                        pipe: PipeKind::ScalarF32Fma,
                        compulsory_ops: 20_000_000_000.0,
                    },
                    EngineWork {
                        pipe: mat_pipe.clone(),
                        compulsory_ops: 10_000_000_000.0,
                    },
                ],
                0.0,
                gap,
            )
            .unwrap();
            ledger.l_compute_ms
        };

        assert!((run_with_alpha(0.0) - 3.0).abs() < 1e-9);
        assert!((run_with_alpha(1.0) - 2.0).abs() < 1e-9);
        assert!((run_with_alpha(0.5) - 2.5).abs() < 1e-9);
    }

    #[test]
    fn shared_store_and_link_service_aggregates_before_applying_the_curve() {
        let mut c = uma_ceilings(40.0, 100.0, Some(40.0));
        let host = StoreKey::from("host-ram");
        let device = StoreKey::from("device-memory:discrete");
        let ram = ContentionDomainKey::from("uma-dram:0");
        let bus = ContentionDomainKey::from("pcie");
        let route = TransferRouteKey::new(host.clone(), device.clone());
        c.contention_domains.insert(
            bus.clone(),
            ContentionPhysics {
                peak_bw_gbs: Measured::for_test(GigaBytesPerSec(200.0)),
                joint_contention_eta: Measured::for_test(Ratio(1.0)),
                effective_aggregate_bw_gbs: None,
                member_routes: vec![route.clone()],
                port_service_model: None,
            },
        );
        let sample = |bytes, us| TransferSample {
            transfer_bytes: bytes,
            queue_depth: 1,
            latency_us: Measured::for_test(Microseconds(us)),
            achieved_bw_gbs: Measured::for_test(GigaBytesPerSec(200.0)),
        };
        // 1 ms startup plus 200 GB/s. The same 200 MB payload may be
        // represented as ten ledger entries without ten startups.
        c.transfers.insert(
            route,
            TransferCurve::from_samples(
                vec![sample(1_000_000, 1005.0), sample(200_000_000, 2000.0)],
                Some(bus.clone()),
            ),
        );
        let run = |transfers: &[CollectiveTransfer]| {
            FloorLedger::compute_multi_device(
                FloorRung::Rung0ExactM1,
                &c,
                BTreeMap::from([(host.clone(), 200_000_000)]),
                &[],
                transfers,
                0.0,
                ExecutionGap::from_components(0, 0.0, 0.0, 0.0, 0.0).unwrap(),
            )
        };
        let copy = |domain: &ContentionDomainKey, bytes, depth| {
            CollectiveTransfer::direct(host.clone(), device.clone(), domain.clone(), bytes, depth)
        };
        let whole = run(&[copy(&bus, 200_000_000, 1)]).unwrap();
        let pieces = run(&vec![copy(&bus, 20_000_000, 1); 10]).unwrap();
        assert_eq!(whole, pieces);
        assert_eq!(whole.collective_bytes_by_domain[&ram], 200_000_000);
        assert_eq!(whole.collective_bytes_by_domain[&bus], 200_000_000);
        assert_eq!(whole.l_comm_ms, 5.0);
        assert_eq!(whole.l_bytes_ms, 10.0);
        assert_eq!(whole.l_floor_ms, 10.0);
        // A bus explicitly named as the same memory pool counts once.
        let alias = run(&[copy(&ram, 200_000_000, 1)]).unwrap();
        assert_eq!(alias.l_floor_ms, 10.0);
        assert_eq!(alias.collective_bytes_by_domain[&ram], 200_000_000);
        assert!(run(&[copy(&bus, 1, 1), copy(&bus, 1, 2)]).is_err());
        assert!(run(&[copy(&bus, u64::MAX, 1), copy(&bus, 1, 1)]).is_err());
        assert!(run(&[CollectiveTransfer::staged(Vec::new(), 1, 1)]).is_err());
        let bad_hop = TransferHop {
            src: device.clone(),
            dst: host.clone(),
            bus_domain: bus.clone(),
        };
        assert!(run(&[CollectiveTransfer::measured_staged(
            host.clone(),
            device.clone(),
            vec![bad_hop],
            1,
            1
        )])
        .is_err());
    }

    #[test]
    fn staged_service_counts_each_pool_access_and_uses_declared_span() {
        let mut c = uma_ceilings(40.0, 100.0, Some(40.0));
        let host = StoreKey::from("host-ram");
        let a = StoreKey::from("device:a");
        let b = StoreKey::from("device:b");
        let ram = ContentionDomainKey::from("uma-dram:0");
        let hops = vec![
            TransferHop {
                src: a.clone(),
                dst: host.clone(),
                bus_domain: ram.clone(),
            },
            TransferHop {
                src: host.clone(),
                dst: b.clone(),
                bus_domain: ram.clone(),
            },
        ];
        for (src, dst, us) in [(&a, &host, 7000.0), (&host, &b, 8000.0), (&a, &b, 11000.0)] {
            let route = TransferRouteKey::new(src.clone(), dst.clone());
            c.transfers.insert(
                route,
                TransferCurve::from_samples(
                    vec![TransferSample {
                        transfer_bytes: 100_000_000,
                        queue_depth: 1,
                        latency_us: Measured::for_test(Microseconds(us)),
                        achieved_bw_gbs: Measured::for_test(GigaBytesPerSec(40.0)),
                    }],
                    None,
                ),
            );
        }
        let run = |t, span| {
            FloorLedger::compute_multi_device(
                FloorRung::Rung0ExactM1,
                &c,
                BTreeMap::new(),
                &[],
                &[t],
                span,
                ExecutionGap::from_components(0, 0.0, 0.0, 0.0, 0.0).unwrap(),
            )
            .unwrap()
        };
        let explicit = CollectiveTransfer::staged(hops.clone(), 100_000_000, 1);
        let overlapped = run(explicit.clone(), 0.0);
        assert_eq!(overlapped.collective_bytes_by_domain[&ram], 200_000_000);
        assert_eq!(overlapped.l_comm_ms, 8.0);
        assert_eq!(run(explicit, 15.0).l_floor_ms, 15.0);
        let measured = CollectiveTransfer::measured_staged(a, b, hops, 100_000_000, 1);
        assert_eq!(run(measured, 0.0).l_comm_ms, 11.0);
    }

    #[test]
    fn belady_min_matches_exhaustive_fixed_start_and_simultaneous_demands() {
        // Independent oracle enumerates all next cache states containing
        // the demand and only pages available now. No next-use information.
        fn exact(k: u32, cache: u32, trace: &[u32]) -> Option<usize> {
            if cache.count_ones() > k {
                return None;
            }
            let Some((&demand, rest)) = trace.split_first() else {
                return Some(0);
            };
            let misses = (demand & !cache).count_ones() as usize;
            (0..8u32)
                .filter(|&after| after & demand == demand && after & !(cache | demand) == 0)
                .filter_map(|after| exact(k, after, rest))
                .min()
                .map(|tail| misses + tail)
        }
        let pages = |mask: u32| {
            (0..3)
                .filter(|i| mask & (1 << i) != 0)
                .collect::<Vec<u32>>()
        };
        for bits in 0..512 {
            let requests = [bits & 7, (bits >> 3) & 7, bits >> 6];
            let sets = requests.map(pages);
            let trace = sets.each_ref().map(Vec::as_slice);
            for k in 0..=3 {
                for initial in 0..8 {
                    let actual = belady_min_resident_misses(k as usize, &pages(initial), &trace);
                    assert_eq!(
                        actual.ok(),
                        exact(k, initial, &requests),
                        "K={k}, initial={initial}, demands={requests:?}"
                    );
                }
            }
        }
        assert_eq!(belady_min_resident_misses(2, &[3, 4], &[&[1], &[2]]), Ok(2));
        assert_eq!(belady_min_misses(2, &[1, 2]), 0);
        assert_eq!(belady_min_resident_misses(2, &[3, 4], &[&[1, 1, 4]]), Ok(1));
        assert!(belady_min_resident_misses(2, &[1, 1], &[]).is_err());
    }

    #[test]
    fn belady_min_computes_exact_cold_and_preloaded_miss_bounds() {
        let trace = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5];
        assert_eq!(belady_min_cold_misses(3, &trace), 7);
        assert_eq!(belady_min_misses(3, &trace), 4);
        assert_eq!(belady_min_misses(0, &trace), trace.len());
        assert_eq!(belady_min_misses(5, &trace), 0);
        assert_eq!(belady_min_misses(3, &[]), 0);
    }

    #[test]
    fn step_semantic_floor_lower_bounds_fusion_and_overlap_and_detects_falsification() {
        // Two-stage step:
        //   Launch 1 (memory-bound): reads weight W1 (4 MB) + input state X (1 MB),
        //     writes intermediate activation H (4 MB), 2e8 matrix FLOPs.
        //   Launch 2 (compute-bound): reads weight W2 (4 MB) + intermediate H (4 MB),
        //     writes output state Y (1 MB), 1.5e9 matrix FLOPs.
        // Hardware architectural peak ceilings:
        //   External DRAM = 1000 GB/s (1e3 bytes/us), Matrix = 100 TFLOP/s (1e8 FLOPs/us).
        //
        // Per-launch floors:
        //   L1 = max((4+1+4 MB)/1000, 2e8/1e8) = max(9.0 us, 2.0 us) = 9.0 us
        //   L2 = max((4+4+1 MB)/1000, 1.5e9/1e8) = max(9.0 us, 15.0 us) = 15.0 us
        //   Naive sum of per-launch floors = 24.0 us!
        //
        // A legal fused+overlapped schedule eliminates intermediate H (8 MB saved) and
        // overlaps W1+W2+X+Y external I/O (10 MB -> 10.0 us) with matrix compute
        // (1.7e9 FLOPs -> 17.0 us), finishing in 18.0 us (< 24.0 us naive sum!).
        //
        // Whole-step semantic floor L_step:
        //   External reads = union(W1=4MB, W2=4MB, X=1MB) = 9 MB (plus duplicate W1 slice deduplicated!)
        //   External writes = union(Y=1MB) = 1 MB
        //   External memory floor = 10 MB / 1000 GB/s = 10.0 us
        //   Whole-step matrix compute floor = 1.7e9 / 1e8 = 17.0 us
        //   L_step = max(10.0, 17.0) = 17.0 us <= 18.0 us (valid for fused+overlapped schedule!).
        let io = StepExternalIoDemand {
            weight_read_slices: vec![
                PhysicalTensorSlice { backing_id: 10, byte_offset: 0, byte_len: 4_000_000 },
                // Duplicate/aliased read of W1 across another launch must NEVER double-count!
                PhysicalTensorSlice { backing_id: 10, byte_offset: 0, byte_len: 4_000_000 },
                PhysicalTensorSlice { backing_id: 11, byte_offset: 0, byte_len: 4_000_000 },
            ],
            state_read_slices: vec![PhysicalTensorSlice {
                backing_id: 20,
                byte_offset: 0,
                byte_len: 1_000_000,
            }],
            state_write_slices: vec![PhysicalTensorSlice {
                backing_id: 21,
                byte_offset: 0,
                byte_len: 1_000_000,
            }],
        };
        let compute = StepComputeDemand {
            compulsory_matrix_flops: 1_700_000_000,
            compulsory_vector_flops: 0,
        };
        let env = StepHardwarePeakEnvelope::from_aggregate_and_pipes(
            Some(1000.0),
            Some(100.0),
            Some(20.0),
            RateCeilingKind::Architectural,
            "datasheet HBM3e + tensor-core peak",
        );

        let floor = StepSemanticFloor::compute(
            &io,
            compute,
            &env,
            ResidencyScope::ColdDram,
            TimingBoundary::DeviceBusy,
        )
        .expect("whole-step floor computes");

        assert_eq!(floor.compulsory_external_read_bytes, 9_000_000);
        assert_eq!(floor.compulsory_external_write_bytes, 1_000_000);
        assert_eq!(floor.compulsory_external_bytes, 10_000_000);
        assert!((floor.memory_floor_us.unwrap() - 10.0).abs() < 1e-9);
        assert!((floor.matrix_compute_floor_us.unwrap() - 17.0).abs() < 1e-9);
        assert!((floor.step_floor_us - 17.0).abs() < 1e-9);
        assert_eq!(floor.dominant_axis, StepFloorAxis::MatrixCompute);
        assert_eq!(floor.scope_label(), "whole_step_architectural_floor");

        // Legal fused/overlapped schedule completes in 18.0 us: valid (< 24.0 us launch sum, >= 17.0 us L_step).
        let ok = floor
            .evaluate_against_measured(18.0, 0.1, TimingBoundary::DeviceBusy)
            .unwrap();
        assert!(!ok.falsified);
        assert!(ok.gap_reason.is_none());
        assert!((ok.step_floor_fraction - (17.0 / 18.0)).abs() < 1e-9);

        // Falsified measurement: actual 15.0 us ± 0.1 us < L_step 17.0 us!
        // Must set falsified=true, MeasurementBelowBound, and NEVER clamp fraction to 1.0!
        let bad = floor
            .evaluate_against_measured(15.0, 0.1, TimingBoundary::DeviceBusy)
            .unwrap();
        assert!(bad.falsified);
        assert_eq!(bad.gap_reason, Some(UnknownGapReason::MeasurementBelowBound));
        assert!(
            bad.step_floor_fraction > 1.0 && (bad.step_floor_fraction - (17.0 / 15.0)).abs() < 1e-9,
            "step_floor_fraction must never clamp to 1.0, got {}",
            bad.step_floor_fraction
        );

        // Timing boundary mismatch fails closed without silently comparing WallClock vs DeviceBusy.
        let mismatch = floor
            .evaluate_against_measured(18.0, 0.1, TimingBoundary::WallClock)
            .unwrap();
        assert!(!mismatch.falsified);
        assert!(matches!(
            mismatch.gap_reason,
            Some(UnknownGapReason::TimingBoundaryMismatch { .. })
        ));

        // WarmCache residency must NOT charge cold external DRAM bytes.
        let warm_floor = StepSemanticFloor::compute(
            &io,
            compute,
            &env,
            ResidencyScope::WarmCache,
            TimingBoundary::DeviceBusy,
        )
        .unwrap();
        assert_eq!(warm_floor.compulsory_external_bytes, 0);
        assert!(warm_floor.memory_floor_us.is_none());
        assert!((warm_floor.step_floor_us - 17.0).abs() < 1e-9);
    }

    #[test]
    fn shared_execution_unit_enforces_joint_throughput_inequality_over_max() {
        let exec = ExecutorKey::from("gpu:0");
        let mat_f16 = PipeKind::Matrix(MatrixKey::new(16, 16, 16, "f16", "f16", "f32"));
        let mat_bf16 = PipeKind::Matrix(MatrixKey::new(16, 16, 16, "bf16", "bf16", "f32"));
        let gap = ExecutionGap::from_components(1, 0.0, 0.0, 0.0, 0.0).unwrap();

        let mut ceilings = TestCeilings::default();
        let mut pipes = make_pipes(10_000.0);
        pipes.rates_gops.insert(
            mat_f16.clone(),
            Measured::for_test(GigaOpsPerSec(10_000.0)),
        );
        pipes.rates_gops.insert(
            mat_bf16.clone(),
            Measured::for_test(GigaOpsPerSec(10_000.0)),
        );
        // F16 MMA and BF16 MMA share one physical tensor core (`joint_capacity = 1.0`).
        // Taking `max` would understate 2 ms + 2 ms as 2 ms; the joint inequality enforces 4 ms!
        pipes.shared_units.push(SharedExecutionUnit {
            unit_id: "tensor-core:0".into(),
            pipe_rates_gops: BTreeMap::from([
                (mat_f16.clone(), Measured::for_test(GigaOpsPerSec(10_000.0))),
                (mat_bf16.clone(), Measured::for_test(GigaOpsPerSec(10_000.0))),
            ]),
            joint_capacity: Measured::for_test(Ratio(1.0)),
        });
        ceilings.executors.insert(exec.clone(), pipes);

        let ledger = FloorLedger::compute(
            FloorRung::Rung0ExactM1,
            &ceilings,
            &exec,
            BTreeMap::new(),
            &[
                EngineWork {
                    pipe: mat_f16,
                    compulsory_ops: 20_000_000_000.0, // 2.0 ms solo
                },
                EngineWork {
                    pipe: mat_bf16,
                    compulsory_ops: 20_000_000_000.0, // 2.0 ms solo
                },
            ],
            0.0,
            gap,
        )
        .unwrap();
        assert!(
            (ledger.l_compute_ms - 4.0).abs() < 1e-9,
            "shared tensor core must enforce joint inequality 4.0 ms, got {}",
            ledger.l_compute_ms
        );
    }

    #[test]
    fn step_semantic_floor_m3_duplex_residency_n_step_amortization_and_legal_routes() {
        // 1. Full-duplex external memory (Read 1000 GB/s, Write 1000 GB/s, NO aggregate cap):
        //    8 MB read + 6 MB write => max(8.0, 6.0) = 8.0 us (NOT 14.0 us!).
        let io = StepExternalIoDemand {
            weight_read_slices: vec![PhysicalTensorSlice {
                backing_id: 1,
                byte_offset: 0,
                byte_len: 8_000_000,
            }],
            state_read_slices: Vec::new(),
            state_write_slices: vec![PhysicalTensorSlice {
                backing_id: 2,
                byte_offset: 0,
                byte_len: 6_000_000,
            }],
        };
        let duplex_env = StepHardwarePeakEnvelope::from_aggregate_and_pipes(
            None,
            Some(100.0),
            Some(20.0),
            RateCeilingKind::Architectural,
            "full-duplex memory channels",
        )
        .with_directional_memory(Some(1000.0), Some(1000.0), None);
        let duplex_floor = StepSemanticFloor::compute(
            &io,
            StepComputeDemand::default(),
            &duplex_env,
            ResidencyScope::ColdDram,
            TimingBoundary::DeviceBusy,
        )
        .unwrap();
        assert!((duplex_floor.step_floor_us - 8.0).abs() < 1e-9);
        assert_eq!(duplex_floor.provenance, BoundProvenance::Unconditional);

        // Adding a physically warranted shared aggregate cap of 1400 GB/s -> 14 MB / 1400 = 10.0 us.
        let capped_env = duplex_env.clone().with_directional_memory(
            Some(1000.0),
            Some(1000.0),
            Some(1400.0),
        );
        let capped_floor = StepSemanticFloor::compute(
            &io,
            StepComputeDemand::default(),
            &capped_env,
            ResidencyScope::ColdDram,
            TimingBoundary::DeviceBusy,
        )
        .unwrap();
        assert!((capped_floor.step_floor_us - 10.0).abs() < 1e-9);

        // 2. Residency cut max(0, Q - C) and steady-state N-step credit amortization:
        //    Per step requires 10 MB fresh reads -> over N=10 steps, Q(10) = 100 MB.
        //    Bounded on-chip residency C = 6 MB, initial burst credit a = 2 MB, peak = 1000 GB/s.
        //    1-step bound: max(0, (10 - 6 - 2) MB) / (1 * 1000 GB/s) = 2.0 us.
        //    10-step steady-state bound: max(0, (100 - 6 - 2) MB) / (10 * 1000 GB/s) = 9.2 us/step
        //    (initial residency C and burst credit a spent ONCE over the 10-step window, never 10x!).
        let agg_env = StepHardwarePeakEnvelope::from_aggregate_and_pipes(
            Some(1000.0),
            Some(100.0),
            Some(20.0),
            RateCeilingKind::Architectural,
            "HBM aggregate ceiling",
        );
        let io_1 = StepExternalIoDemand {
            weight_read_slices: vec![PhysicalTensorSlice {
                backing_id: 1,
                byte_offset: 0,
                byte_len: 10_000_000,
            }],
            ..Default::default()
        };
        let io_10 = StepExternalIoDemand {
            weight_read_slices: vec![PhysicalTensorSlice {
                backing_id: 1,
                byte_offset: 0,
                byte_len: 100_000_000,
            }],
            ..Default::default()
        };
        let floor_1 = StepSemanticFloor::compute_with_cuts(
            &io_1,
            StepComputeDemand::default(),
            &agg_env,
            ResidencyCut::BoundedOnChip {
                max_resident_bytes: 6_000_000,
            },
            TimingBoundary::DeviceBusy,
            1,
            2_000_000,
            0.0,
            &[],
            false,
        )
        .unwrap();
        let floor_10 = StepSemanticFloor::compute_with_cuts(
            &io_10,
            StepComputeDemand::default(),
            &agg_env,
            ResidencyCut::BoundedOnChip {
                max_resident_bytes: 6_000_000,
            },
            TimingBoundary::DeviceBusy,
            10,
            2_000_000,
            0.0,
            &[],
            false,
        )
        .unwrap();
        assert!((floor_1.step_floor_us - 2.0).abs() < 1e-9);
        assert!((floor_10.step_floor_us - 9.2).abs() < 1e-9);
        assert!(floor_10.provenance.is_conditional());

        // 3. Alternative legal routes (Matrix route = 10 us vs Vector route = 50 us)
        //    and fused op (never billing 1 fused instruction as 2 mandatory issues):
        //    min(10, 50) = 10 us; restricted route family is tagged Conditional!
        let mat_route = StepRouteAlternative {
            label: "matrix_fused_route".into(),
            io: StepExternalIoDemand::default(),
            compute: StepComputeDemand {
                compulsory_matrix_flops: 1_000_000_000, // 10 us @ 100 TFLOP/s
                compulsory_vector_flops: 0,
            },
            unavoidable_causal_span_us: 0.0,
            extra_cuts: Vec::new(),
        };
        let vec_route = StepRouteAlternative {
            label: "vector_route".into(),
            io: StepExternalIoDemand::default(),
            compute: StepComputeDemand {
                compulsory_matrix_flops: 0,
                compulsory_vector_flops: 1_000_000_000, // 50 us @ 20 TFLOP/s
            },
            unavoidable_causal_span_us: 0.0,
            extra_cuts: Vec::new(),
        };
        let route_floor = StepSemanticFloor::compute_over_legal_routes(
            &[mat_route, vec_route],
            &agg_env,
            ResidencyCut::ColdDram,
            TimingBoundary::DeviceBusy,
            1,
            0,
            false,
        )
        .unwrap();
        assert!((route_floor.step_floor_us - 10.0).abs() < 1e-9);
        assert!(route_floor.provenance.is_conditional());

        // 4. Shared compute unit joint throughput inequality on StepHardwarePeakEnvelope:
        //    mat = 10 us solo, vec = 10 us solo, shared unit gamma = 1.0 => 20 us (NOT max=10 us!).
        let shared_env = agg_env.clone().with_shared_compute_unit(1.0);
        let shared_floor = StepSemanticFloor::compute_with_cuts(
            &StepExternalIoDemand::default(),
            StepComputeDemand {
                compulsory_matrix_flops: 1_000_000_000, // 10 us
                compulsory_vector_flops: 200_000_000,   // 10 us
            },
            &shared_env,
            ResidencyCut::ColdDram,
            TimingBoundary::DeviceBusy,
            1,
            0,
            0.0,
            &[],
            false,
        )
        .unwrap();
        assert!((shared_floor.step_floor_us - 20.0).abs() < 1e-9);
        assert_eq!(shared_floor.dominant_axis, StepFloorAxis::SharedComputeUnit);
    }
}
