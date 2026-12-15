//! Pure-physics resource graph, pipeline overlap, and device floor reporting.
//!
//! Zero model names, zero op-name tables, zero SKU lookup tables: every
//! decision is derived strictly from [`DeviceSpec`] static capabilities/limits
//! and calibrated [`DevicePhysics`] rates.

use std::num::{NonZeroU32, NonZeroU64};

pub use seismic_operand::recipe::{
    ExecutionModeEdge, ExecutionModeKind, MatrixLayoutTransparency, PackedDotSignMode,
    PackedDotSpec,
};
#[cfg(test)]
use seismic_operand::recipe::SubgroupContract;
use seismic_measure::floor::{
    check_scope_match, FloorComparison, MeasuredExecutionTime, ProblemIdentity,
    ServiceDemand, ServiceEnvelope, ServiceRatio, ServiceTimeBound, UnknownGapReason,
};
use seismic_operand::{
    DevicePhysics, DeviceSpec, DialectVersionFloor, ExecutionPhysics, MatrixAtomSpec, MatrixElem,
    MemoryBackingKind, MemoryLevelRole, SampledRate,
};

/// Static register file residency limit for a device context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RegisterResidency {
    /// Target explicitly reports per-SM/CU register file capacity.
    Explicit { max_regs_per_sm: u32 },
    /// Register residency is hidden by the driver/compiler (CPU or compiler-managed GPU).
    DriverOpaque,
}

impl RegisterResidency {
    pub const fn explicit(self) -> Option<u32> {
        match self {
            Self::Explicit { max_regs_per_sm } => Some(max_regs_per_sm),
            Self::DriverOpaque => None,
        }
    }
}

/// Available CTA-local shared memory bytes after deducting hardware/driver reserved bytes.
pub fn device_avail_smem_per_cta(spec: &DeviceSpec) -> u32 {
    let limits = spec.limits();
    limits
        .max_smem_bytes_per_cta
        .saturating_sub(limits.reserved_smem_bytes_per_cta)
}

/// True iff any shared capacity pool in `spec.hierarchy().shared_pools` bills
/// static register union across disjoint live ranges (`register_union_tax > 0`).
pub fn device_has_register_union_tax(spec: &DeviceSpec) -> bool {
    spec.hierarchy()
        .shared_pools
        .iter()
        .any(|p| p.register_union_tax.is_finite() && p.register_union_tax > 0.0)
}

/// Static per-SM/CU workgroup shared memory capacity in bytes derived purely
/// from `spec` (no empirical rates).
pub fn device_max_smem_per_sm_for_spec(spec: &DeviceSpec) -> u32 {
    let avail = device_avail_smem_per_cta(spec);
    if avail > 0 {
        let cap_bytes = match spec
            .hierarchy()
            .memory_levels
            .iter()
            .find(|l| l.role == MemoryLevelRole::Workgroup)
            .and_then(|l| l.capacity_bytes)
        {
            Some(cap) => cap.max(u64::from(avail)),
            None => u64::from(avail),
        };
        cap_bytes.min(u64::from(u32::MAX)) as u32
    } else {
        0
    }
}

/// Per-SM/CU workgroup shared memory capacity in bytes derived from `spec` and `graph`.
pub fn device_max_smem_per_sm(spec: &DeviceSpec, graph: &ResourceGraph) -> u32 {
    let avail = device_avail_smem_per_cta(spec);
    if avail > 0 {
        let cap_bytes = match graph.workgroup_level().and_then(|lvl| lvl.capacity_bytes) {
            Some(cap) => cap.get().max(u64::from(avail)),
            None => u64::from(avail),
        };
        cap_bytes.min(u64::from(u32::MAX)) as u32
    } else {
        0
    }
}

/// Explicit static L2 / unified-L2 capacity in bytes reported by `spec.hierarchy()`.
/// Returns `None` when L2 capacity is unreported instead of silently fabricating `0`.
pub fn reported_l2_bytes_for_spec(spec: &DeviceSpec) -> Option<u64> {
    let levels = &spec.hierarchy().memory_levels;
    levels
        .iter()
        .find(|l| l.role == MemoryLevelRole::L2)
        .or_else(|| levels.iter().find(|l| l.role == MemoryLevelRole::UnifiedL2Dram))
        .and_then(|l| l.capacity_bytes)
}

/// Static L2 capacity in bytes reported by `spec.hierarchy()`.
///
/// Fails closed (panics) if `spec.hierarchy()` does not report an L2 capacity
/// rather than silently substituting `0`. Callers that handle unreported L2
/// must inspect [`reported_l2_bytes_for_spec`] explicitly.
pub fn device_l2_bytes_for_spec(spec: &DeviceSpec) -> u64 {
    match reported_l2_bytes_for_spec(spec) {
        Some(bytes) => bytes,
        None => panic!(
            "device_l2_bytes_for_spec requires an explicit L2 capacity in DeviceSpec::hierarchy()"
        ),
    }
}

fn shared_pools_from_spec(spec: &DeviceSpec) -> Vec<SharedCapacityPool> {
    spec.hierarchy()
        .shared_pools
        .iter()
        .map(|pool| SharedCapacityPool {
            pool_id: u32::from(pool.id),
            total_bytes: pool.total_bytes,
            min_cache_reserve_bytes: 0,
            register_union_tax: pool.register_union_tax.is_finite()
                && pool.register_union_tax > 0.0,
        })
        .collect()
}

fn select_register_file_pool(
    pools: &[SharedCapacityPool],
    workgroup_pool_id: Option<u32>,
) -> Option<&SharedCapacityPool> {
    if let Some(wg_id) = workgroup_pool_id {
        if let Some(pool) = pools
            .iter()
            .find(|p| p.pool_id == wg_id && p.backs_register_file())
        {
            return Some(pool);
        }
    }
    pools
        .iter()
        .filter(|p| p.backs_register_file())
        .min_by_key(|p| p.pool_id)
}

fn max_regs_per_sm_with_pool(
    spec: &DeviceSpec,
    pool: Option<&SharedCapacityPool>,
) -> RegisterResidency {
    let Some(reported) = spec.limits().residency.reported() else {
        return RegisterResidency::DriverOpaque;
    };
    let max_regs_per_sm = match pool {
        Some(pool) => u64::from(reported.max_regs_per_sm).min(pool.allocatable_bytes() / 4) as u32,
        None => reported.max_regs_per_sm,
    };
    RegisterResidency::Explicit { max_regs_per_sm }
}

/// Static register file residency limit derived purely from `spec` (no empirical rates).
/// A shared physical pool that backs registers can further constrain the per-unit register file.
pub fn device_max_regs_per_sm_for_spec(spec: &DeviceSpec) -> RegisterResidency {
    let pools = shared_pools_from_spec(spec);
    let wg_pool_id = spec
        .hierarchy()
        .memory_levels
        .iter()
        .find(|l| {
            l.role == MemoryLevelRole::Workgroup && l.backing == MemoryBackingKind::SharedCapacity
        })
        .and_then(|l| l.shared_pool_id)
        .map(u32::from);
    max_regs_per_sm_with_pool(spec, select_register_file_pool(&pools, wg_pool_id))
}

/// A shared physical pool can further constrain the per-unit register file.
/// A cache-only pool cannot. Neither launch geometry nor register demand
/// implies a register capacity.
pub fn device_max_regs_per_sm(spec: &DeviceSpec, graph: &ResourceGraph) -> RegisterResidency {
    max_regs_per_sm_with_pool(spec, graph.register_file_pool())
}

/// Search horizon only. Where the compiler hides residency, explore one
/// group per known unit and record omitted splits. The measured concurrency
/// of a dependent FMA chain does not describe a split reduction.
pub(crate) fn split_search_groups(spec: &DeviceSpec) -> u64 {
    let units = u64::from(device_num_sms(spec));
    match spec.limits().residency.reported() {
        Some(r) => units * u64::from(r.max_ctas_per_sm),
        None => units,
    }
}

/// Execution-unit (SM / GPU core / CU / CPU core) count derived from `spec.hierarchy()`.
pub fn device_num_sms(spec: &DeviceSpec) -> u32 {
    spec.hierarchy()
        .execution_domain_ids
        .len()
        .max(1)
        .min(u32::MAX as usize) as u32
}

/// True iff `spec` supports Programmatic Dependent Launch (`griddepcontrol`, SM90+).
pub fn device_supports_pdl(spec: &DeviceSpec) -> bool {
    matches!(
        spec.dialect_floor(),
        DialectVersionFloor::CudaPtx { sm_arch, .. } if sm_arch >= 90
    )
}

fn matrix_compute_rate(
    physics: &DevicePhysics,
    operand_elem_bytes: Option<u32>,
) -> Result<CalibratedRate, String> {
    let matrices = physics.matrices();
    if matrices.is_empty() {
        return Err("unmeasured matrix compute rate: no calibrated matrix atoms".to_string());
    }
    let fp_atoms: Vec<_> = matrices
        .iter()
        .filter(|m| m.atom.acc == MatrixElem::F32)
        .collect();
    let pool: Vec<_> = if let Some(elem_b) = operand_elem_bytes {
        let exact: Vec<_> = fp_atoms
            .iter()
            .copied()
            .filter(|m| {
                MatrixAtomSpec::elem_min_bytes(m.atom.a) == elem_b
                    && MatrixAtomSpec::elem_min_bytes(m.atom.b) == elem_b
            })
            .collect();
        if !exact.is_empty() {
            exact
        } else if !fp_atoms.is_empty() {
            fp_atoms
        } else {
            matrices.iter().collect()
        }
    } else if !fp_atoms.is_empty() {
        fp_atoms
    } else {
        matrices.iter().collect()
    };
    let best = pool
        .into_iter()
        .max_by(|a, b| a.ops_per_ns.nominal().total_cmp(&b.ops_per_ns.nominal()))
        .expect("nonempty calibrated matrix pool");
    Ok(CalibratedRate::from_sampled(best.ops_per_ns))
}

// ---- 4. Little's Law Software-Pipelining & Prefetch Overlap Plan ----

/// Add `+16B` bank-conflict padding when a 16B-aligned SMEM/LDS/TG-SRAM row
/// stride is a multiple of 64B (64B/128B/256B -> 4–8-way conflicts on 32-bank
/// shared memory). Single owner shared by schedule SMEM sizing and codegen.
#[inline]
pub const fn bank_conflict_padded_stride(raw_bytes: u32) -> u32 {
    let rem = raw_bytes % 16;
    let aligned = if rem == 0 {
        raw_bytes
    } else {
        raw_bytes.saturating_add(16 - rem)
    };
    if aligned >= 64 && aligned % 64 == 0 {
        aligned.saturating_add(16)
    } else {
        aligned
    }
}

/// Physical stage transport class for [`derive_pipeline_overlap_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineStageMode {
    /// Hardware asynchronous copy (`TMA` or `cp.async`) supporting deep multi-stage queues.
    HardwareAsync {
        /// True for warp-specialized TMA producer/consumer pipelines (adds +1 stage
        /// to decouple asynchronous producer/consumer phase turnaround).
        warp_specialized: bool,
    },
    /// Synchronous GPU global->shared staging (`Vector16Copy`, `SwarToSmem`,
    /// `ExactSignedI8Scale2`): double-buffers (`<= 2` stages) when 2 stages fit
    /// in SMEM/LDS/TG-SRAM.
    SyncSmem {
        /// True when the tile copy can split `ld_global -> regs` before MMA and
        /// `st_shared` after MMA without exceeding the register budget.
        register_buffer_eligible: bool,
    },
    /// Direct global/device tensor reads (zero operand SMEM staging; `stage_count = 1`).
    DirectDevice,
    /// CPU tiled SIMD pipeline (`stage_count = 1`, Little's Law `cpu_prefetch_bytes`).
    Cpu,
}

/// Geometry and memory footprint inputs for [`derive_pipeline_overlap_plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineOverlapQuery {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    /// Global bytes loaded per K-tile per CTA (A + B codes & scales).
    pub tile_global_bytes: u32,
    /// Shared memory bytes consumed per pipeline stage (codes + staged scales + mbarriers).
    pub stage_smem_bytes: u32,
    /// Fixed shared memory bytes that do not scale with `stage_count` (epilogue, s32 stage, etc.).
    pub fixed_smem_bytes: u32,
    /// Target resident CTAs per SM/CU to preserve occupancy when sizing SMEM stages.
    pub ctas_per_sm_target: u32,
    pub mode: PipelineStageMode,
}

/// Closed-form Little's Law software-pipelining & prefetch overlap plan derived
/// strictly from [`DeviceSpec`] (zero SKU tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineOverlapPlan {
    /// Number of SMEM/LDS/TG-SRAM pipeline stages (`0` if even 1 stage exceeds SMEM cap).
    pub stage_count: u8,
    /// On non-`cp.async` GPUs, split `ld_global -> regs` before MMA and `st_shared`
    /// after MMA so global load latency hides behind MMA instead of stalling on
    /// `s_waitcnt vmcnt(0)` before compute.
    pub register_buffered_copy: bool,
    /// Little's Law CPU prefetch lookahead distance in bytes (`0` on GPUs).
    pub cpu_prefetch_bytes: u32,
}

/// Derive the optimal SMEM pipeline stage count, register-buffered copy policy,
/// and CPU prefetch lookahead distance from [`DevicePhysics`] via Little's Law.
/// Missing calibration is an explicit sizing failure. A returned plan
/// can still carry zero stages for a proven capacity failure.
pub fn derive_pipeline_overlap_plan(
    query: PipelineOverlapQuery,
    physics: &DevicePhysics,
) -> Result<PipelineOverlapPlan, String> {
    let spec = physics.spec();
    let graph = ResourceGraph::from_physics(physics);
    let avail_smem_per_cta = device_avail_smem_per_cta(spec);
    let max_smem_per_sm = device_max_smem_per_sm(spec, &graph);
    let num_sms = device_num_sms(spec);
    Ok(match query.mode {
        PipelineStageMode::DirectDevice => PipelineOverlapPlan {
            stage_count: u8::from(query.fixed_smem_bytes <= avail_smem_per_cta),
            register_buffered_copy: false,
            cpu_prefetch_bytes: 0,
        },
        PipelineStageMode::Cpu => {
            // A distance in bytes has no fixed line quantum or L1 budget.
            // The issuing backend owns alignment of prefetch instructions.
            let bytes = graph.stream_window_per_worker(num_sms)?.ceil();
            if !bytes.is_finite() || bytes > f64::from(u32::MAX) {
                return Err("prefetch distance exceeds the addressable range".into());
            }
            PipelineOverlapPlan {
                stage_count: 1,
                register_buffered_copy: false,
                cpu_prefetch_bytes: bytes as u32,
            }
        }
        PipelineStageMode::HardwareAsync { warp_specialized } => {
            let ctas_per_sm = query.ctas_per_sm_target;
            if ctas_per_sm == 0 || query.stage_smem_bytes == 0 {
                return Err("staged transport requires positive CTA and stage sizes".into());
            }
            let smem_cap = avail_smem_per_cta.min(max_smem_per_sm / ctas_per_sm);
            if query.fixed_smem_bytes > smem_cap {
                return Ok(PipelineOverlapPlan {
                    stage_count: 0,
                    register_buffered_copy: false,
                    cpu_prefetch_bytes: 0,
                });
            }
            let s_max = smem_cap
                .saturating_sub(query.fixed_smem_bytes)
                / query.stage_smem_bytes;
            if s_max == 0 {
                return Ok(PipelineOverlapPlan {
                    stage_count: 0,
                    register_buffered_copy: false,
                    cpu_prefetch_bytes: 0,
                });
            }
            let dram = graph.dram_level();
            let stream_bw_gb_s = dram.read_bw_gb_s()?;
            let mem_latency_ns = dram.latency()?;
            let (l2_bw_gb_s, _) = graph.l2_rate_and_capacity()?;
            let tc_tflops = matrix_compute_rate(physics, None)?.nominal * 1e-3;
            if [query.tile_m, query.tile_n, query.tile_k, query.tile_global_bytes].contains(&0) {
                return Err("async transport requires a nonempty transfer and compute tile".into());
            }
            let active_ctas = f64::from(num_sms) * f64::from(ctas_per_sm);
            let stream_bw_per_cta = stream_bw_gb_s / active_ctas;
            let l2_bw_per_cta = l2_bw_gb_s / active_ctas;
            let tc_per_cta = (tc_tflops * 1e3) / active_ctas;

            let flops_per_step = 2.0
                * f64::from(query.tile_m)
                * f64::from(query.tile_n)
                * f64::from(query.tile_k);
            let t_compute_ns = flops_per_step / tc_per_cta;
            let tile_bytes_f = f64::from(query.tile_global_bytes);
            let t_xfer_ns = tile_bytes_f / l2_bw_per_cta;
            let t_step_ns = t_compute_ns.max(t_xfer_ns);

            let bif_cta = stream_bw_per_cta * mem_latency_ns;
            let in_flight_lat = (mem_latency_ns / t_step_ns).ceil() as u32;
            let in_flight_bw = (bif_cta / tile_bytes_f).ceil() as u32;
            let s_req = 1u32
                .saturating_add(in_flight_lat.max(in_flight_bw))
                .saturating_add(u32::from(warp_specialized));

            let stage_count = if s_max < 2 {
                s_max as u8
            } else {
                s_req.clamp(2, s_max.min(u32::from(u8::MAX))) as u8
            };
            PipelineOverlapPlan {
                stage_count,
                register_buffered_copy: false,
                cpu_prefetch_bytes: 0,
            }
        }
        PipelineStageMode::SyncSmem {
            register_buffer_eligible,
        } => {
            let ctas_per_sm = query.ctas_per_sm_target;
            if ctas_per_sm == 0 || query.stage_smem_bytes == 0 {
                return Err("staged transport requires positive CTA and stage sizes".into());
            }
            let smem_cap = avail_smem_per_cta.min(max_smem_per_sm / ctas_per_sm);
            if query.fixed_smem_bytes > smem_cap {
                return Ok(PipelineOverlapPlan {
                    stage_count: 0,
                    register_buffered_copy: false,
                    cpu_prefetch_bytes: 0,
                });
            }
            let s_max = smem_cap
                .saturating_sub(query.fixed_smem_bytes)
                / query.stage_smem_bytes;
            let stage_count = s_max.min(2) as u8;
            PipelineOverlapPlan {
                stage_count,
                register_buffered_copy: register_buffer_eligible && stage_count >= 2,
                cpu_prefetch_bytes: 0,
            }
        }
    })
}

// ============================================================================
// 5. Generic ResourceGraph, Execution Domains, Mode Edges & Uncertainty Bounds
// ============================================================================
//
// Zero hardware, vendor, or backend name branching: every legality check,
// traffic equation, occupancy limit, water-filling partition, mode amortization,
// and floor interval is derived strictly from numeric graph/capability data.

/// Physical backing class for a [`MemoryLevel`] in a [`ResourceGraph`].
///
/// Workgroup/local memory is an address-space + visibility contract whose
/// physical backing maps onto either a dedicated SRAM service, an explicitly
/// banked SRAM service, a shared cache/LSU pipe, a unified capacity pool shared
/// with registers, a hybrid dedicated+spill tier, or an opaque driver-managed layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MemoryBacking {
    /// Dedicated on-chip SRAM service with capacity independent of register file
    /// and L1 cache (e.g., dedicated SMEM / LDS / SLM) without bank geometry witness.
    Dedicated,
    /// Dedicated banked on-chip SRAM with proven positive bank count and bank width.
    /// Exact GF(2) bank-conflict analysis is legal iff a level has this backing.
    BankedSram {
        banks: NonZeroU32,
        bank_width_bytes: NonZeroU32,
    },
    /// No dedicated SRAM pipe: physical traffic traverses the same LSU/L1/L2
    /// path as global memory (charging write + read + eviction traffic on the
    /// backing cache/LSU service).
    CacheBacked,
    /// Physical capacity shares a single unified on-core pool (`shared_pool_id`)
    /// with registers and minimum cache reserve, coupling workgroup SRAM size
    /// directly to resident CTA occupancy.
    SharedCapacity { shared_pool_id: u32 },
    /// Up to `dedicated_bytes` served from a dedicated SRAM pipe; excess spills
    /// to `spill_level` with coherence/fence cost.
    Hybrid {
        dedicated_bytes: u64,
        spill_level: u32,
    },
    /// Physical bank and layout mapping is opaque (e.g., opaque cooperative
    /// tensor or driver-managed scratchpad); exact GF(2) bank-conflict inference
    /// is forbidden by construction.
    Opaque,
}

/// Calibrated positive rate or latency interval `[lo, nominal, hi]`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CalibratedRate {
    /// Conservative lower bound (e.g., 95% CI lower).
    pub lo: f64,
    /// Point estimate (median / nominal).
    pub nominal: f64,
    /// Optimistic upper bound (e.g., 95% CI upper).
    pub hi: f64,
}

impl CalibratedRate {
    /// Construct a validated [`CalibratedRate`] enforcing `0 < lo <= nominal <= hi`.
    pub fn new(lo: f64, nominal: f64, hi: f64) -> Result<Self, String> {
        if !lo.is_finite() || !nominal.is_finite() || !hi.is_finite() {
            return Err("CalibratedRate bounds must be finite".to_string());
        }
        if lo <= 0.0 || lo > nominal || nominal > hi {
            return Err(format!(
                "CalibratedRate requires 0 < lo ({lo}) <= nominal ({nominal}) <= hi ({hi})"
            ));
        }
        Ok(Self { lo, nominal, hi })
    }

    /// Project a validated [`SampledRate`] directly into a [`CalibratedRate`] (infallible).
    pub fn from_sampled(rate: SampledRate) -> Self {
        Self {
            lo: rate.lo(),
            nominal: rate.nominal(),
            hi: rate.hi(),
        }
    }

    /// Construct a symmetric relative-uncertainty interval `nominal * (1 ± rel_err)`.
    pub fn from_nominal_and_rel_err(nominal: f64, rel_err: f64) -> Result<Self, String> {
        if !rel_err.is_finite() || !(0.0..1.0).contains(&rel_err) {
            return Err(format!(
                "CalibratedRate rel_err ({rel_err}) must be in [0.0, 1.0)"
            ));
        }
        Self::new(nominal * (1.0 - rel_err), nominal, nominal * (1.0 + rel_err))
    }

    /// Exact zero-uncertainty rate (`lo == nominal == hi`).
    pub fn exact(nominal: f64) -> Result<Self, String> {
        Self::new(nominal, nominal, nominal)
    }
}

/// Calibrated bandwidth status for a [`MemoryLevel`] in a [`ResourceGraph`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MemoryLevelRate {
    /// Independently measured tier bandwidth in bytes/ns (GB/s).
    Measured(CalibratedRate),
    /// Tier bandwidth is governed by the operational working-set curve rather than
    /// a separate attributed scalar tier rate.
    OperationalCurve,
}

impl MemoryLevelRate {
    pub fn measured(self) -> Option<CalibratedRate> {
        match self {
            Self::Measured(rate) => Some(rate),
            Self::OperationalCurve => None,
        }
    }

    pub fn validate(self) -> Result<(), String> {
        match self {
            Self::Measured(r) => CalibratedRate::new(r.lo, r.nominal, r.hi).map(|_| ()),
            Self::OperationalCurve => Ok(()),
        }
    }
}

/// Calibrated latency / fence observation for a [`MemoryLevel`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum TierLatency {
    /// Measured access or synchronization latency interval (ns).
    Measured(CostInterval),
    /// Tier latency / fence was not separately probed (e.g. non-local tier).
    Unprobed,
}

impl TierLatency {
    pub fn measured(self) -> Option<CostInterval> {
        match self {
            Self::Measured(cost) => Some(cost),
            Self::Unprobed => None,
        }
    }

    pub fn validate(self) -> Result<(), String> {
        match self {
            Self::Measured(c) => CostInterval::new(c.lo_ns, c.nominal_ns, c.hi_ns).map(|_| ()),
            Self::Unprobed => Ok(()),
        }
    }
}

/// One memory tier / service node in a [`ResourceGraph`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MemoryLevel {
    /// Stable numeric node identifier referenced by `MemoryBacking::Hybrid { spill_level }`.
    pub id: u32,
    /// Human-readable label for diagnostics only — never inspected by any solver.
    pub label: String,
    /// Physical capacity in bytes (`None` if unreported / unbounded — never coerced to `0`).
    pub capacity_bytes: Option<NonZeroU64>,
    /// Calibrated read bandwidth in bytes/ns, or operational working-set curve.
    pub read_bandwidth: MemoryLevelRate,
    /// Calibrated write bandwidth in bytes/ns, or operational working-set curve.
    pub write_bandwidth: MemoryLevelRate,
    /// Loaded/unloaded access latency in ns, when probed.
    pub latency_ns: TierLatency,
    /// Coherence / fence / barrier synchronization cost at this level in ns.
    pub coherence_fence_ns: TierLatency,
    /// Physical backing model for this memory tier (carries bank geometry via `BankedSram`).
    pub backing: MemoryBacking,
}

impl MemoryLevel {
    pub fn validate(&self) -> Result<(), String> {
        self.read_bandwidth
            .validate()
            .map_err(|e| format!("MemoryLevel {} invalid read bandwidth: {e}", self.id))?;
        self.write_bandwidth
            .validate()
            .map_err(|e| format!("MemoryLevel {} invalid write bandwidth: {e}", self.id))?;
        self.latency_ns
            .validate()
            .map_err(|e| format!("MemoryLevel {} invalid loaded latency: {e}", self.id))?;
        self.coherence_fence_ns
            .validate()
            .map_err(|e| format!("MemoryLevel {} invalid fence latency: {e}", self.id))?;
        Ok(())
    }

    fn read_rate(&self) -> Result<CalibratedRate, String> {
        self.read_bandwidth
            .measured()
            .ok_or_else(|| format!("unmeasured read bandwidth for {}", self.label))
    }

    pub fn read_bw_gb_s(&self) -> Result<f64, String> {
        Ok(self.read_rate()?.nominal)
    }

    pub fn write_bw_gb_s(&self) -> Result<f64, String> {
        Ok(self.write_rate()?.nominal)
    }

    fn write_rate(&self) -> Result<CalibratedRate, String> {
        self.write_bandwidth
            .measured()
            .ok_or_else(|| format!("unmeasured write bandwidth for {}", self.label))
    }

    fn latency(&self) -> Result<f64, String> {
        self.latency_ns
            .measured()
            .map(|v| v.nominal_ns)
            .ok_or_else(|| format!("unmeasured loaded latency for {}", self.label))
    }

    /// Whether exact GF(2) bank-conflict analysis is legal on this level.
    pub const fn supports_exact_bank_analysis(&self) -> bool {
        matches!(self.backing, MemoryBacking::BankedSram { .. })
    }
}

/// Unified physical capacity pool shared across registers, workgroup SRAM, and
/// minimum cache reserve (`MemoryBacking::SharedCapacity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SharedCapacityPool {
    pub pool_id: u32,
    /// Total on-core unified SRAM capacity in bytes.
    pub total_bytes: u64,
    /// Minimum cache reserve `C_L1_min` unavailable to registers/workgroup SRAM.
    pub min_cache_reserve_bytes: u64,
    /// Whether register allocation bills static union across disjoint live ranges.
    pub register_union_tax: bool,
}

impl SharedCapacityPool {
    pub fn validate(&self) -> Result<(), String> {
        if self.total_bytes == 0 {
            return Err(format!(
                "SharedCapacityPool {} total_bytes must be > 0",
                self.pool_id
            ));
        }
        if self.min_cache_reserve_bytes >= self.total_bytes {
            return Err(format!(
                "SharedCapacityPool {} min_cache_reserve_bytes ({}) must be < total_bytes ({})",
                self.pool_id, self.min_cache_reserve_bytes, self.total_bytes
            ));
        }
        Ok(())
    }

    /// Bytes available for resident CTA registers + workgroup SRAM.
    pub const fn allocatable_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(self.min_cache_reserve_bytes)
    }

    /// True iff this shared capacity pool explicitly backs the on-core register
    /// file (as opposed to a cache/workgroup-only pool).
    pub const fn backs_register_file(&self) -> bool {
        self.register_union_tax
    }
}

/// Typed memory hierarchy topology eliminating dangling raw-ID `Option<u32>` lookups.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MemoryHierarchy {
    /// Separate L2 and DRAM tiers (whether or not L2 has an attributed scalar rate).
    Discrete {
        workgroup: Option<MemoryLevel>,
        l1: Option<MemoryLevel>,
        l2: MemoryLevel,
        dram: MemoryLevel,
        other: Vec<MemoryLevel>,
    },
    /// Explicitly unified L2/DRAM single backing endpoint (`MemoryLevelRole::UnifiedL2Dram`).
    Unified {
        workgroup: Option<MemoryLevel>,
        l1: Option<MemoryLevel>,
        dram: MemoryLevel,
        other: Vec<MemoryLevel>,
    },
}

impl MemoryHierarchy {
    pub fn dram(&self) -> &MemoryLevel {
        match self {
            Self::Discrete { dram, .. } | Self::Unified { dram, .. } => dram,
        }
    }

    pub fn l2(&self) -> Option<&MemoryLevel> {
        match self {
            Self::Discrete { l2, .. } => Some(l2),
            Self::Unified { .. } => None,
        }
    }

    pub fn l1(&self) -> Option<&MemoryLevel> {
        match self {
            Self::Discrete { l1, .. } | Self::Unified { l1, .. } => l1.as_ref(),
        }
    }

    pub fn workgroup(&self) -> Option<&MemoryLevel> {
        match self {
            Self::Discrete { workgroup, .. } | Self::Unified { workgroup, .. } => {
                workgroup.as_ref()
            }
        }
    }

    pub fn has_distinct_l2(&self) -> bool {
        matches!(self, Self::Discrete { .. })
    }

    pub fn levels(&self) -> Vec<&MemoryLevel> {
        let mut out = Vec::with_capacity(4);
        match self {
            Self::Discrete {
                workgroup,
                l1,
                l2,
                dram,
                other,
            } => {
                if let Some(wg) = workgroup {
                    out.push(wg);
                }
                if let Some(l1) = l1 {
                    out.push(l1);
                }
                out.push(l2);
                out.push(dram);
                out.extend(other.iter());
            }
            Self::Unified {
                workgroup,
                l1,
                dram,
                other,
            } => {
                if let Some(wg) = workgroup {
                    out.push(wg);
                }
                if let Some(l1) = l1 {
                    out.push(l1);
                }
                out.push(dram);
                out.extend(other.iter());
            }
        }
        out
    }

    pub fn levels_mut(&mut self) -> Vec<&mut MemoryLevel> {
        let mut out = Vec::with_capacity(4);
        match self {
            Self::Discrete {
                workgroup,
                l1,
                l2,
                dram,
                other,
            } => {
                if let Some(wg) = workgroup {
                    out.push(wg);
                }
                if let Some(l1) = l1 {
                    out.push(l1);
                }
                out.push(l2);
                out.push(dram);
                out.extend(other.iter_mut());
            }
            Self::Unified {
                workgroup,
                l1,
                dram,
                other,
            } => {
                if let Some(wg) = workgroup {
                    out.push(wg);
                }
                if let Some(l1) = l1 {
                    out.push(l1);
                }
                out.push(dram);
                out.extend(other.iter_mut());
            }
        }
        out
    }
}

/// Generic target-agnostic calibrated memory resource graph modeling dedicated SRAM,
/// banked SRAM, cache-backed workgroup memory, unified shared-capacity pools,
/// hybrid spill tiers, and opaque memory levels.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ResourceGraph {
    pub hierarchy: MemoryHierarchy,
    pub shared_pools: Vec<SharedCapacityPool>,
}

impl ResourceGraph {
    pub fn validate(&self) -> Result<(), String> {
        let levels = self.hierarchy.levels();
        for (i, lvl) in levels.iter().enumerate() {
            lvl.validate()?;
            if levels[..i].iter().any(|prev| prev.id == lvl.id) {
                return Err(format!("duplicate MemoryLevel id {}", lvl.id));
            }
        }
        for (i, pool) in self.shared_pools.iter().enumerate() {
            pool.validate()?;
            if self.shared_pools[..i]
                .iter()
                .any(|prev| prev.pool_id == pool.pool_id)
            {
                return Err(format!("duplicate SharedCapacityPool id {}", pool.pool_id));
            }
        }
        for lvl in &levels {
            match lvl.backing {
                MemoryBacking::SharedCapacity { shared_pool_id } => {
                    if self.shared_pool(shared_pool_id).is_none() {
                        return Err(format!(
                            "MemoryLevel {} references missing shared_pool_id {}",
                            lvl.id, shared_pool_id
                        ));
                    }
                }
                MemoryBacking::Hybrid { spill_level, .. } => {
                    if spill_level == lvl.id || self.level(spill_level).is_none() {
                        return Err(format!(
                            "MemoryLevel {} references invalid spill_level {}",
                            lvl.id, spill_level
                        ));
                    }
                }
                MemoryBacking::Dedicated
                | MemoryBacking::BankedSram { .. }
                | MemoryBacking::CacheBacked
                | MemoryBacking::Opaque => {}
            }
        }
        if let MemoryHierarchy::Discrete { l2, .. } = &self.hierarchy {
            if l2.read_bandwidth.measured().is_some() && l2.capacity_bytes.is_none() {
                return Err(format!(
                    "MemoryLevel {} ({}) has attributed L2 bandwidth without a known non-zero capacity_bytes",
                    l2.id, l2.label
                ));
            }
        }
        Ok(())
    }

    pub fn level(&self, id: u32) -> Option<&MemoryLevel> {
        self.hierarchy.levels().into_iter().find(|l| l.id == id)
    }

    pub fn shared_pool(&self, pool_id: u32) -> Option<&SharedCapacityPool> {
        self.shared_pools.iter().find(|p| p.pool_id == pool_id)
    }

    pub fn dram_level(&self) -> &MemoryLevel {
        self.hierarchy.dram()
    }

    pub fn l2_level(&self) -> Option<&MemoryLevel> {
        self.hierarchy.l2()
    }

    pub fn l1_level(&self) -> Option<&MemoryLevel> {
        self.hierarchy.l1()
    }

    pub fn workgroup_level(&self) -> Option<&MemoryLevel> {
        self.hierarchy.workgroup()
    }

    pub fn has_distinct_l2(&self) -> bool {
        self.hierarchy.has_distinct_l2()
    }

    /// True iff this resource graph exposes an explicit workgroup/local memory tier.
    pub fn has_workgroup_memory(&self) -> bool {
        self.workgroup_level().is_some()
    }

    /// Physical backing of the workgroup/local memory tier, if present.
    pub fn workgroup_backing(&self) -> Option<MemoryBacking> {
        self.workgroup_level().map(|lvl| lvl.backing)
    }

    /// True iff any shared capacity pool in this resource graph bills the static
    /// register union across disjoint live ranges.
    pub fn has_register_union_tax(&self) -> bool {
        self.shared_pools.iter().any(|p| p.backs_register_file())
    }

    /// Shared capacity pool that explicitly backs the on-core register file,
    /// selected by register-backing identity rather than slice position.
    ///
    /// Prefers the workgroup tier's referenced pool when it backs registers;
    /// otherwise selects deterministically by smallest `pool_id` so results are
    /// invariant to `shared_pools` ordering and ignore cache/SMEM-only pools.
    pub fn register_file_pool(&self) -> Option<&SharedCapacityPool> {
        let wg_pool_id = match self.workgroup_backing() {
            Some(MemoryBacking::SharedCapacity { shared_pool_id }) => Some(shared_pool_id),
            _ => None,
        };
        select_register_file_pool(&self.shared_pools, wg_pool_id)
    }

    /// Shared capacity pool jointly backing BOTH workgroup shared memory AND
    /// the register file. Simultaneous RF+SMEM union billing applies only when
    /// this returns `Some`.
    pub fn workgroup_register_union_pool(&self) -> Option<&SharedCapacityPool> {
        match self.workgroup_backing() {
            Some(MemoryBacking::SharedCapacity { shared_pool_id }) => self
                .shared_pool(shared_pool_id)
                .filter(|p| p.backs_register_file()),
            _ => None,
        }
    }

    /// No launch timing or other memory tier can substitute for a local barrier.
    fn barrier_interval(&self) -> Result<CostInterval, &'static str> {
        let local = self
            .workgroup_level()
            .or_else(|| self.l1_level())
            .or_else(|| self.l2_level());
        local
            .and_then(|level| level.coherence_fence_ns.measured())
            .ok_or("unmeasured local barrier latency")
    }

    pub fn barrier_latency_ns(&self) -> Result<f64, &'static str> {
        self.barrier_interval().map(|cost| cost.nominal_ns)
    }

    fn l2_level_or_err(&self) -> Result<&MemoryLevel, String> {
        self.l2_level()
            .or(match &self.hierarchy {
                MemoryHierarchy::Unified { dram, .. } => Some(dram),
                MemoryHierarchy::Discrete { .. } => None,
            })
            .ok_or_else(|| "missing L2 level".into())
    }

    fn l2_rate_and_capacity(&self) -> Result<(f64, NonZeroU64), String> {
        let level = self.l2_level_or_err()?;
        let cap = level
            .capacity_bytes
            .ok_or_else(|| format!("unreported L2 capacity for {}", level.label))?;
        Ok((level.read_bw_gb_s()?, cap))
    }

    /// Bytes in flight to cover one observed stream latency per worker.
    pub(crate) fn stream_window_per_worker(&self, workers: u32) -> Result<f64, String> {
        if workers == 0 {
            return Err("stream window requires a positive worker count".into());
        }
        let level = self.dram_level();
        Ok(level.read_bw_gb_s()? * level.latency()? / f64::from(workers))
    }

    /// Construct a validated calibrated [`ResourceGraph`] directly from
    /// [`DevicePhysics`], combining `physics.spec().hierarchy()` static topology
    /// with calibrated rates from `DevicePhysics` (single authority: never reads
    /// empirical rates from `DeviceSpec`).
    ///
    /// Fails closed with `Err` if a memory tier declares an inconsistent backing
    /// contract (such as `SharedCapacity` without a matching pool in `shared_pools`
    /// or `Hybrid` without a spill target) or an invalid measured latency.
    pub fn try_from_physics(physics: &DevicePhysics) -> Result<Self, String> {
        let spec = physics.spec();
        let hierarchy = spec.hierarchy();
        let limits = spec.limits();

        let shared_pools = shared_pools_from_spec(spec);

        let avail_smem_per_cta = limits
            .max_smem_bytes_per_cta
            .saturating_sub(limits.reserved_smem_bytes_per_cta);
        let has_workgroup = avail_smem_per_cta > 0;

        use MemoryLevelRole::*;
        let find = |role| hierarchy.memory_levels.iter().find(|level| level.role == role);
        let unified = find(UnifiedL2Dram);
        let has_l1 = find(L1).is_some();

        let (wg_bw, local_fence) = match physics.execution() {
            ExecutionPhysics::Gpu(gpu) => (
                MemoryLevelRate::Measured(CalibratedRate::from_sampled(
                    gpu.workgroup().bytes_per_ns,
                )),
                TierLatency::Measured(CostInterval::from_sampled_ns(gpu.workgroup().barrier_ns)),
            ),
            ExecutionPhysics::Cpu(_) => (MemoryLevelRate::OperationalCurve, TierLatency::Unprobed),
        };
        let (dram_bw, l2_bw) = match physics.memory() {
            seismic_operand::MemoryPhysics::Attributed {
                dram_read,
                l2_read,
                ..
            } => (
                MemoryLevelRate::Measured(CalibratedRate::from_sampled(*dram_read)),
                MemoryLevelRate::Measured(CalibratedRate::from_sampled(*l2_read)),
            ),
            seismic_operand::MemoryPhysics::Operational {
                dram_read,
                l2_read,
                ..
            } => (
                match dram_read {
                    Some(r) => MemoryLevelRate::Measured(CalibratedRate::from_sampled(*r)),
                    None => MemoryLevelRate::OperationalCurve,
                },
                match l2_read {
                    Some(r) => MemoryLevelRate::Measured(CalibratedRate::from_sampled(*r)),
                    None => MemoryLevelRate::OperationalCurve,
                },
            ),
        };
        let dram_latency = match physics
            .memory_tier_physics(&spec.default_store_key())
            .and_then(|tier| tier.unloaded_latency_ns)
        {
            Some(lat) => {
                let ns = lat.get().get();
                let interval = CostInterval::new(ns, ns, ns).map_err(|err| {
                    format!("calibrated dram unloaded_latency_ns violates CostInterval: {err}")
                })?;
                TierLatency::Measured(interval)
            }
            None => TierLatency::Unprobed,
        };

        let local_id = if has_workgroup {
            Some(0u32)
        } else if has_l1 {
            Some(1u32)
        } else if unified.is_none() {
            Some(2u32)
        } else {
            Some(3u32)
        };

        let make_level = |id: u32,
                          default_label: &str,
                          spec_lvl: Option<&seismic_operand::MemoryLevelSpec>,
                          fallback_capacity_bytes: Option<u64>,
                          bw: MemoryLevelRate,
                          latency_ns: TierLatency,
                          spill: Option<u32>|
         -> Result<MemoryLevel, String> {
            let capacity_bytes = match spec_lvl
                .and_then(|s| s.capacity_bytes)
                .or(fallback_capacity_bytes)
            {
                Some(0) => {
                    return Err(format!(
                        "MemoryLevel {id} ({default_label}) declares zero capacity_bytes"
                    ));
                }
                Some(bytes) => Some(NonZeroU64::new(bytes).expect("checked non-zero")),
                None => None,
            };
            let backing = match spec_lvl.map(|s| s.backing) {
                Some(MemoryBackingKind::Dedicated) => MemoryBacking::Dedicated,
                Some(MemoryBackingKind::CacheBacked) => MemoryBacking::CacheBacked,
                Some(MemoryBackingKind::SharedCapacity) => {
                    let Some(pool_id) = spec_lvl.and_then(|s| s.shared_pool_id).map(u32::from) else {
                        return Err(format!(
                            "MemoryLevel {id} ({default_label}) declares SharedCapacity without shared_pool_id"
                        ));
                    };
                    if !shared_pools.iter().any(|pool| pool.pool_id == pool_id) {
                        return Err(format!(
                            "MemoryLevel {id} ({default_label}) references missing shared_pool_id {pool_id}"
                        ));
                    }
                    MemoryBacking::SharedCapacity {
                        shared_pool_id: pool_id,
                    }
                }
                Some(MemoryBackingKind::Hybrid) => match (spill, capacity_bytes) {
                    (Some(spill_level), Some(dedicated)) => MemoryBacking::Hybrid {
                        dedicated_bytes: dedicated.get(),
                        spill_level,
                    },
                    (None, _) => {
                        return Err(format!(
                            "MemoryLevel {id} ({default_label}) declares Hybrid backing without a lower spill tier"
                        ));
                    }
                    (_, None) => {
                        return Err(format!(
                            "MemoryLevel {id} ({default_label}) declares Hybrid backing without known capacity_bytes"
                        ));
                    }
                },
                Some(MemoryBackingKind::Opaque) | None => MemoryBacking::Opaque,
            };
            let label = match spec_lvl {
                Some(s) => s.level_name.clone(),
                None => default_label.to_owned(),
            };
            Ok(MemoryLevel {
                id,
                label,
                capacity_bytes,
                read_bandwidth: bw,
                write_bandwidth: bw,
                latency_ns,
                coherence_fence_ns: if Some(id) == local_id {
                    local_fence
                } else {
                    TierLatency::Unprobed
                },
                backing,
            })
        };

        let l2_or_dram_id = if unified.is_some() { 3u32 } else { 2u32 };
        let workgroup = if has_workgroup {
            Some(make_level(
                0,
                "workgroup",
                find(Workgroup),
                Some(u64::from(avail_smem_per_cta)),
                wg_bw,
                TierLatency::Unprobed,
                Some(if has_l1 { 1 } else { l2_or_dram_id }),
            )?)
        } else {
            None
        };
        let l1 = if has_l1 {
            Some(make_level(
                1,
                "l1",
                find(L1),
                None,
                MemoryLevelRate::Measured(CalibratedRate::from_sampled(
                    physics.load_store_samples(),
                )),
                TierLatency::Unprobed,
                Some(l2_or_dram_id),
            )?)
        } else {
            None
        };
        let mut other: Vec<MemoryLevel> = Vec::new();
        for level in &hierarchy.memory_levels {
            if let Other(index) = level.role {
                other.push(make_level(
                    4 + u32::from(index),
                    "",
                    Some(level),
                    None,
                    MemoryLevelRate::OperationalCurve,
                    TierLatency::Unprobed,
                    None,
                )?);
            }
        }

        let mem_hierarchy = if let Some(unified_spec) = unified {
            let dram = make_level(
                3,
                "dram",
                Some(unified_spec),
                None,
                dram_bw,
                dram_latency,
                None,
            )?;
            MemoryHierarchy::Unified {
                workgroup,
                l1,
                dram,
                other,
            }
        } else {
            let l2 = make_level(
                2,
                "l2",
                find(L2),
                None,
                l2_bw,
                TierLatency::Unprobed,
                Some(3),
            )?;
            if physics.memory().is_attributed() && l2.capacity_bytes.is_none() {
                return Err(
                    "MemoryPhysics::Attributed discrete hierarchy requires an explicit non-zero L2 capacity_bytes"
                        .to_string(),
                );
            }
            let dram = make_level(
                3,
                "dram",
                find(Dram),
                None,
                dram_bw,
                dram_latency,
                None,
            )?;
            MemoryHierarchy::Discrete {
                workgroup,
                l1,
                l2,
                dram,
                other,
            }
        };

        let graph = Self {
            hierarchy: mem_hierarchy,
            shared_pools,
        };
        graph.validate()?;
        Ok(graph)
    }

    /// Construct a calibrated [`ResourceGraph`] directly from [`DevicePhysics`],
    /// combining `physics.spec().hierarchy()` static topology with calibrated
    /// rates from `DevicePhysics` (single authority: never reads empirical rates
    /// from `DeviceSpec`).
    ///
    /// Panics if `physics` carries an inconsistent backing/pool specification
    /// or invalid calibrated latency; use [`Self::try_from_physics`] to handle
    /// errors explicitly.
    pub fn from_physics(physics: &DevicePhysics) -> Self {
        match Self::try_from_physics(physics) {
            Ok(graph) => graph,
            Err(err) => panic!("ResourceGraph::from_physics invariant violated: {err}"),
        }
    }

}
// ---- Empirical cost intervals and conditional service comparisons ----

/// Empirical time cost interval `[lo_ns, nominal_ns, hi_ns]` propagating probe
/// calibration confidence intervals for candidate ranking and diagnosis.
///
/// **Never** a certified floor bound: empirical rates and candidate schedule
/// costs may only be compared against measurements via
/// [`EmpiricalDiagnosticRatio`]. A conditional service comparison needs
/// an independent [`ServiceTimeBound`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CostInterval {
    /// Conservative lower estimate `E^-` (derived from optimistic upper empirical rate `R^+`).
    pub lo_ns: f64,
    /// Point estimate `E`.
    pub nominal_ns: f64,
    /// Pessimistic upper estimate `E^+` (derived from conservative lower empirical rate `R^-`).
    pub hi_ns: f64,
}

impl CostInterval {
    pub fn new(lo_ns: f64, nominal_ns: f64, hi_ns: f64) -> Result<Self, String> {
        if !lo_ns.is_finite() || !nominal_ns.is_finite() || !hi_ns.is_finite() {
            return Err("CostInterval bounds must be finite".to_string());
        }
        if lo_ns < 0.0 || lo_ns > nominal_ns || nominal_ns > hi_ns {
            return Err(format!(
                "CostInterval requires 0 <= lo ({lo_ns}) <= nominal ({nominal_ns}) <= hi ({hi_ns})"
            ));
        }
        Ok(Self {
            lo_ns,
            nominal_ns,
            hi_ns,
        })
    }

    pub const fn zero() -> Self {
        Self {
            lo_ns: 0.0,
            nominal_ns: 0.0,
            hi_ns: 0.0,
        }
    }

    /// Project a validated nanosecond [`SampledRate`] directly into a [`CostInterval`].
    pub fn from_sampled_ns(rate: SampledRate) -> Self {
        Self {
            lo_ns: rate.lo(),
            nominal_ns: rate.nominal(),
            hi_ns: rate.hi(),
        }
    }

    /// Derive empirical interval `[work / rate.hi, work / rate.nominal, work / rate.lo]` (R7.2).
    pub fn from_work_and_rate(work: f64, rate_per_ns: CalibratedRate) -> Result<Self, String> {
        if !work.is_finite() || work < 0.0 {
            return Err("CostInterval work must be finite and >= 0".to_string());
        }
        Self::new(
            work / rate_per_ns.hi,
            work / rate_per_ns.nominal,
            work / rate_per_ns.lo,
        )
    }

    /// Component-wise roofline maximum `max(self, other)`.
    pub fn max(self, other: Self) -> Self {
        Self {
            lo_ns: self.lo_ns.max(other.lo_ns),
            nominal_ns: self.nominal_ns.max(other.nominal_ns),
            hi_ns: self.hi_ns.max(other.hi_ns),
        }
    }

    /// Component-wise additive composition `self + other`.
    pub fn add(self, other: Self) -> Self {
        Self {
            lo_ns: self.lo_ns + other.lo_ns,
            nominal_ns: self.nominal_ns + other.nominal_ns,
            hi_ns: self.hi_ns + other.hi_ns,
        }
    }
}

/// Empirical diagnostic ratio `[U / E^+, U / E^-]` comparing measured execution
/// time against an empirical [`CostInterval`] (calibrated probe rate or chosen
/// schedule prediction).
///
/// Strictly for diagnosis and ranking — **never** a certified floor bound.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EmpiricalDiagnosticRatio {
    /// Optimistic diagnostic ratio `(U - delta_U) / E^+`.
    pub ratio_lo: f64,
    /// Point diagnostic ratio `U / E`.
    pub ratio_nominal: f64,
    /// Conservative diagnostic ratio `(U + delta_U) / E^-`.
    pub ratio_hi: f64,
    /// True iff `U + delta_U >= E^-` (diagnostic consistency with the empirical
    /// estimate only; does not establish architectural boundary integrity).
    pub consistent_with_estimate: bool,
}

impl EmpiricalDiagnosticRatio {
    /// Compute diagnostic ratio from measured untraced timing
    /// `measured_median_ns ± measured_delta_ns` and an empirical [`CostInterval`].
    pub fn compute(
        measured_median_ns: f64,
        measured_delta_ns: f64,
        estimate: CostInterval,
    ) -> Result<Self, String> {
        if !measured_median_ns.is_finite() || measured_median_ns <= 0.0 {
            return Err("measured_median_ns must be finite and > 0".to_string());
        }
        if !measured_delta_ns.is_finite()
            || measured_delta_ns < 0.0
            || measured_delta_ns >= measured_median_ns
        {
            return Err(
                "measured_delta_ns must be finite and in [0, measured_median_ns)".to_string(),
            );
        }
        if estimate.lo_ns <= 0.0 {
            return Err(
                "estimate.lo_ns must be > 0 to compute EmpiricalDiagnosticRatio".to_string(),
            );
        }
        let u_lo = measured_median_ns - measured_delta_ns;
        let u_hi = measured_median_ns + measured_delta_ns;
        Ok(Self {
            ratio_lo: u_lo / estimate.hi_ns,
            ratio_nominal: measured_median_ns / estimate.nominal_ns,
            ratio_hi: u_hi / estimate.lo_ns,
            consistent_with_estimate: u_hi >= estimate.lo_ns,
        })
    }
}

/// Typed denominator evidence for [`DeviceFloorReport`], making tag/payload
/// disagreement unrepresentable by construction.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub enum FloorDenominator {
    /// Conditional compulsory DRAM service time bound from an independent [`ServiceEnvelope`].
    ConditionalDram(ServiceTimeBound),
    /// Empirical `FloorLedger` estimate from `DevicePhysics::MeasuredCeilings`
    /// (strictly diagnostic — never a certified architectural floor bound).
    Empirical {
        l_bytes_ms: f64,
        l_compute_ms: f64,
        unpadded_max_ms: f64,
        /// Present when `DevicePhysics::submission_physics` yields a dispatch boundary
        /// strictly greater than `unpadded_max_ms`.
        launch_strengthened_ms: Option<f64>,
    },
    /// Neither an independent envelope nor calibrated `MeasuredCeilings` was available.
    Unavailable(String),
}

/// Typed measurement comparison payload for [`DeviceFloorReport`].
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub enum FloorObservation {
    /// No execution timing was supplied.
    None,
    /// Execution timing compared against the declared floor and/or empirical estimate.
    Compared {
        comparison: FloorComparison,
        /// Empirical diagnostic ratio `U / L_empirical` when calibrated `MeasuredCeilings`
        /// are present (never conflated with `ServiceRatio`).
        empirical_ratio: Option<EmpiricalDiagnosticRatio>,
    },
}

/// An unscoped timing sample and model size can inform a what-if estimate.
/// Only a problem with identified physical slices can establish compulsory
/// cold traffic. Its independent observation carries its own scope.
pub enum DeviceFloorInput<'a> {
    Estimate {
        dram_bytes: u64,
        measured_ns: Option<(f64, f64)>,
    },
    ColdDram {
        problem: &'a ProblemIdentity,
        operation: &'a str,
        envelope: Option<&'a ServiceEnvelope>,
        measurement: Option<&'a MeasuredExecutionTime>,
    },
}

/// Single-device demand report. The conditional term here bounds only
/// compulsory DRAM service. Independent compute bounds can be combined via
/// [`ServiceTimeBound::roofline_max`] for the same problem.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DeviceFloorReport {
    pub dram_bytes: u128,
    pub denominator: FloorDenominator,
    pub observation: FloorObservation,
}

impl DeviceFloorReport {
    /// Render a concise single-line column summary for CLI tables (`magnitude-inspect`),
    /// distinguishing a conditional service bound from an empirical estimate
    /// and explicitly naming the denominator (`max(bytes,ops)` vs `launch-strengthened`).
    pub fn format_compact(&self) -> String {
        let base = match &self.denominator {
            FloorDenominator::ConditionalDram(bound) => {
                let ms = bound.lower_bound_ns() / 1e6;
                format!("conditional[dram]={ms:.3}ms")
            }
            FloorDenominator::Empirical {
                unpadded_max_ms,
                launch_strengthened_ms: Some(launch_ms),
                ..
            } => {
                format!(
                    "empirical[launch-strengthened]={launch_ms:.3}ms(unpadded:{unpadded_max_ms:.3}ms)"
                )
            }
            FloorDenominator::Empirical {
                unpadded_max_ms,
                launch_strengthened_ms: None,
                ..
            } => {
                format!("empirical[max(bytes,ops)]={unpadded_max_ms:.3}ms")
            }
            FloorDenominator::Unavailable(_) => {
                "unavailable (no envelope or calibration)".to_owned()
            }
        };
        match &self.observation {
            FloorObservation::Compared {
                comparison: FloorComparison::Conditional(bounds),
                ..
            } => {
                format!(
                    "{base} U/L={:.2}x[{:.2}..{:.2}]",
                    bounds.ratio_nominal(),
                    bounds.ratio_lo(),
                    bounds.ratio_hi(),
                )
            }
            FloorObservation::Compared {
                comparison:
                    FloorComparison::UnknownGap {
                        reason: UnknownGapReason::MeasurementBelowBound,
                        ..
                    },
                ..
            } => {
                format!("{base} measurement below bound (arch:UnknownGap)")
            }
            FloorObservation::Compared {
                comparison: FloorComparison::UnknownGap { .. },
                empirical_ratio: Some(emp_ratio),
            } => {
                format!(
                    "{base} U/L_emp={:.2}x[{:.2}..{:.2}] (arch:UnknownGap)",
                    emp_ratio.ratio_nominal, emp_ratio.ratio_lo, emp_ratio.ratio_hi,
                )
            }
            FloorObservation::Compared {
                comparison: FloorComparison::UnknownGap { measured_ns, .. },
                empirical_ratio: None,
            } => {
                format!("{base} U={:.3}ms(arch:UnknownGap)", measured_ns * 1e-6)
            }
            FloorObservation::None => base,
        }
    }
}

/// Derive a report without guessing the operation, timing scope, or residency
/// from the list of available peaks. An estimate is always empirical.
pub fn device_floor_report(
    physics: &DevicePhysics,
    input: DeviceFloorInput<'_>,
    compute_work: &[seismic_measure::EngineWork],
) -> DeviceFloorReport {
    let device_spec = physics.spec();
    let executor = device_spec.default_executor_key();
    let (dram_bytes, measured_ns, conditional_dram, comparison) = match input {
        DeviceFloorInput::Estimate {
            dram_bytes,
            measured_ns,
        } => {
            let diagnostic = measured_ns.map(|(measured_ns, _)| FloorComparison::UnknownGap {
                measured_ns,
                reason: UnknownGapReason::UnprovenDemand,
            });
            (u128::from(dram_bytes), measured_ns, None, diagnostic)
        }
        DeviceFloorInput::ColdDram { problem, operation, envelope, measurement } => {
            let scope = problem.scope();
            let identity = executor.to_string();
            let scoped = if scope.device_identity() == identity {
                ServiceDemand::cold_dram(problem, operation)
            } else {
                Err(UnknownGapReason::DeviceIdentityMismatch {
                    floor_device: identity,
                    measured_device: scope.device_identity().to_owned(),
                })
            };
            // Calibration can still price this work when the finite-interval
            // premise is unknown. Both comparisons require a matched sample.
            let sample = measurement
                .filter(|m| scoped.is_ok() && check_scope_match(scope, m.scope()).is_ok())
                .map(|m| (m.median_ns(), m.delta_ns()));
            let bound = scoped.and_then(|work| {
                ServiceTimeBound::try_new(work, envelope.ok_or(UnknownGapReason::MissingEnvelope)?)
            });
            let comparison = measurement.map(|m| match &bound {
                Ok(bound) => ServiceRatio::compute(bound, m),
                Err(reason) => FloorComparison::UnknownGap {
                    measured_ns: m.median_ns(),
                    reason: reason.clone(),
                },
            });
            (problem.compulsory_dram_bytes(), sample, bound.ok(), comparison)
        }
    };
    let store = device_spec.default_store_key();
    let mut bytes_by_store = std::collections::BTreeMap::new();
    if let Ok(bytes @ 1..) = u64::try_from(dram_bytes) {
        bytes_by_store.insert(store, bytes);
    }

    let zero_gap = seismic_measure::ExecutionGap::from_components(0, 0.0, 0.0, 0.0, 0.0)
        .expect("zero ExecutionGap is always valid");
    let ledger_res = u64::try_from(dram_bytes)
        .map_err(|_| "DRAM demand exceeds the empirical ledger range".to_string())
        .and_then(|_| {
            seismic_measure::FloorLedger::compute(
                seismic_measure::FloorRung::Rung0ExactM1,
                physics,
                &executor,
                bytes_by_store,
                compute_work,
                0.0,
                zero_gap,
            )
            .map_err(|e| e.to_string())
        });

    // Matching `exec/floor.rs:1544`: launch-strengthened bound is
    // `max(unpadded_max, L_launch)` — never adding launch latency on top of
    // independent overlapped transfers.
    let launch_floor_ms = match physics.submission_physics(&executor) {
        Some(submission) => {
            let us = submission.dispatch_boundary_us.get().get();
            assert!(
                us.is_finite() && us >= 0.0,
                "calibrated SubmissionPhysics.dispatch_boundary_us must be finite and >= 0, got {us}"
            );
            (us > 0.0).then_some(us * 1e-3)
        }
        None => None,
    };

    let empirical_effective_ms = match &ledger_res {
        Ok(ledger) => Some(match launch_floor_ms {
            Some(launch) => ledger.l_floor_ms.max(launch),
            None => ledger.l_floor_ms,
        }),
        Err(_) => None,
    };

    let denominator = if let Some(bound) = conditional_dram {
        FloorDenominator::ConditionalDram(bound)
    } else {
        match ledger_res {
            Ok(ledger) => {
                let launch_strengthened_ms =
                    launch_floor_ms.filter(|&launch| launch > ledger.l_floor_ms);
                FloorDenominator::Empirical {
                    l_bytes_ms: ledger.l_bytes_ms,
                    l_compute_ms: ledger.l_compute_ms,
                    unpadded_max_ms: ledger.l_floor_ms,
                    launch_strengthened_ms,
                }
            }
            Err(reason) => FloorDenominator::Unavailable(reason),
        }
    };

    // Separate empirical diagnostic ratio when `MeasuredCeilings` are calibrated
    // (never conflated with `ServiceRatio`).
    let empirical_ratio = measured_ns.and_then(|(median_ns, delta_ns)| {
        let emp_ms = empirical_effective_ms?;
        let emp_ns = emp_ms * 1e6;
        let interval = CostInterval::new(emp_ns, emp_ns, emp_ns).ok()?;
        EmpiricalDiagnosticRatio::compute(median_ns, delta_ns, interval).ok()
    });

    let observation = match comparison {
        Some(comparison) => FloorObservation::Compared {
            comparison,
            empirical_ratio,
        },
        None => FloorObservation::None,
    };

    DeviceFloorReport {
        dram_bytes,
        denominator,
        observation,
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::*;
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixScaleSupport, StorageCapabilities, SubgroupOps,
    };
    use seismic_operand::{
        DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, HostNode, MemoryLevelSpec,
        OnChipHierarchySpec, PhysicalIdentity, PhysicalService, SharedPoolSpec,
    };

    fn test_bf16_atom() -> MatrixAtomSpec {
        MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::BF16,
            b: MatrixElem::BF16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        }
    }

    fn make_test_device_physics(
        num_sms: u32,
        max_smem_per_cta: u32,
        max_smem_per_sm: u32,
        stream_bw_gb_s: f64,
        l2_bw_gb_s: f64,
        l2_bytes: u64,
        vec_fp32_tflops: f64,
        tc_tflops: f64,
        mem_latency_ns: f64,
    ) -> DevicePhysics {
        let mut memory_levels = Vec::new();
        if max_smem_per_cta > 0 {
            memory_levels.push(MemoryLevelSpec {
                role: MemoryLevelRole::Workgroup,
                level_name: "smem".to_string(),
                backing: MemoryBackingKind::Dedicated,
                capacity_bytes: Some(u64::from(max_smem_per_sm)),
                shared_pool_id: None,
            });
        }
        memory_levels.push(MemoryLevelSpec {
            role: MemoryLevelRole::L2,
            level_name: "l2".to_string(),
            backing: MemoryBackingKind::Dedicated,
            capacity_bytes: Some(l2_bytes),
            shared_pool_id: None,
        });
        memory_levels.push(MemoryLevelSpec {
            role: MemoryLevelRole::Dram,
            level_name: "dram".to_string(),
            backing: MemoryBackingKind::Dedicated,
            capacity_bytes: None,
            shared_pool_id: None,
        });
        let spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x50; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![test_bf16_atom()],
                packed_dots: Vec::new(),
                storage: StorageCapabilities {
                    workgroup_16bit: true,
                    native_shared_load_width_bytes: 16,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(
                    seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 24,
                        max_warps_per_sm: 48,
                        max_regs_per_thread: 255,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 8,
                    },
                ),
                max_smem_bytes_per_cta: max_smem_per_cta,
                max_static_smem_bytes_per_cta: max_smem_per_cta.min(48 * 1024),
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [i32::MAX as u32, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec {
                memory_levels,
                shared_pools: Vec::new(),
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..num_sms).collect(),
            },
        )
        .unwrap();
        let mut physics = DevicePhysics::test_fixture(&spec, |service| match service {
            PhysicalService::DramRead => Ok(stream_bw_gb_s),
            PhysicalService::L2Read => Ok(l2_bw_gb_s),
            PhysicalService::WorkgroupMemory => Ok(l2_bw_gb_s * 2.0),
            PhysicalService::WorkgroupBarrier | PhysicalService::SubgroupBarrier => Ok(15.0),
            PhysicalService::Launch => Ok(2000.0),
            PhysicalService::VectorF32 => Ok(vec_fp32_tflops * 1e3),
            PhysicalService::Matrix(_) => Ok(tc_tflops * 1e3),
            _ => Ok(1000.0),
        })
        .unwrap();
        let tier = {
            use seismic_measure::{Gauge, Measure, MemoryHierarchyProbe, Pending, Stop, Work};
            struct FixedPending(f64);
            impl Pending<std::convert::Infallible> for FixedPending {
                fn seconds(&self) -> Result<f64, std::convert::Infallible> {
                    Ok(self.0)
                }
                fn wait(&self) -> Result<(), std::convert::Infallible> {
                    Ok(())
                }
            }
            struct FixedWork(f64);
            impl Gauge<std::convert::Infallible> for FixedWork {
                fn submit(
                    &self,
                    passes: usize,
                ) -> Result<Box<dyn Pending<std::convert::Infallible>>, std::convert::Infallible>
                {
                    Ok(Box::new(FixedPending(self.0 * passes as f64)))
                }
            }
            impl Work for FixedWork {
                type Error = std::convert::Infallible;
                type Pending = FixedPending;
                type Clock = ();
                fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
                    Ok(FixedPending(self.0 * passes as f64))
                }
                fn calls_per_pass(&self) -> usize {
                    1
                }
                fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
                    Work::submit(self, passes)
                }
                fn cold_calls_per_pass(&self) -> usize {
                    1
                }
                fn clock(&self) -> Option<Self::Clock> {
                    None
                }
                fn gauge(&self) -> Result<Box<dyn Gauge<Self::Error>>, Self::Error> {
                    Ok(Box::new(FixedWork(self.0)))
                }
            }
            let how = Measure {
                stop: Stop::Count(std::num::NonZeroUsize::new(1).unwrap()),
                min_sample_seconds: 1e-12,
            };
            let probe = MemoryHierarchyProbe::default();
            let stream_bytes = 1u64 << 30;
            let stream = probe
                .measure_streaming_point(
                    stream_bytes,
                    stream_bytes,
                    FixedWork(stream_bytes as f64 / (stream_bw_gb_s * 1e9)),
                    &how,
                    None,
                )
                .unwrap();
            let chase = probe
                .measure_pointer_chase_point(
                    stream_bytes,
                    1,
                    FixedWork(mem_latency_ns * 1e-9),
                    &how,
                    None,
                )
                .unwrap();
            probe.reduce(&[stream], &[chase], None).unwrap()
        };
        let store_key = spec.default_store_key();
        physics.record_memory_tier_physics(store_key, tier).unwrap();
        physics
    }

    #[test]
    fn derive_pipeline_overlap_plan_rtx5090_tma_derives_3_to_5_stages() {
        let rtx5090_physics = make_test_device_physics(
            170,
            99 * 1024,
            100 * 1024,
            1792.0,
            10000.0,
            96 * 1024 * 1024,
            104.8,
            1676.0,
            350.0,
        );

        // 128x128x128 NVFP4 TMA -> 3 stages
        let p_128x128 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 128,
                tile_n: 128,
                tile_k: 128,
                tile_global_bytes: 18432,
                stage_smem_bytes: 18448,
                fixed_smem_bytes: 128,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::HardwareAsync {
                    warp_specialized: true,
                },
            },
            &rtx5090_physics,
        )
        .unwrap();
        assert_eq!(p_128x128.stage_count, 3);
        assert!(!p_128x128.register_buffered_copy);

        // 128x64x128 NVFP4 TMA -> 4 stages
        let p_128x64 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 128,
                tile_n: 64,
                tile_k: 128,
                tile_global_bytes: 13824,
                stage_smem_bytes: 13840,
                fixed_smem_bytes: 128,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::HardwareAsync {
                    warp_specialized: true,
                },
            },
            &rtx5090_physics,
        )
        .unwrap();
        assert_eq!(p_128x64.stage_count, 4);

        // 64x64x128 NVFP4 TMA -> 5 stages
        let p_64x64 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 64,
                tile_n: 64,
                tile_k: 128,
                tile_global_bytes: 9216,
                stage_smem_bytes: 9232,
                fixed_smem_bytes: 128,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::HardwareAsync {
                    warp_specialized: true,
                },
            },
            &rtx5090_physics,
        )
        .unwrap();
        assert_eq!(p_64x64.stage_count, 5);

        // SyncSmem (SwarToSmem / RDNA3 / Metal 3.2): 2 stages when 2 stages + epilogue fit,
        // 1 stage when only 1 fits, and register_buffered_copy enabled when eligible.
        let rdna3_physics = make_test_device_physics(
            170,
            32 * 1024,
            64 * 1024,
            1792.0,
            10000.0,
            96 * 1024 * 1024,
            104.8,
            1676.0,
            350.0,
        );
        let p_sync_2 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                tile_global_bytes: 8192,
                stage_smem_bytes: 9216,
                fixed_smem_bytes: 8192,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::SyncSmem {
                    register_buffer_eligible: true,
                },
            },
            &rdna3_physics,
        )
        .unwrap();
        assert_eq!(p_sync_2.stage_count, 2);
        assert!(p_sync_2.register_buffered_copy);

        let p_sync_1 = derive_pipeline_overlap_plan(
            PipelineOverlapQuery {
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                tile_global_bytes: 8192,
                stage_smem_bytes: 14 * 1024,
                fixed_smem_bytes: 12 * 1024,
                ctas_per_sm_target: 1,
                mode: PipelineStageMode::SyncSmem {
                    register_buffer_eligible: true,
                },
            },
            &rdna3_physics,
        )
        .unwrap();
        assert_eq!(p_sync_1.stage_count, 1);
        assert!(!p_sync_1.register_buffered_copy);
    }

    #[test]
    fn resource_graph_from_physics_preserves_service_identity_and_operational_mode() {
        use seismic_operand::MemoryLevelRole::*;
        let base = make_test_device_physics(
            82, 49152, 102400, 936., 2800., 6291456, 35.6, 142., 120.,
        );
        let spec = base.spec().as_ref().clone();
        let mut hierarchy = spec.hierarchy().clone();
        hierarchy.memory_levels.reverse();
        hierarchy.memory_levels[0].capacity_bytes = Some(16 << 30);

        let build_attributed = |h| {
            let s = spec.clone().with_hierarchy(h).unwrap();
            let p = DevicePhysics::test_fixture(&s, |svc| match svc {
                PhysicalService::DramRead => Ok(936.),
                PhysicalService::L2Read => Ok(2800.),
                _ => Ok(1000.),
            })
            .unwrap();
            ResourceGraph::try_from_physics(&p)
        };
        let graph = build_attributed(hierarchy.clone()).unwrap();
        assert!(graph.l1_level().is_none());
        assert_eq!(graph.dram_level().read_bw_gb_s(), Ok(936.));
        assert_eq!(graph.l2_rate_and_capacity().unwrap().0, 2800.);

        // Attributed discrete L2 with unreported or zero capacity must fail closed (zero `0` coercion).
        let mut missing_l2_cap = hierarchy.clone();
        missing_l2_cap.memory_levels[1].capacity_bytes = None;
        assert!(
            build_attributed(missing_l2_cap.clone()).is_err(),
            "MemoryPhysics::Attributed discrete L2 with capacity_bytes = None must fail closed"
        );
        let mut zero_l2_cap = hierarchy.clone();
        zero_l2_cap.memory_levels[1].capacity_bytes = Some(0);
        assert!(
            build_attributed(zero_l2_cap).is_err(),
            "MemoryPhysics::Attributed discrete L2 with capacity_bytes = Some(0) must fail closed"
        );

        // Operational memory physics (no attributed L2 rate) preserves discrete L2 as OperationalCurve
        // even when L2 capacity is unreported.
        let s_op = spec.clone().with_hierarchy(missing_l2_cap).unwrap();
        let reads = [16u64, 32]
            .map(|bytes| {
                seismic_operand::ReadObservation::new(
                    seismic_operand::PrimedGridRead {
                        bytes,
                        grid_ctas: 1,
                        block_threads: 32,
                        subgroup_width: 32,
                    },
                    [936.; 5],
                )
                .unwrap()
            })
            .into();
        let p_op = s_op
            .calibrate_operational(reads, |_| Ok(1000.))
            .unwrap();
        let unpriced = ResourceGraph::from_physics(&p_op);
        assert!(unpriced.l2_rate_and_capacity().is_err());
        assert!(unpriced.has_distinct_l2());

        hierarchy.memory_levels.retain(|level| level.role != L2);
        hierarchy.memory_levels[0].role = UnifiedL2Dram;
        let unified = build_attributed(hierarchy).unwrap();
        assert!(!unified.has_distinct_l2());
        assert_eq!(unified.hierarchy.levels().len(), 2);
    }

    #[test]
    fn resource_graph_from_physics_is_rename_invariant_and_valid() {
        let make_physics =
            |wg_name: &str, backing: MemoryBackingKind, pool_id: Option<u16>, union_tax: f64| {
                let spec = DeviceSpec::try_new(
                    PhysicalIdentity::Uuid([0x11; 16]),
                    DeviceCapabilities {
                        subgroup: SubgroupContract::RequestableSet {
                            sizes: vec![32, 64],
                            require_full_subgroups: true,
                        },
                        subgroup_ops: SubgroupOps::FULL,
                        matrix_atoms: Vec::new(),
                        packed_dots: Vec::new(),
                        storage: StorageCapabilities::default(),
                        float_controls: Default::default(),
                        execution_mode_edges: Vec::new(),
                    },
                    HardExecutionLimits {
                        max_threads_per_cta: 1024,
                        max_subgroups_per_cta: None,
                        max_local_size: [1024, 1024, 64],
                        residency: seismic_operand::ResidencyLimits::Reported(
                            seismic_operand::ReportedResidency {
                                max_ctas_per_sm: 16,
                                max_warps_per_sm: 32,
                                max_regs_per_thread: 255,
                                max_regs_per_sm: 65_536,
                                reg_alloc_granularity: 8,
                            },
                        ),
                        max_smem_bytes_per_cta: 65 * 1024,
                        max_static_smem_bytes_per_cta: 48 * 1024,
                        reserved_smem_bytes_per_cta: 1024,
                        max_param_bytes: 4096,
                        max_grid_dim: [65535, 65535, 65535],
                        min_buffer_alignment_bytes: 256,
                        supports_in_dispatch_host_poll: true,
                    },
                    DialectVersionFloor::VulkanSpirv {
                        api_major: 1,
                        api_minor: 3,
                        spirv_major: 1,
                        spirv_minor: 6,
                    },
                    OnChipHierarchySpec {
                        memory_levels: vec![
                            MemoryLevelSpec {
                                role: MemoryLevelRole::Workgroup,
                                level_name: wg_name.to_string(),
                                backing,
                                capacity_bytes: Some(64 * 1024),
                                shared_pool_id: pool_id,
                            },
                            MemoryLevelSpec {
                                role: MemoryLevelRole::L2,
                                level_name: "l2".to_string(),
                                backing: MemoryBackingKind::CacheBacked,
                                capacity_bytes: Some(4 * 1024 * 1024),
                                shared_pool_id: None,
                            },
                        ],
                        shared_pools: if let Some(id) = pool_id {
                            vec![SharedPoolSpec {
                                id,
                                total_bytes: 256 * 1024,
                                register_union_tax: union_tax,
                            }]
                        } else {
                            Vec::new()
                        },
                        host_numa_node: HostNode::Node(0),
                        execution_domain_ids: vec![0, 1, 2, 3],
                    },
                )
                .unwrap();
                DevicePhysics::test_fixture(&spec, |service| match service {
                    PhysicalService::DramRead => Ok(800.0),
                    PhysicalService::WorkgroupMemory => Ok(10000.0),
                    PhysicalService::WorkgroupBarrier => Ok(22.0),
                    PhysicalService::Launch => Ok(2500.0),
                    _ => Ok(1000.0),
                })
                .unwrap()
            };

        let phys_a = make_physics("smem", MemoryBackingKind::SharedCapacity, Some(3), 0.25);
        let phys_b = make_physics(
            "renamed_tier_xyz",
            MemoryBackingKind::SharedCapacity,
            Some(3),
            0.25,
        );
        let g_a = ResourceGraph::from_physics(&phys_a);
        let g_b = ResourceGraph::from_physics(&phys_b);
        g_a.validate().unwrap();
        g_b.validate().unwrap();
        assert_eq!(
            g_a.workgroup_backing(),
            Some(MemoryBacking::SharedCapacity { shared_pool_id: 3 })
        );
        assert_eq!(g_a.workgroup_backing(), g_b.workgroup_backing());
        assert!(g_a.has_register_union_tax());
        assert_eq!(
            g_a.barrier_latency_ns().unwrap().to_bits(),
            g_b.barrier_latency_ns().unwrap().to_bits()
        );
        assert_eq!(
            g_a.dram_level().read_bw_gb_s().unwrap().to_bits(),
            g_b.dram_level().read_bw_gb_s().unwrap().to_bits()
        );

        // Opaque backing forbids bank geometry and still validates cleanly.
        let opaque_phys = make_physics("opaque_wg", MemoryBackingKind::Opaque, None, 0.0);
        let g_opaque = ResourceGraph::from_physics(&opaque_phys);
        g_opaque.validate().unwrap();
        assert_eq!(g_opaque.workgroup_backing(), Some(MemoryBacking::Opaque));
        assert!(!g_opaque.workgroup_level().unwrap().supports_exact_bank_analysis());

        // Hybrid and CacheBacked backings validate cleanly.
        for backing in [MemoryBackingKind::CacheBacked, MemoryBackingKind::Hybrid] {
            let p = make_physics("tier", backing, None, 0.0);
            let g = ResourceGraph::from_physics(&p);
            g.validate().unwrap();
        }

        assert_eq!(device_avail_smem_per_cta(phys_a.spec()), 64 * 1024);
        assert_eq!(
            phys_a.spec().capabilities().subgroup.width_bounds(),
            Some([32, 64])
        );
        assert_eq!(
            phys_a.spec().capabilities().subgroup.preferred_fixed_width(),
            Some(32)
        );
    }

    #[test]
    fn device_max_regs_per_sm_ignores_non_register_pools_and_is_order_invariant() {
        let make_spec = |pools: Vec<SharedPoolSpec>, wg_pool_id: Option<u16>| {
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0x77; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: Vec::new(),
                    packed_dots: Vec::new(),
                    storage: StorageCapabilities::default(),
                    float_controls: Default::default(),
                    execution_mode_edges: Vec::new(),
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(
                        seismic_operand::ReportedResidency {
                            max_ctas_per_sm: 16,
                            max_warps_per_sm: 48,
                            max_regs_per_thread: 255,
                            max_regs_per_sm: 65_536,
                            reg_alloc_granularity: 8,
                        },
                    ),
                    max_smem_bytes_per_cta: 64 * 1024,
                    max_static_smem_bytes_per_cta: 64 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: true,
                    max_subgroups_per_cta: None,
                },
                DialectVersionFloor::CudaPtx {
                    sm_arch: 86,
                    ptx_major: 8,
                    ptx_minor: 0,
                },
                OnChipHierarchySpec {
                    memory_levels: vec![MemoryLevelSpec {
                        role: MemoryLevelRole::Workgroup,
                        level_name: "smem".to_string(),
                        backing: if wg_pool_id.is_some() {
                            MemoryBackingKind::SharedCapacity
                        } else {
                            MemoryBackingKind::Dedicated
                        },
                        capacity_bytes: Some(64 * 1024),
                        shared_pool_id: wg_pool_id,
                    }],
                    shared_pools: pools,
                    host_numa_node: HostNode::Node(0),
                    execution_domain_ids: vec![0, 1, 2, 3],
                },
            )
            .unwrap()
        };

        let cache_only_pool = SharedPoolSpec {
            id: 0,
            total_bytes: 128 * 1024,
            register_union_tax: 0.0,
        };
        let spec_cache_only = make_spec(vec![cache_only_pool], Some(0));
        let mut duplicate = spec_cache_only.hierarchy().clone();
        duplicate.shared_pools.push(cache_only_pool);
        assert!(spec_cache_only.clone().with_hierarchy(duplicate).is_err());
        let mut empty = spec_cache_only.hierarchy().clone();
        empty.shared_pools[0].total_bytes = 0;
        assert!(spec_cache_only.clone().with_hierarchy(empty).is_err());
        let phys_cache_only = DevicePhysics::test_fixture(&spec_cache_only, |_| Ok(1.0)).unwrap();
        let graph_cache_only = ResourceGraph::from_physics(&phys_cache_only);
        graph_cache_only.validate().unwrap();
        assert!(graph_cache_only.register_file_pool().is_none());
        assert!(graph_cache_only.workgroup_register_union_pool().is_none());
        assert_eq!(
            device_max_regs_per_sm(&spec_cache_only, &graph_cache_only),
            RegisterResidency::Explicit {
                max_regs_per_sm: 65_536
            }
        );
        assert_eq!(
            device_max_regs_per_sm_for_spec(&spec_cache_only),
            RegisterResidency::Explicit {
                max_regs_per_sm: 65_536
            }
        );

        let rf_union_pool = SharedPoolSpec {
            id: 1,
            total_bytes: 192 * 1024,
            register_union_tax: 1.0,
        };
        let spec_a = make_spec(vec![cache_only_pool, rf_union_pool], Some(1));
        let spec_b = make_spec(vec![rf_union_pool, cache_only_pool], Some(1));
        let graph_a =
            ResourceGraph::from_physics(&DevicePhysics::test_fixture(&spec_a, |_| Ok(1.0)).unwrap());
        let graph_b =
            ResourceGraph::from_physics(&DevicePhysics::test_fixture(&spec_b, |_| Ok(1.0)).unwrap());
        let expected_rf_regs = 192 * 1024 / 4;
        assert_eq!(
            device_max_regs_per_sm(&spec_a, &graph_a),
            RegisterResidency::Explicit {
                max_regs_per_sm: expected_rf_regs
            }
        );
        assert_eq!(
            device_max_regs_per_sm(&spec_b, &graph_b),
            RegisterResidency::Explicit {
                max_regs_per_sm: expected_rf_regs
            }
        );
        assert_eq!(
            device_max_regs_per_sm_for_spec(&spec_a),
            RegisterResidency::Explicit {
                max_regs_per_sm: expected_rf_regs
            }
        );
    }

    #[test]
    fn device_floor_report_requires_independent_problem_and_matched_evidence() {
        use seismic_measure::{
            MemoryHierarchyProbe, PipeKind, PipeThroughputProbe, SubmissionQuantumProbe,
        };
        use seismic_operand::{
            DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, HostNode,
            OnChipHierarchySpec, PhysicalIdentity, StorageCapabilities, SubgroupOps,
        };

        let make_physics = || {
            let spec = DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0x55; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: Vec::new(),
                    packed_dots: Vec::new(),
                    storage: StorageCapabilities::default(),
                    float_controls: Default::default(),
                    execution_mode_edges: Vec::new(),
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(
                        seismic_operand::ReportedResidency {
                            max_ctas_per_sm: 16,
                            max_warps_per_sm: 48,
                            max_regs_per_thread: 255,
                            max_regs_per_sm: 65_536,
                            reg_alloc_granularity: 8,
                        },
                    ),
                    max_smem_bytes_per_cta: 101_376,
                    max_static_smem_bytes_per_cta: 101_376,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65_535, 65_535, 65_535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: true,
                    max_subgroups_per_cta: None,
                },
                DialectVersionFloor::CudaPtx {
                    sm_arch: 120,
                    ptx_major: 8,
                    ptx_minor: 7,
                },
                OnChipHierarchySpec {
                    memory_levels: Vec::new(),
                    shared_pools: Vec::new(),
                    host_numa_node: HostNode::Node(0),
                    execution_domain_ids: vec![0],
                },
            )
            .unwrap();
            DevicePhysics::test_fixture(&spec, |_| Ok(1000.0)).unwrap()
        };

        use seismic_measure::floor::{
            PhysicalTensorSlice, ResidencyScope, Service, ServiceWindow, TimingBoundary,
        };
        let compulsory_bytes = 2_000_000_000u64; // 2 GB

        // 1. Cold DevicePhysics without ceiling tables fails closed: Unavailable.
        let cold = make_physics();
        let input = [PhysicalTensorSlice::from_elements(3, 0, compulsory_bytes, 1).unwrap()];
        let problem = ProblemIdentity::for_streaming(
            &input,
            &[],
            false,
            cold.spec().default_executor_key().to_string(),
            "dense",
            ResidencyScope::ColdDram,
            TimingBoundary::DeviceBusy,
            1,
            ServiceWindow {
                initial_state: "idle, empty queues",
                completion: "all declared outputs visible",
            },
        )
        .unwrap();
        let report =
            |physics: &DevicePhysics, envelope: Option<&ServiceEnvelope>, time: Option<(f64, f64)>| {
                let measured = time.map(|(ns, delta)| {
                    MeasuredExecutionTime::try_new(ns, delta, problem.scope().clone()).unwrap()
                });
                device_floor_report(
                    physics,
                    DeviceFloorInput::ColdDram {
                        problem: &problem,
                        operation: "dram_stream",
                        envelope,
                        measurement: measured.as_ref(),
                    },
                    &[],
                )
            };
        let cold_report = report(&cold, None, Some((2_500_000.0, 50_000.0)));
        assert!(matches!(
            cold_report.denominator,
            FloorDenominator::Unavailable(_)
        ));
        assert!(matches!(
            cold_report.observation,
            FloorObservation::Compared {
                comparison: FloorComparison::UnknownGap {
                    reason: UnknownGapReason::MissingEnvelope,
                    ..
                },
                empirical_ratio: None,
            }
        ));
        assert!(cold_report
            .format_compact()
            .contains("unavailable (no envelope or calibration)"));

        // 2. Empirical calibration without an envelope:
        //    MUST label as `empirical[max(bytes,ops)]` and keep `comparison == UnknownGap`!
        let mut calibrated = make_physics();
        let exec_key = calibrated.spec().default_executor_key();
        let store_key = calibrated.spec().default_store_key();
        let tier = MemoryHierarchyProbe::from_measured_peak_and_sustained(
            1000.0,
            900.0,
            None,
            None,
            "test-probe",
        )
        .unwrap();
        calibrated
            .record_memory_tier_physics(store_key, tier)
            .unwrap();
        let pipe_map = PipeThroughputProbe::from_measured_rates(
            &[(PipeKind::ScalarF32Fma, 100_000.0)],
            None,
            "test-probe",
        )
        .unwrap();
        calibrated.record_pipe_rates(exec_key.clone(), pipe_map);

        let emp_report = report(&calibrated, None, Some((2_400_000.0, 100_000.0)));
        match &emp_report.denominator {
            FloorDenominator::Empirical {
                unpadded_max_ms,
                launch_strengthened_ms: None,
                ..
            } => assert!((*unpadded_max_ms - 2.0).abs() < 1e-6),
            other => panic!("expected unpadded empirical denominator, got {other:?}"),
        }
        match &emp_report.observation {
            FloorObservation::Compared {
                comparison:
                    FloorComparison::UnknownGap {
                        reason: UnknownGapReason::MissingEnvelope,
                        ..
                    },
                empirical_ratio: Some(emp_ratio),
            } => {
                assert!((emp_ratio.ratio_nominal - 1.20).abs() < 1e-6);
            }
            other => panic!("expected UnknownGap with empirical_ratio, got {other:?}"),
        }
        assert!(emp_report
            .format_compact()
            .contains("empirical[max(bytes,ops)]=2.000ms"));
        assert!(emp_report.format_compact().contains("U/L_emp=1.20x"));
        assert!(emp_report.format_compact().contains("arch:UnknownGap"));

        // 3. Launch-strengthened empirical denominator (when L_launch > max(L_bytes, L_ops, L_io)).
        let sub = SubmissionQuantumProbe::from_measured_timings(
            5_000.0, // 5.0 ms dispatch boundary > 2.0 ms unpadded
            5_000.0,
            None,
            "test-probe",
        )
        .unwrap();
        calibrated.record_submission_physics(exec_key, sub);
        let launch_report = report(&calibrated, None, None);
        match &launch_report.denominator {
            FloorDenominator::Empirical {
                launch_strengthened_ms: Some(ms),
                ..
            } => assert!((*ms - 5.0).abs() < 1e-6),
            other => panic!("expected launch-strengthened empirical denominator, got {other:?}"),
        }
        assert!(launch_report
            .format_compact()
            .contains("empirical[launch-strengthened]=5.000ms(unpadded:2.000ms)"));

        // 4. Every prefix moves at most 2000 bytes per ns from a cold start.
        let envelope = ServiceEnvelope::every_prefix(
            &problem,
            Service::ColdDramBytes,
            "dram_stream",
            2000,
            1,
            "cold fluid port, no initial credits",
        )
        .unwrap();
        let arch_report = report(&cold, Some(&envelope), Some((1_200_000.0, 50_000.0)));
        match &arch_report.denominator {
            FloorDenominator::ConditionalDram(bound) => {
                assert!((bound.lower_bound_ns() / 1e6 - 1.0).abs() < 1e-6);
            }
            other => panic!("expected ConditionalDram, got {other:?}"),
        }
        let FloorObservation::Compared { comparison, .. } = &arch_report.observation else {
            panic!("expected Compared observation");
        };
        let arch_bounds = comparison
            .conditional()
            .expect("matching evidence must produce a conditional service ratio");
        assert!(arch_bounds.within_service_margin(0.25));
        assert!((arch_bounds.ratio_nominal() - 1.20).abs() < 1e-6);
        assert!(arch_report
            .format_compact()
            .contains("conditional[dram]=1.000ms U/L=1.20x[1.15..1.25]"));

        // 5. Architectural boundary integrity violation: U + delta_U < L_arch.
        let viol_report = report(&cold, Some(&envelope), Some((800_000.0, 50_000.0)));
        assert!(matches!(
            viol_report.observation,
            FloorObservation::Compared {
                comparison: FloorComparison::UnknownGap {
                    reason: UnknownGapReason::MeasurementBelowBound,
                    ..
                },
                ..
            }
        ));
        assert!(viol_report
            .format_compact()
            .contains("measurement below bound"));

        let estimate = device_floor_report(
            &cold,
            DeviceFloorInput::Estimate {
                dram_bytes: compulsory_bytes,
                measured_ns: Some((1_200_000.0, 50_000.0)),
            },
            &[],
        );
        assert!(!matches!(
            estimate.denominator,
            FloorDenominator::ConditionalDram(_)
        ));
        assert!(matches!(
            estimate.observation,
            FloorObservation::Compared {
                comparison: FloorComparison::UnknownGap {
                    reason: UnknownGapReason::UnprovenDemand,
                    ..
                },
                ..
            }
        ));

        let wrong_op = ServiceEnvelope::every_prefix(
            &problem,
            Service::ColdDramBytes,
            "unrelated",
            10,
            1,
            "cold fluid port, no initial credits",
        )
        .unwrap();
        let mismatch = report(&cold, Some(&wrong_op), Some((1_200_000.0, 50_000.0)));
        assert!(!matches!(
            mismatch.denominator,
            FloorDenominator::ConditionalDram(_)
        ));
        assert!(matches!(
            mismatch.observation,
            FloorObservation::Compared {
                comparison: FloorComparison::UnknownGap {
                    reason: UnknownGapReason::OperationMismatch { .. },
                    ..
                },
                ..
            }
        ));

        let other = MeasuredExecutionTime::try_new(
            1_200_000.0,
            50_000.0,
            problem.scope().with_precision_tag("different").unwrap(),
        )
        .unwrap();
        let mismatch = device_floor_report(
            &cold,
            DeviceFloorInput::ColdDram {
                problem: &problem,
                operation: "dram_stream",
                envelope: Some(&envelope),
                measurement: Some(&other),
            },
            &[],
        );
        assert!(matches!(
            mismatch.observation,
            FloorObservation::Compared {
                comparison: FloorComparison::UnknownGap {
                    reason: UnknownGapReason::PrecisionMismatch { .. },
                    ..
                },
                empirical_ratio: None,
            }
        ));
    }
}
