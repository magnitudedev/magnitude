//! Cached `SimtBuilder`-emitted hardware micro-probe suite (`HardwareProfile`).
//!
//! Measures real device bandwidth, L2/SLC bandwidth, FP32 vector throughput,
//! legal opened matrix/MMA throughput, launch overhead, and memory round-trip
//! latency once per `(Identity, HARDWARE_PROBE_REV)` in `ArtifactStore`.
//!
//! Invariants (DD 63 / DD 87 / Astra `mr278n #2`):
//! - Opened, probe-qualified features govern **legal ISA** (`device_spec.capabilities().matrix_atoms`);
//!   empirical measured rates **only rank** legal schedules.
//! - Measured values are canonicalized to 3 significant figures (`round_sig3`)
//!   before persistence so `CompileCacheKey` never churns on thermal jitter.
//! - Read-only callers (`stored_hardware_profile`) never open a device and return
//!   `None` when calibration is absent (never guessed positive rates).

use std::sync::Arc;

use seismic_codegen::msl::MslEmitter;
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_codegen::{DirectLaunchAbi, KernelMeta, MmaOperand, PdlPolicy, SimtBuilder, SimtCmp};
use seismic_lang::device::DeviceProperties;
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::{ArtifactKey, ArtifactStore, ProgramEntry, ProgramSource};
use seismic_operand::recipe::{MatrixAtomSpec, MatrixElem};
use seismic_operand::{
    CalibrationFailure, DevicePhysics, DeviceSpec, DialectVersionFloor, LaunchRate, SampledRate,
};
use seismic_topology::{CacheSize, Contract, Executor, Identity, PhysicalDevice};

use crate::backends::{DevicePrograms, OpenedKind};
use crate::memory::DeviceStores;
use crate::storage::Allocation;

#[cfg(feature = "machine-line")]
pub mod line;
mod matrix;
pub mod protocol;
mod traversal;
pub use matrix::MatrixMeasurements;
pub use traversal::TraversalTrial;
#[cfg(test)]
mod qualification;
mod services;
mod stream;
pub use cpu::sum_stream_words;
pub use stream::{
    StreamMeasurement, UnresolvedCliff, WorkingSetResponse, unresolved_cliff_at, unresolved_cliffs,
};

/// Revision of the micro-probe suite. Bump whenever probe kernels or formulas change.
/// Rev 32: drop legacy `exp2_ops_per_ns` / `pointer_chase_ns` / `L2Capacity`,
/// add explicit `StoredDevicePhysics` / `CalibratedPhysics` calibration states
/// with `CalibrationApplicability` and `CalibrationMiss`, enforce sustained GPU
/// DVFS warmup (`>= 20 ms`, `>= 4` dispatches) and Vulkan timestamp wrap guard
/// `< 2^(validBits-1) * period`.
pub const HARDWARE_PROBE_REV: u32 = 32;

/// Runtime-seeded non-constant FMA chain multiplier (`-(1 - 2^-14)`).
/// Oscillates sign every step so `fma(x, a, c)` never rounds to a fixed point
/// (unlike `fma(1.0, 0.999999, 0.000001) == 1.0`), never overflows, and never
/// underflows to zero across tens of thousands of iterations.
pub const PROBE_FMA_SEED_A: f32 = -0.999_938_96;
/// Runtime-seeded non-constant FMA chain addend (`2^-13`).
pub const PROBE_FMA_SEED_C: f32 = 0.000_122_070_31;
/// Runtime-seeded non-constant FMA chain initial state.
pub const PROBE_FMA_SEED_X0: f32 = 0.75;

/// Fill `words` with non-cancelling seeded non-zero `u32` values (Weyl sequence
/// with forced odd bit) and return their wrapping sum checksum.
///
/// Unlike all-zero or repeating XOR patterns, wrapping sum over distinct odd
/// words cannot cancel to zero or be elided as dead loads.
pub fn fill_non_cancelling_stream_words(words: &mut [u32], seed: u32) -> u32 {
    let mut checksum = 0u32;
    for (idx, slot) in words.iter_mut().enumerate() {
        let w = stream_word(seed, idx as u32);
        *slot = w;
        checksum = checksum.wrapping_add(w);
    }
    checksum
}

/// Build a randomized single-cycle permutation of `0..nodes` using Sattolo's
/// algorithm driven by a deterministic SplitMix64 PRNG.
///
/// Guarantees every index `0..nodes` is visited exactly once in a single cycle
/// of length `nodes`, defeating hardware stride prefetchers.
pub fn build_single_cycle_permutation(nodes: usize, seed: u64) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..nodes).collect();
    cycle_swaps(nodes, seed, |i, j| perm.swap(i, j));
    perm
}

/// Apply the same cycle directly to strided payloads without a second array.
fn cycle_swaps(nodes: usize, seed: u64, mut swap: impl FnMut(usize, usize)) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..nodes).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % i;
        swap(i, j);
    }
}

/// Fit two strictly ordered workloads with a resolved positive time
/// difference. Report the signed intercept for diagnostics only.
pub fn estimate_two_point_slope_intercept(
    n_lo: f64,
    t_lo: f64,
    n_hi: f64,
    t_hi: f64,
) -> Result<(f64, f64), String> {
    let slope = (t_hi - t_lo) / (n_hi - n_lo);
    let intercept = t_lo - slope * n_lo;
    if n_lo >= 0.0
        && n_hi > n_lo
        && t_lo > 0.0
        && t_hi > t_lo
        && slope.is_finite()
        && slope > 0.0
        && intercept.is_finite()
    {
        Ok((slope, intercept))
    } else {
        Err(format!(
            "unresolved probe slope for ({n_lo}, {t_lo}), ({n_hi}, {t_hi})"
        ))
    }
}

/// Return the median of a non-empty slice of finite `f64` samples.
pub fn median_f64(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) && !samples.is_empty() {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    }
}

/// Packed dynamic probe input. Word zero is A, later words are B by chain.
pub use matrix::asymmetric_mma_init_word;

/// Applicability stamp shared by both persisted ([`StoredDevicePhysics`]) and
/// live-opened ([`CalibratedPhysics`]) calibration evidence.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct CalibrationApplicability {
    pub physical: seismic_operand::PhysicalIdentity,
    pub legality_digest: [u8; 32],
    pub probe_rev: u32,
    pub record_digest: [u8; 32],
}

impl CalibrationApplicability {
    /// Deterministic SHA-256 `[u8; 32]` digest of a [`DeviceSpec`]'s legality bytes.
    pub fn legality_digest_of(spec: &DeviceSpec) -> [u8; 32] {
        <sha2::Sha256 as sha2::Digest>::digest(&spec.legality_digest_bytes()).into()
    }

    /// Derive the deterministic applicability stamp for a validated [`DevicePhysics`].
    pub fn from_physics(physics: &DevicePhysics, probe_rev: u32) -> Self {
        let record_bytes = postcard::to_allocvec(&physics.observations())
            .expect("validated CalibrationRecord serializes");
        let record_digest: [u8; 32] =
            <sha2::Sha256 as sha2::Digest>::digest(&record_bytes).into();
        Self {
            physical: physics.spec().device_id().clone(),
            legality_digest: Self::legality_digest_of(physics.spec()),
            probe_rev,
            record_digest,
        }
    }
}

/// Explicit reason a read-only persisted calibration lookup did not produce a
/// [`StoredDevicePhysics`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CalibrationMiss {
    Absent,
    ProbeRevMismatch { found: u32, expected: u32 },
    LegalityChanged,
    Corrupted(String),
}

impl std::fmt::Display for CalibrationMiss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Absent => f.write_str("calibration record absent from artifact store"),
            Self::ProbeRevMismatch { found, expected } => write!(
                f,
                "calibration probe revision mismatch: found rev {found}, expected rev {expected}"
            ),
            Self::LegalityChanged => {
                f.write_str("stored calibration legality digest differs from target DeviceSpec")
            }
            Self::Corrupted(detail) => write!(f, "corrupted calibration record: {detail}"),
        }
    }
}

impl std::error::Error for CalibrationMiss {}

/// Read-only validated persisted calibration evidence loaded from an
/// [`ArtifactStore`] without opening a device.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredDevicePhysics {
    applicability: CalibrationApplicability,
    physics: Arc<DevicePhysics>,
}

impl StoredDevicePhysics {
    pub fn applicability(&self) -> &CalibrationApplicability {
        &self.applicability
    }

    pub fn physics(&self) -> &Arc<DevicePhysics> {
        &self.physics
    }

    /// Promote validated persisted calibration evidence to live-opened
    /// [`CalibratedPhysics`] bound to `(device_id, open_generation)`.
    pub fn bind_opening(
        self,
        device_id: seismic_lang::program::DeviceId,
        open_generation: u64,
    ) -> CalibratedPhysics {
        CalibratedPhysics {
            device_id,
            open_generation,
            applicability: self.applicability,
            physics: self.physics,
        }
    }
}

/// Live-opened calibration evidence bound to `(DeviceId, open_generation)`.
///
/// Represents the live-opened state of the exact same calibration evidence as
/// [`StoredDevicePhysics`].
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedPhysics {
    device_id: seismic_lang::program::DeviceId,
    open_generation: u64,
    applicability: CalibrationApplicability,
    physics: Arc<DevicePhysics>,
}

impl CalibratedPhysics {
    pub fn new(
        device_id: seismic_lang::program::DeviceId,
        open_generation: u64,
        applicability: CalibrationApplicability,
        physics: Arc<DevicePhysics>,
    ) -> Self {
        Self {
            device_id,
            open_generation,
            applicability,
            physics,
        }
    }

    pub const fn device_id(&self) -> seismic_lang::program::DeviceId {
        self.device_id
    }

    pub const fn open_generation(&self) -> u64 {
        self.open_generation
    }

    pub fn applicability(&self) -> &CalibrationApplicability {
        &self.applicability
    }

    pub fn physics(&self) -> &Arc<DevicePhysics> {
        &self.physics
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct PersistedDevicePhysics {
    probe_rev: u32,
    physical: seismic_topology::PhysicalIdentity,
    caller_only: bool,
    scope_digest: String,
    legality_digest: [u8; 32],
    spec: DeviceSpec,
    record: seismic_operand::CalibrationRecord,
}

/// Revision-independent artifact key for persisted [`StoredDevicePhysics`],
/// partitioned by `(identity, caller_only, scope_digest)` so a 1-thread
/// `caller_only` opening can never overwrite multi-worker persisted physics
/// and read-only lookups can distinguish [`CalibrationMiss::ProbeRevMismatch`]
/// from [`CalibrationMiss::Absent`].
pub fn stored_device_physics_key(
    identity: &Identity,
    caller_only: bool,
    scope_digest: &str,
) -> ArtifactKey {
    let id_bytes = postcard::to_allocvec(identity).expect("executor identity serializes");
    ArtifactKey::of(&[
        crate::probes::NAMESPACE.as_bytes(),
        b"stored_device_physics_v2",
        &id_bytes,
        &[u8::from(caller_only)],
        scope_digest.as_bytes(),
    ])
}

/// Key recording the latest multi-worker (`caller_only == false`) scope digest
/// for read-only lookups by `(roots, identity)`. Never written for `caller_only`.
fn stored_device_physics_latest_scope_key(identity: &Identity) -> ArtifactKey {
    let id_bytes = postcard::to_allocvec(identity).expect("executor identity serializes");
    ArtifactKey::of(&[
        crate::probes::NAMESPACE.as_bytes(),
        b"stored_device_physics_latest_scope_v2",
        &id_bytes,
    ])
}

fn device_physics_applicability(physics: &DevicePhysics, probe_rev: u32) -> CalibrationApplicability {
    let record = physics.observations();
    let record_bytes = postcard::to_allocvec(&record).expect("CalibrationRecord serializes");
    let record_digest: [u8; 32] = <sha2::Sha256 as sha2::Digest>::digest(&record_bytes).into();
    let legality_digest = CalibrationApplicability::legality_digest_of(physics.spec());
    CalibrationApplicability {
        physical: physics.spec().device_id().clone(),
        legality_digest,
        probe_rev,
        record_digest,
    }
}

/// Persist validated [`DevicePhysics`] under [`stored_device_physics_key`] at
/// [`HARDWARE_PROBE_REV`].
pub fn store_device_physics(
    store: &dyn ArtifactStore,
    identity: &Identity,
    caller_only: bool,
    scope_digest: &str,
    physics: &DevicePhysics,
) -> CalibrationApplicability {
    store_device_physics_at_rev(
        store,
        identity,
        caller_only,
        scope_digest,
        physics,
        HARDWARE_PROBE_REV,
    )
}

fn store_device_physics_at_rev(
    store: &dyn ArtifactStore,
    identity: &Identity,
    caller_only: bool,
    scope_digest: &str,
    physics: &DevicePhysics,
    probe_rev: u32,
) -> CalibrationApplicability {
    let record = physics.observations();
    let record_bytes = postcard::to_allocvec(&record).expect("CalibrationRecord serializes");
    let record_digest: [u8; 32] = <sha2::Sha256 as sha2::Digest>::digest(&record_bytes).into();
    let legality_digest = CalibrationApplicability::legality_digest_of(physics.spec());
    let envelope = PersistedDevicePhysics {
        probe_rev,
        physical: identity.physical.clone(),
        caller_only,
        scope_digest: scope_digest.to_owned(),
        legality_digest,
        spec: (**physics.spec()).clone(),
        record,
    };
    let bytes = postcard::to_allocvec(&envelope).expect("PersistedDevicePhysics serializes");
    store.put(
        crate::probes::NAMESPACE,
        &stored_device_physics_key(identity, caller_only, scope_digest),
        &bytes,
    );
    if !caller_only {
        store.put(
            crate::probes::NAMESPACE,
            &stored_device_physics_latest_scope_key(identity),
            scope_digest.as_bytes(),
        );
    }
    CalibrationApplicability {
        physical: physics.spec().device_id().clone(),
        legality_digest,
        probe_rev,
        record_digest,
    }
}

/// Decode and validate a persisted [`StoredDevicePhysics`] blob against
/// `identity`, `caller_only`, optional `expected_scope`, and optional
/// caller-supplied [`DeviceSpec`].
fn decode_stored_device_physics(
    bytes: &[u8],
    identity: &Identity,
    expected_caller_only: bool,
    expected_scope: Option<&str>,
    expected_spec: Option<&DeviceSpec>,
) -> Result<StoredDevicePhysics, CalibrationMiss> {
    let envelope = postcard::from_bytes::<PersistedDevicePhysics>(bytes)
        .map_err(|e| CalibrationMiss::Corrupted(e.to_string()))?;
    if envelope.probe_rev != HARDWARE_PROBE_REV {
        return Err(CalibrationMiss::ProbeRevMismatch {
            found: envelope.probe_rev,
            expected: HARDWARE_PROBE_REV,
        });
    }
    if envelope.physical != identity.physical || envelope.caller_only != expected_caller_only {
        return Err(CalibrationMiss::LegalityChanged);
    }
    if let Some(scope) = expected_scope {
        if envelope.scope_digest != scope {
            return Err(CalibrationMiss::LegalityChanged);
        }
    }
    let persisted_legality = CalibrationApplicability::legality_digest_of(&envelope.spec);
    if envelope.legality_digest != persisted_legality {
        return Err(CalibrationMiss::LegalityChanged);
    }
    let spec = match expected_spec {
        Some(spec) => {
            let expected_legality = CalibrationApplicability::legality_digest_of(spec);
            if envelope.legality_digest != expected_legality
                || envelope.spec.device_id() != spec.device_id()
            {
                return Err(CalibrationMiss::LegalityChanged);
            }
            spec
        }
        None => &envelope.spec,
    };
    let record_bytes = postcard::to_allocvec(&envelope.record)
        .map_err(|e| CalibrationMiss::Corrupted(e.to_string()))?;
    let record_digest: [u8; 32] = <sha2::Sha256 as sha2::Digest>::digest(&record_bytes).into();
    let physics = spec
        .restore_calibration(envelope.record)
        .map_err(|e| CalibrationMiss::Corrupted(e.to_string()))?;
    Ok(StoredDevicePhysics {
        applicability: CalibrationApplicability {
            physical: spec.device_id().clone(),
            legality_digest: envelope.legality_digest,
            probe_rev: envelope.probe_rev,
            record_digest,
        },
        physics: Arc::new(physics),
    })
}

/// Read-only lookup of validated persisted calibration evidence from `store`
/// without opening a device, validating against caller-supplied `caller_only`,
/// `scope_digest`, and `spec`.
pub fn load_stored_device_physics(
    store: &dyn ArtifactStore,
    identity: &Identity,
    caller_only: bool,
    scope_digest: &str,
    spec: &DeviceSpec,
) -> Result<StoredDevicePhysics, CalibrationMiss> {
    let key = stored_device_physics_key(identity, caller_only, scope_digest);
    let bytes = store
        .get(crate::probes::NAMESPACE, &key)
        .ok_or(CalibrationMiss::Absent)?;
    decode_stored_device_physics(&bytes, identity, caller_only, Some(scope_digest), Some(spec))
}

/// Read-only lookup of validated multi-worker (`caller_only == false`)
/// persisted calibration evidence across the given kernel-cache roots and the
/// user's on-disk program store without opening any device or mutating disk
/// state.
pub fn load_stored_device_physics_from_roots(
    roots: &[&std::path::Path],
    identity: &Identity,
) -> Result<StoredDevicePhysics, CalibrationMiss> {
    let scope_key = stored_device_physics_latest_scope_key(identity);
    let scope_rel = crate::artifacts::DirectoryStore::artifact(crate::probes::NAMESPACE, &scope_key);
    let mut last_miss = CalibrationMiss::Absent;
    for root in roots {
        if let Ok(scope_bytes) = std::fs::read(root.join(&scope_rel)) {
            let Ok(scope_digest) = String::from_utf8(scope_bytes) else {
                last_miss = CalibrationMiss::Corrupted("non-UTF8 persisted scope digest".into());
                continue;
            };
            let key = stored_device_physics_key(identity, false, &scope_digest);
            let rel = crate::artifacts::DirectoryStore::artifact(crate::probes::NAMESPACE, &key);
            if let Ok(bytes) = std::fs::read(root.join(&rel)) {
                match decode_stored_device_physics(
                    &bytes,
                    identity,
                    false,
                    Some(&scope_digest),
                    None,
                ) {
                    Ok(stored) => return Ok(stored),
                    Err(miss) => last_miss = miss,
                }
            }
        }
    }
    if let Some(user) = crate::artifacts::user_on_disk() {
        if let Some(scope_bytes) = user.get(crate::probes::NAMESPACE, &scope_key) {
            let scope_digest = String::from_utf8(scope_bytes)
                .map_err(|_| CalibrationMiss::Corrupted("non-UTF8 persisted scope digest".into()))?;
            let key = stored_device_physics_key(identity, false, &scope_digest);
            if let Some(bytes) = user.get(crate::probes::NAMESPACE, &key) {
                return decode_stored_device_physics(
                    &bytes,
                    identity,
                    false,
                    Some(&scope_digest),
                    None,
                );
            }
        }
    }
    Err(last_miss)
}

/// Host OS-queried CPU L2 cache capacity in bytes, if reported.
pub(crate) fn query_cpu_l2_bytes() -> Option<u64> {
    cpu::query_cpu_cache_sizes().1
}

/// Exact timing windows in device seconds. Preserve all attempted extents
/// so a reader can replay the decision to increase the amount of work.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum VectorTrial {
    Cpu {
        workers: u32,
        chains: u32,
        products: u64,
        seconds: [f64; 5],
    },
    Gpu {
        groups: u64,
        threads: u32,
        repetitions: u32,
        /// Maximum separately timed submissions issued before a readback.
        queued_arms: u8,
        trials: Vec<protocol::Paired>,
    },
}

// Keep `VECTOR_WINDOWS[1]` until held-out sustained-drift evidence confirms
// queued windows stay stationary across openings (Astra Amendment 17).
const VECTOR_WINDOWS: [u32; 2] = [1, 16];
const VECTOR_SHORT: u64 = 128;
const VECTOR_LONGS: [u64; 3] = [512, 2048, 8192];
const FMA_CHAINS: u32 = 8;

fn vector_work(groups: u64, threads: u32, repetitions: u32) -> f64 {
    groups as f64 * f64::from(threads) * f64::from(repetitions) * f64::from(FMA_CHAINS) * 2.
}

fn vector_response(trials: &[VectorTrial]) -> Result<SampledRate, String> {
    let Some(VectorTrial::Gpu {
        groups, threads, ..
    }) = trials.first()
    else {
        return cpu::vector_response(trials);
    };
    if trials.len() != VECTOR_WINDOWS.len() {
        return Err("incomplete vector timing windows".into());
    }
    let mut isolated = None;
    for (window, repetitions) in trials.iter().zip(VECTOR_WINDOWS) {
        let VectorTrial::Gpu {
            groups: g,
            threads: t,
            repetitions: n,
            queued_arms,
            trials,
        } = window
        else {
            return Err("mixed vector protocols".into());
        };
        if (g, t, *n) != (groups, threads, repetitions)
            || !(1..=protocol::WINDOW_ARMS).contains(&usize::from(*queued_arms))
        {
            return Err("invalid vector timing geometry".into());
        }
        let work = vector_work(*groups, *threads, repetitions);
        let policy = protocol::WatchdogPolicy::gpu_chunk_cap(usize::from(*queued_arms))?;
        let timing = protocol::final_trial(trials, VECTOR_SHORT, &VECTOR_LONGS, policy)?;
        let response = match timing.differential(work, policy)? {
            Some(rate) => rate,
            None => timing.achieved(work, policy)?,
        };
        // Individual launches use their own evidence. Never pool the operating
        // windows, which can differ with queue state and clock transitions.
        if repetitions == 1 {
            isolated = Some(response);
        }
    }
    isolated.ok_or_else(|| "missing isolated FMA response".into())
}

/// Empirically measured hardware rates for one opened device, persisted in
/// `ArtifactStore` under `(Identity, HARDWARE_PROBE_REV)`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HardwareProfile {
    /// One-pass read observation with cache and timing evidence. A partial
    /// cache report permits working-set pricing only. A flat or unresolved
    /// sweep or a cache-sized allocation leaves the rate unknown.
    pub stream: Option<StreamMeasurement>,
    /// Exact primed one-pass reads, including unresolved working-set transitions.
    pub working_set_reads: Vec<seismic_operand::ReadObservation>,
    pub traversal_trials: Vec<TraversalTrial>,
    /// GPU FMA observations across isolated and repeated dispatches.
    pub vector_samples: Vec<VectorTrial>,
    /// L2 / SLC resident streaming bandwidth in GB/s.
    pub l2_bw_gb_s: Option<f64>,
    /// Nominal FP32 vector FMA throughput in TFLOP/s (8-way independent chain).
    pub vec_fp32_tflops: f64,
    /// Empirical subgroup matrix rates retain their operands, accumulator,
    /// shape, layout and launch conditions through persistence.
    pub matrix: MatrixMeasurements,
    /// Raw GPU dispatch windows. The paired slope or the final whole-batch
    /// amortization is recoverable from these exact measurements.
    pub launch_trials: Vec<protocol::Paired>,
    /// Empty direct-launch cost in microseconds.
    pub launch_overhead_us: f64,
    /// Per-core L1 data cache capacity in bytes (OS-queried on CPU, `0` when unknown/GPU).
    pub l1d_bytes: u64,
}

const SHORT_BATCH: u64 = 16;
const LONG_BATCHES: &[u64] = &[64, 256];

impl HardwareProfile {
    /// Verified [`LaunchRate`] carrying both the non-inclusive dispatch latency
    /// and its [`DispatchEstimatorOrigin`](seismic_operand::DispatchEstimatorOrigin).
    pub fn launch_rate(&self) -> Result<LaunchRate, String> {
        if self.launch_trials.is_empty() {
            if !self.traversal_trials.is_empty() {
                return LaunchRate::differential(
                    self.worker_samples(seismic_operand::PhysicalService::Launch)?,
                );
            }
            return LaunchRate::differential(SampledRate::single(self.launch_overhead_us * 1e3)?);
        }
        let policy = protocol::WatchdogPolicy::gpu_full_window();
        let launch = protocol::final_trial(
            &self.launch_trials,
            SHORT_BATCH,
            LONG_BATCHES,
            policy,
        )?
        .launch_rate(policy)?;
        if launch.nominal() / 1e3 != self.launch_overhead_us {
            return Err("launch rate disagrees with measured batches".into());
        }
        Ok(launch)
    }

    pub fn launch_ns_samples(&self) -> Result<SampledRate, String> {
        self.launch_rate().map(LaunchRate::rate)
    }

    /// Useful read throughput of the measured streaming workload.
    pub fn stream_bw_gb_s(&self) -> Option<f64> {
        self.stream.map(StreamMeasurement::nominal_gb_s)
    }

    /// Deterministically rederived steep working-set intervals that remained
    /// above the 5% prediction tolerance and above replicate noise at the
    /// adaptive bisection cap or byte alignment floor. Identical across fresh
    /// and restored profiles.
    pub fn unresolved_cliffs(&self) -> Vec<UnresolvedCliff> {
        stream::unresolved_cliffs(&self.working_set_reads)
    }

    /// Returns the unresolved cliff interval containing `bytes`, if any.
    pub fn unresolved_cliff_at(&self, bytes: u64) -> Option<UnresolvedCliff> {
        stream::unresolved_cliff_at(&self.working_set_reads, bytes)
    }

    /// Empirical external-store read throughput with full LLC evidence.
    pub fn dram_bw_gb_s(&self) -> Option<f64> {
        self.stream
            .and_then(StreamMeasurement::external_tier)
            .map(StreamMeasurement::nominal_gb_s)
    }

    pub fn vector_f32_samples(&self) -> Result<SampledRate, String> {
        if self.vector_samples.is_empty() {
            return SampledRate::single(self.vec_fp32_tflops * 1e3);
        }
        let response = vector_response(&self.vector_samples)?;
        if self.vec_fp32_tflops != response.nominal() / 1e3 {
            return Err("vector aggregate disagrees with paired observations".into());
        }
        Ok(response)
    }

    fn validate_live(&self, device: &DeviceSpec) -> Result<(), String> {
        self.validate()?;
        let gpu = device.cpu_simd_lanes().is_none();
        if self.vector_samples.is_empty()
            || self.working_set_reads.len() < 2
            || gpu == self.launch_trials.is_empty()
            || self
                .working_set_reads
                .iter()
                .any(|r| r.includes_dispatch() != gpu)
        {
            return Err("incomplete live dispatch, vector, or traversal measurements".into());
        }
        if gpu {
            self.check_grid_trials()?;
        }
        if self.l2_bw_gb_s.is_some() {
            self.worker_samples(seismic_operand::PhysicalService::L2Read)?;
        }
        for probe in matrix::probes(device) {
            self.matrix.samples(probe.atom, probe.width)?;
        }
        Ok(())
    }

    /// Validate that every measured rate is finite and physically valid.
    pub fn validate(&self) -> Result<(), String> {
        for (i, read) in self.working_set_reads.iter().enumerate() {
            if !read.valid()
                || self.working_set_reads[..i]
                    .iter()
                    .any(|r| r.key() == read.key())
            {
                return Err("invalid or duplicate primed grid read".into());
            }
        }
        if self.stream.is_some_and(|s| !s.valid()) {
            return Err("HardwareProfile contains invalid stream evidence".into());
        }
        if self.l2_bw_gb_s.is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Err("HardwareProfile::l2_bw_gb_s must be finite and > 0".into());
        }
        self.vector_f32_samples()?;
        if !self.matrix.valid() {
            return Err("HardwareProfile contains invalid matrix evidence".into());
        }
        self.launch_rate()?;
        Ok(())
    }

    /// Canonicalize all floating-point rates to 3 significant figures so
    /// downstream cache keys (`CompileCacheKey`) stay stable across runs.
    pub fn canonicalize(self) -> Self {
        Self {
            stream: self.stream,
            working_set_reads: self.working_set_reads,
            traversal_trials: self.traversal_trials,
            l2_bw_gb_s: self.l2_bw_gb_s.map(round_sig3),
            vec_fp32_tflops: if self.vector_samples.is_empty() {
                round_sig3(self.vec_fp32_tflops)
            } else {
                self.vec_fp32_tflops
            },
            vector_samples: self.vector_samples,
            matrix: self.matrix.canonicalize(),
            launch_overhead_us: if self.launch_trials.is_empty() {
                round_sig3(self.launch_overhead_us)
            } else {
                self.launch_overhead_us
            },
            launch_trials: self.launch_trials,
            l1d_bytes: self.l1d_bytes,
        }
    }
}

/// Round a finite positive `f64` to 3 significant decimal digits.
pub fn round_sig3(value: f64) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return 0.0;
    }
    let sign = value.signum();
    let abs = value.abs();
    let exp = abs.log10().floor();
    let scale = 10f64.powf(2.0 - exp);
    let rounded = (abs * scale).round() / scale;
    sign * rounded
}

/// Artifact cache key for one device's `HardwareProfile`.
pub fn hardware_profile_key(identity: &Identity, revision: u32) -> ArtifactKey {
    let id_bytes = postcard::to_allocvec(identity).expect("executor identity serializes");
    ArtifactKey::of(&[
        crate::probes::NAMESPACE.as_bytes(),
        b"hardware_profile",
        &revision.to_le_bytes(),
        &id_bytes,
    ])
}

// A borrowed grid never uses the ordinary pool, even on the same
// physical host. Its observations must not evict the pool's record or
// become the read-only answer for the discovered CPU executor.
fn observations_key(identity: &Identity, caller_only: bool) -> ArtifactKey {
    let key = hardware_profile_key(identity, HARDWARE_PROBE_REV);
    if caller_only {
        ArtifactKey::of(&[key.as_str().as_bytes(), b"cpu_caller_grid"])
    } else {
        key
    }
}

/// Read-only lookup of a cached [`HardwareProfile`] from `store` without opening
/// the device. Returns `None` if absent or corrupt.
pub fn stored_hardware_profile(
    store: &dyn ArtifactStore,
    identity: &Identity,
) -> Option<HardwareProfile> {
    stored_observations(store, &observations_key(identity, false)).map(|(_, profile)| profile)
}

fn stored_observations(
    store: &dyn ArtifactStore,
    key: &ArtifactKey,
) -> Option<(String, HardwareProfile)> {
    let bytes = store.get(crate::probes::NAMESPACE, key)?;
    let decoded = postcard::from_bytes::<(String, HardwareProfile)>(&bytes)
        .map_err(|e| e.to_string())
        .and_then(|entry| entry.1.validate().map(|()| entry));
    match decoded {
        Ok(entry) => Some(entry),
        Err(reason) => {
            crate::probes::record_probe_miss();
            tracing::warn!(%reason, key = key.as_str(), "invalid cached hardware observations");
            None
        }
    }
}

fn store_observations(
    store: &dyn ArtifactStore,
    key: &ArtifactKey,
    scope: &str,
    profile: &HardwareProfile,
) {
    let bytes = postcard::to_allocvec(&(scope, profile)).expect("hardware observations serialize");
    store.put(crate::probes::NAMESPACE, key, &bytes);
}

/// Origin of an accepted record. A rejected cache entry triggers a fresh
/// measurement even when the store returned bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    Measured,
    Restored,
}

/// Keep the opened observations, calibrated services and acquisition path
/// together. The service key already names the exact profile and context.
/// A service miss can reuse the primary measurements, including launch.
pub(crate) struct Calibration {
    pub(crate) profile: HardwareProfile,
    pub(crate) physics: Arc<DevicePhysics>,
    pub(crate) applicability: CalibrationApplicability,
    profile_origin: Origin,
    services_origin: Origin,
    service_key: ArtifactKey,
}

impl Calibration {
    pub(crate) fn applicability(&self) -> &CalibrationApplicability {
        &self.applicability
    }

    pub(crate) fn bind_opening(
        &self,
        device_id: seismic_lang::program::DeviceId,
        open_generation: u64,
    ) -> CalibratedPhysics {
        CalibratedPhysics::new(
            device_id,
            open_generation,
            self.applicability.clone(),
            Arc::clone(&self.physics),
        )
    }
}

/// Load a cached [`HardwareProfile`] for `(identity, HARDWARE_PROBE_REV)` or
/// run the micro-probe suite on the freshly opened device, persist it, and
/// assemble the calibrated [`DevicePhysics`].
pub(crate) fn load_or_probe(
    store: &dyn ArtifactStore,
    identity: &Identity,
    physical: &PhysicalDevice,
    info: &Executor,
    kind: &OpenedKind,
    props: &DeviceProperties,
    programs: &DevicePrograms,
    memory: &DeviceStores,
) -> Result<Calibration, CalibrationFailure> {
    let describe = |profile| {
        crate::compile_bridge::device_spec_from_opened_parts(
            identity.physical.clone(),
            physical.host_node(),
            physical.cache(),
            info,
            kind,
            props,
            profile,
        )
        .map_err(CalibrationFailure::Discovery)
    };
    let discovery = describe(None)?;
    let scope = ArtifactKey::of(&[
        kind.tuning_identity().as_bytes(),
        &discovery.legality_digest_bytes(),
        &postcard::to_allocvec(&(props, physical.cache())).expect("probe context serializes"),
    ]);
    let caller_only = matches!(kind, OpenedKind::Cpu(cpu) if cpu.caller_only);
    let key = observations_key(identity, caller_only);
    let cached = stored_observations(store, &key)
        .filter(|(context, p)| {
            // Retry incomplete primary probes. Opaque LLCs may instead
            // supply a measured working-set response on this opening.
            context == scope.as_str() && p.validate_live(&discovery).is_ok()
        })
        .map(|(_, p)| p);
    let (profile, profile_origin) = if let Some(profile) = cached {
        (profile, Origin::Restored)
    } else {
        crate::probes::record_probe_run();
        let measured = match kind {
            OpenedKind::Cpu(opened) => probe_cpu(
                opened.executor(),
                &discovery,
                opened.caller_only,
                physical.cache(),
                memory.host_store().as_ref(),
            ),
            #[cfg(target_os = "macos")]
            OpenedKind::Metal(_) => {
                probe_gpu(kind, programs, memory, props, physical.cache(), &discovery)
            }
            OpenedKind::Cuda(_) => {
                probe_gpu(kind, programs, memory, props, physical.cache(), &discovery)
            }
            #[cfg(not(target_os = "macos"))]
            OpenedKind::Vulkan(_) => {
                probe_gpu(kind, programs, memory, props, physical.cache(), &discovery)
            }
        }
        .map_err(|error| CalibrationFailure::Probe(error.to_string()))?;
        let profile = measured.canonicalize();
        profile
            .validate_live(&discovery)
            .map_err(CalibrationFailure::Probe)?;
        (profile, Origin::Measured)
    };
    let spec = describe(Some(&profile))?;
    let (mut physics, services_origin, service_key) = services::calibrate(
        store,
        identity,
        scope.as_str(),
        kind,
        programs,
        memory,
        &profile,
        &spec,
    )?;
    // Wire measured memory hierarchy ceilings (including SparseChase latency),
    // pipe rates, and submission quantum into DevicePhysics.
    crate::compile_bridge::attach_measured_hardware_profile(&mut physics, &profile);
    if profile_origin == Origin::Measured {
        store_observations(store, &key, scope.as_str(), &profile);
    }
    let applicability = if profile_origin == Origin::Measured || services_origin == Origin::Measured {
        store_device_physics(store, identity, caller_only, scope.as_str(), &physics)
    } else {
        device_physics_applicability(&physics, HARDWARE_PROBE_REV)
    };
    let calibration = Calibration {
        profile,
        physics: Arc::new(physics),
        applicability,
        profile_origin,
        services_origin,
        service_key,
    };
    tracing::debug!(
        profile = ?calibration.profile_origin,
        services = ?calibration.services_origin,
        profile_id = calibration.service_key.as_str(),
        "device calibration"
    );
    Ok(calibration)
}

// ---------------------------------------------------------------------------
// SimtBuilder Micro-Probe Kernels (Zero-nvrtc / Zero-glslang)
// ---------------------------------------------------------------------------

fn probe_meta(block_threads: u32, subgroup_size: u32) -> KernelMeta {
    KernelMeta {
        block_threads,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: (subgroup_size > 1).then_some(subgroup_size),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    }
}

/// Probe 1: 0-work 1-CTA × 1-thread empty kernel for direct-launch overhead.
/// Explicitly passes `subgroup_size = 1` (no `required_subgroup_size` pin) so
/// strict Vulkan drivers never reject a 1×1×1 block with a 32-lane pin.
fn emit_launch_overhead<B: SimtBuilder>(b: &B) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(1, 1));
    Ok(())
}

/// Probe 2 & 3: 128-bit `ld_global_v4_u32` streaming read kernel.
/// ABI: `buf_0` = src (`vec4_count * 16` bytes), `buf_1` = tiny sink,
/// `word[0]` = `vec4_count` (u32), `word[1]` = `iters` (u32), `word[2]` = `grid_threads` (u32).
pub fn emit_stream_bw<B: SimtBuilder>(
    b: &B,
    block_threads: u32,
    subgroup_size: u32,
    streaming: bool,
) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(block_threads, subgroup_size));
    let src = b.load_buf_base(0);
    let dst = b.load_buf_base(1);
    let vec4_count = b.load_param_u32(0);
    let iters = b.load_param_u32(1);
    let grid_threads = b.load_param_u32(2);

    let gid = b.add_u32(
        b.mul_u32(b.ctaid_x(), b.const_u32(block_threads)),
        b.tid_x(),
    );
    let acc = b.alloc_u32(b.const_u32(0));
    let c1 = b.const_u32(1);
    let c4 = b.const_u32(4);

    let cta_stride = b.const_u32(block_threads + 1);
    b.for_loop_u32(b.const_u32(0), iters, c1, None, |b, it| {
        let rot = b.rem_u32(b.mul_u32(it, cta_stride), vec4_count);
        b.for_loop_u32(gid, vec4_count, grid_threads, Some(4), |b, idx| {
            let shifted = b.add_u32(idx, rot);
            let in_bounds = b.cmp_u32(SimtCmp::Lt, shifted, vec4_count);
            let eff_idx = b.selp_u32(shifted, b.sub_u32(shifted, vec4_count), in_bounds);
            let byte_off = b.shl_u32(eff_idx, c4);
            let win = seismic_codegen::Window16B::from_proven_alignment(src, byte_off, 16, 16)
                .map_err(|e| format!("probe 16B window: {e}"))?;
            let v = b.ld_global_v4_u32(win, streaming);
            // Wrapping integer sum over non-cancelling seeded words (never XOR-to-zero).
            let s0 = b.add_u32(v[0], v[1]);
            let s1 = b.add_u32(v[2], v[3]);
            let s = b.add_u32(s0, s1);
            b.assign_u32(acc, b.add_u32(acc, s));
            Ok(())
        })
    })?;

    // Every timed workgroup and thread writes its own non-aliasing sink word so
    // drivers cannot dead-code-eliminate the streaming loop and no two threads
    // race on the same address.
    let sink_off = b.shl_u32(gid, b.const_u32(2));
    b.st_global_u32(dst, sink_off, acc);
    Ok(())
}

/// Probe 4a: independent unrolled FP32 FMA register throughput kernel.
/// Uses runtime-seeded non-constant operands so compilers cannot constant-fold.
/// ABI: `buf_0` = tiny sink, `word[0]` = `iters`, `word[1]` = `seed_a` (f32),
/// `word[2]` = `seed_c` (f32), `word[3]` = `seed_x0` (f32).
fn emit_vec_fma<B: SimtBuilder>(
    b: &B,
    block_threads: u32,
    subgroup_size: u32,
    chains: u32,
) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(block_threads, subgroup_size));
    let dst = b.load_buf_base(0);
    let iters = b.load_param_u32(0);
    let a = b.load_param_f32(1);
    let c = b.load_param_f32(2);
    let x0 = b.load_param_f32(3);
    let gid = b.add_u32(
        b.mul_u32(b.ctaid_x(), b.const_u32(block_threads)),
        b.tid_x(),
    );

    // Seed each lane independently. A uniform chain can execute once for
    // all lanes even though every lane writes a distinct sink location.
    let lane = b.and_u32(gid, b.const_u32(FMA_LANE_MASK));
    let x0 = b.bitcast_u32_to_f32(b.xor_u32(
        b.bitcast_f32_to_u32(x0),
        b.shl_u32(lane, b.const_u32(FMA_LANE_SHIFT)),
    ));
    let mut accs = Vec::with_capacity(chains as usize);
    for i in 0..chains {
        let init = b.add_f32(x0, b.const_f32((i as f32) * 0.031_25));
        accs.push(b.alloc_f32(init));
    }
    b.for_loop_u32(b.const_u32(0), iters, b.const_u32(1), Some(4), |b, _| {
        for &acc in &accs {
            b.assign_f32(acc, b.fma_f32(acc, a, c));
        }
        Ok(())
    })?;

    // Preserve every chain without depending on floating reduction order.
    let mut hash = b.bitcast_f32_to_u32(accs[0]);
    for &acc in &accs[1..] {
        hash = b.xor_u32(
            b.mul_u32(hash, b.const_u32(FMA_HASH)),
            b.bitcast_f32_to_u32(acc),
        );
    }
    let sink_off = b.shl_u32(gid, b.const_u32(2));
    b.st_global_u32(dst, sink_off, hash);
    Ok(())
}

// Perturb only the high eight significand bits, preserving exponent and sign.
const FMA_LANE_MASK: u32 = 0xff;
const FMA_LANE_SHIFT: u32 = 15;
const FMA_HASH: u32 = 16_777_619;

fn fma_reference(lane: u32, iters: u64, chains: u32) -> u32 {
    let seed = f32::from_bits(PROBE_FMA_SEED_X0.to_bits() ^ (lane << FMA_LANE_SHIFT));
    (0..chains).fold(0u32, |hash, chain| {
        let mut x = seed + chain as f32 * 0.031_25;
        for _ in 0..iters {
            x = x.mul_add(PROBE_FMA_SEED_A, PROBE_FMA_SEED_C);
        }
        hash.wrapping_mul(FMA_HASH) ^ x.to_bits()
    })
}

/// Poison every checked byte with the complement of its expected value.
/// Use an explicit prefix when the same allocation serves multiple grids.
struct CheckedOutput {
    expected: Vec<u8>,
    poisoned: Vec<u8>,
    received: Vec<u8>,
}

impl CheckedOutput {
    fn new(expected: Vec<u8>) -> Self {
        let poisoned = expected.iter().map(|b| !b).collect();
        let received = vec![0; expected.len()];
        Self {
            expected,
            poisoned,
            received,
        }
    }

    fn poison(&self, sink: &Allocation, bytes: usize) -> Result<(), String> {
        assert!(bytes > 0);
        sink.storage()
            .write(0, &self.poisoned[..bytes])
            .map_err(|e| e.to_string())
    }

    fn verify(&mut self, sink: &Allocation, bytes: usize) -> Result<(), String> {
        self.verify_with(sink, bytes, |expected, received| {
            if let Some(byte) = received.iter().zip(expected).position(|(a, b)| a != b) {
                return Err(format!(
                    "probe mismatch at byte {byte}: {} expected {}",
                    received[byte], expected[byte]
                ));
            }
            Ok(())
        })
    }

    fn verify_with<T>(
        &mut self,
        sink: &Allocation,
        bytes: usize,
        check: impl FnOnce(&[u8], &[u8]) -> Result<T, String>,
    ) -> Result<T, String> {
        assert!(bytes > 0);
        sink.storage()
            .read(0, &mut self.received[..bytes])
            .map_err(|e| e.to_string())?;
        check(&self.expected[..bytes], &self.received[..bytes])
    }
}

/// Cache the lane oracle once per workload, outside the timed intervals.
struct FmaOutput(CheckedOutput);

impl FmaOutput {
    fn new(threads: u64, iters: u64, chains: u32) -> Result<Self, String> {
        let bytes = usize::try_from(threads)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n != 0)
            .ok_or("invalid FMA sink size")?;
        let period: Vec<_> = (0..=FMA_LANE_MASK)
            .take(bytes / 4)
            .flat_map(|lane| fma_reference(lane, iters, chains).to_le_bytes())
            .collect();
        let expected: Vec<_> = period.iter().copied().cycle().take(bytes).collect();
        Ok(Self(CheckedOutput::new(expected)))
    }

    fn sample(
        &mut self,
        kind: &OpenedKind,
        probe: &PreparedGpuProbe,
        sinks: &[Arc<Allocation>],
        groups: u64,
        threads: u32,
        iters: u64,
    ) -> Result<f64, String> {
        self.poison(sinks)?;
        let sample = Self::enqueue_reps(kind, probe, sinks, groups, threads, iters, 1)?;
        let seconds = sample().map_err(|e| e.to_string())?;
        self.verify(sinks, iters)?;
        protocol::positive(seconds)
    }

    fn poison<T: std::borrow::Borrow<Allocation>>(&self, sinks: &[T]) -> Result<(), String> {
        for sink in sinks {
            self.0.poison(sink.borrow(), self.0.expected.len())?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_reps(
        kind: &OpenedKind,
        probe: &PreparedGpuProbe,
        sinks: &[Arc<Allocation>],
        groups: u64,
        threads: u32,
        iters: u64,
        reps: usize,
    ) -> Result<GpuSample, String> {
        let words = [
            iters,
            u64::from(PROBE_FMA_SEED_A.to_bits()),
            u64::from(PROBE_FMA_SEED_C.to_bits()),
            u64::from(PROBE_FMA_SEED_X0.to_bits()),
        ];
        let rows: Vec<_> = sinks.iter().map(|sink| [sink.as_ref()]).collect();
        let rotations: Vec<_> = rows.iter().map(|row| row.as_slice()).collect();
        submit_gpu_batch(
            kind,
            probe,
            &rotations,
            false,
            &words,
            [groups, 1, 1],
            [u64::from(threads), 1, 1],
            reps,
        )
        .map_err(|e| e.to_string())
    }

    fn verify<T: std::borrow::Borrow<Allocation>>(
        &mut self,
        sinks: &[T],
        iters: u64,
    ) -> Result<(), String> {
        for (dispatch, sink) in sinks.iter().enumerate() {
            self.0
                .verify(sink.borrow(), self.0.expected.len())
                .map_err(|e| format!("FMA dispatch {dispatch} after {iters} iterations: {e}"))?;
        }
        Ok(())
    }
}

/// Probe 5: Legal opened MMA / cooperative-matrix micro-kernel (`mr278n #2`).
/// Strictly emits only a `MatrixAtomSpec` already present in `device_spec.capabilities().matrix_atoms`.
/// ABI has one compact tile per chain per subgroup and words for iterations, A and each B.
fn emit_tc_mma<B: SimtBuilder>(
    b: &B,
    spec: &MatrixAtomSpec,
    block_threads: u32,
    subgroup_size: u32,
    chains: u32,
    rounds: u32,
    ptx: bool,
) -> Result<(), String> {
    // The older PTX geometries and block-scaled instructions consume
    // packed lane registers. Other instructions use their native tile loads.
    let packed_words = match (ptx, spec.m, spec.n, spec.k) {
        (true, 8, 8, 4) => Some((2, 2)),
        (true, 16, 8, 8) => Some((2, 1)),
        (true, _, _, _) if spec.is_block_scaled() => Some((4, 2)),
        _ => None,
    };
    let a_row_stride = (spec.k * MatrixAtomSpec::elem_min_bytes(spec.a)).next_multiple_of(16);
    let b_elem = MatrixAtomSpec::elem_min_bytes(spec.b);
    // The 16-bit PTX transpose swaps pairs of bytes. Stage byte B by column.
    let b_transposed = ptx && b_elem == 1;
    let (b_rows, b_cols) = if b_transposed {
        (spec.n, spec.k)
    } else {
        (spec.k, spec.n)
    };
    let b_row_stride = (b_cols * b_elem).next_multiple_of(16);
    let a_bytes = packed_words.map_or(spec.m * a_row_stride, |(n, _)| n * subgroup_size * 4);
    let b_tile = packed_words.map_or(b_rows * b_row_stride, |(_, n)| n * subgroup_size * 4);
    let b_bytes = b_tile * chains;
    let mut meta = probe_meta(block_threads, subgroup_size);
    meta.max_smem_bytes = a_bytes + b_bytes + 64;
    b.set_kernel_meta(meta);

    let dst = b.load_buf_base(0);
    let iters = b.load_param_u32(0);

    let smem_a = b.shared_alloc("probe_a", 16, a_bytes);
    let smem_b = b.shared_alloc("probe_b", 16, b_bytes);
    // Runtime words keep every operand opaque to the compiler. Each
    // independent chain gets a distinct parameter and a disjoint tile.
    let init = |base, bytes: u32, word: usize| {
        let value = b.load_param_u32(word);
        b.for_loop_u32(
            b.tid_x(),
            b.const_u32(bytes.div_ceil(4)),
            b.const_u32(block_threads),
            None,
            |b, wi| {
                let off = b.add_u32(base, b.mul_u32(wi, b.const_u32(4)));
                b.st_shared_u32(off, value);
                Ok(())
            },
        )
    };
    init(smem_a, a_bytes, 1)?;
    for index in 0..chains {
        init(
            b.add_u32(smem_b, b.const_u32(index * b_tile)),
            b_tile,
            2 + index as usize,
        )?;
    }
    b.barrier_shared();

    let op_a = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: a_row_stride,
        transpose: false,
        elem_dtype: spec.a,
    };
    // Distinct operand tiles keep independent chains distinct after optimization.
    // Hoist fragment loads out of the timed loop on register-fragment backends.
    let load = |role, tile: MmaOperand<B>| -> Result<_, String> {
        if let (
            Some((a, rhs)),
            MmaOperand::SmemTile {
                offset, elem_dtype, ..
            },
        ) = (packed_words, &tile)
        {
            let n = if matches!(role, seismic_codegen::MmaFragRole::A) {
                a
            } else {
                rhs
            };
            let start = b.add_u32(*offset, b.mul_u32(b.subgroup_lane_id(), b.const_u32(n * 4)));
            let words = (0..n)
                .map(|i| b.ld_shared_u32(b.add_u32(start, b.const_u32(i * 4))))
                .collect::<Vec<_>>();
            return Ok(MmaOperand::OpaqueFragment(b.mma_pack_fragment(
                role,
                *elem_dtype,
                &words,
            )?));
        }
        Ok(match b.mma_load_tile(spec, role, &tile)? {
            Some(fragment) => MmaOperand::OpaqueFragment(fragment),
            None => tile,
        })
    };
    let op_a = load(seismic_codegen::MmaFragRole::A, op_a)?;
    let mut products = Vec::with_capacity(chains as usize);
    for index in 0..chains {
        let op_b = load(
            seismic_codegen::MmaFragRole::B,
            MmaOperand::SmemTile {
                offset: b.add_u32(smem_b, b.const_u32(index * b_tile)),
                row_stride_bytes: b_row_stride,
                transpose: b_transposed,
                elem_dtype: spec.b,
            },
        )?;
        products.push((op_b, b.mma_zero(spec)?));
    }
    b.for_loop_u32(b.const_u32(0), iters, b.const_u32(1), None, |b, _| {
        for _ in 0..rounds {
            for (op_b, acc) in &mut products {
                let scales = if spec.is_block_scaled() {
                    let word = if spec.a == MatrixElem::NvFp4 {
                        0x3030_3030
                    } else {
                        0x7e7e_7e7e
                    };
                    Some(seismic_codegen::MmaScaleOperand::for_spec(
                        spec,
                        b.const_u32(word),
                        b.const_u32(word),
                    )?)
                } else {
                    None
                };
                *acc = b.mma_step(spec, &op_a, op_b, acc.clone(), scales)?;
            }
        }
        Ok(())
    })?;

    // One whole-group tensor operation produces one output tile.
    let subgroups_per_cta = matrix::owners(spec, block_threads, subgroup_size)
        .expect("matrix probe CTA geometry matches atom scope");
    let sg_global_id = if subgroups_per_cta == 1 {
        b.ctaid_x()
    } else {
        let sg_local = b.subgroup_id();
        b.add_u32(
            b.mul_u32(b.ctaid_x(), b.const_u32(subgroups_per_cta)),
            sg_local,
        )
    };
    let (rows, cols) = matrix::output_shape(spec, ptx);
    let elem = MatrixAtomSpec::elem_min_bytes(spec.acc);
    let tile_bytes = rows * cols * elem;
    let base = b.add_base_u64(
        dst,
        b.mul_wide_u32(sg_global_id, b.const_u32(tile_bytes * chains)),
    );
    for (index, (_, acc)) in products.iter().enumerate() {
        b.mma_store_global_masked(
            spec,
            acc,
            b.add_base_u64(base, b.const_u64(index as u64 * u64::from(tile_bytes))),
            b.const_u32(0),
            b.const_u64(u64::from(cols) * u64::from(elem)),
            b.const_u32(rows),
            b.const_u32(cols),
        )?;
    }
    Ok(())
}

/// Probe 6: Single-thread dependent pointer-chase across DRAM / unified memory.
/// ABI: `buf_0` = cyclic next-byte-offset array (`u32`), `buf_1` = tiny sink,
/// `word[0]` = `steps`, `word[1]` = `start_byte_off`.
/// Explicitly uses `subgroup_size = 1` (no subgroup pin on 1×1×1 block).
fn emit_mem_latency<B: SimtBuilder>(b: &B) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(1, 1));
    let chain = b.load_buf_base(0);
    let dst = b.load_buf_base(1);
    let steps = b.load_param_u32(0);
    let start_off = b.load_param_u32(1);

    let idx = b.alloc_u32(start_off);
    b.for_loop_u32(b.const_u32(0), steps, b.const_u32(1), None, |b, _| {
        let next = b.ld_global_u32(chain, idx, true);
        b.assign_u32(idx, next);
        Ok(())
    })?;
    b.st_global_u32(dst, b.const_u32(0), idx);
    Ok(())
}

// ---------------------------------------------------------------------------
// GPU Micro-Probe Runner (Metal / CUDA / Vulkan)
// ---------------------------------------------------------------------------

struct CompiledProbeSource {
    source: ProgramSource,
    entry: ProgramEntry,
}

enum PreparedBackendProgram {
    #[cfg(target_os = "macos")]
    Metal(seismic_native_target::Formed<Vec<seismic_metal::DirectPipeline>>),
    Cuda(seismic_native_target::Formed<seismic_cuda::direct::DirectModule>),
    #[cfg(not(target_os = "macos"))]
    Vulkan(seismic_native_target::Formed<seismic_vulkan::formation::DirectModule>),
}

/// Scoped RAII guard that temporarily staffs `DevicePrograms` with a bounded
/// host worker pool when none is currently installed, and unconditionally
/// restores `None` (joining worker threads) on drop.
struct CalibrationWorkersGuard<'a> {
    programs: &'a DevicePrograms,
    installed: bool,
    _workers: Option<Arc<seismic_native_target::workers::Workers>>,
}

impl<'a> CalibrationWorkersGuard<'a> {
    fn enter(programs: &'a DevicePrograms) -> Self {
        if matches!(programs, DevicePrograms::Cpu { .. }) || programs.workers().is_some() {
            return Self {
                programs,
                installed: false,
                _workers: None,
            };
        }
        let workers = Arc::new(seismic_native_target::workers::Workers::of_the_host());
        programs.staff(Some(Arc::clone(&workers)));
        Self {
            programs,
            installed: true,
            _workers: Some(workers),
        }
    }
}

impl Drop for CalibrationWorkersGuard<'_> {
    fn drop(&mut self) {
        if self.installed {
            self.programs.staff(None);
        }
    }
}

/// Snapshot of `DevicePrograms::programs_formed()` counters used to verify that
/// zero program re-formation occurs across GPU warmup and timed measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FormedProgramsSnapshot {
    programs: usize,
    compiles: u64,
    load_misses: u64,
}

impl FormedProgramsSnapshot {
    fn capture(programs: &DevicePrograms) -> Self {
        Self::from_formed(programs.programs_formed())
    }

    fn from_formed(formed: crate::formation::FormedPrograms) -> Self {
        Self {
            programs: formed.programs,
            compiles: formed.compiles,
            load_misses: formed.load_misses,
        }
    }

    fn check_zero_delta(self, after: Self, phase: &str) -> Result<(), String> {
        let d_programs = after.programs.saturating_sub(self.programs);
        let d_compiles = after.compiles.saturating_sub(self.compiles);
        let d_load_misses = after.load_misses.saturating_sub(self.load_misses);
        if d_programs != 0 || d_compiles != 0 || d_load_misses != 0 {
            return Err(format!(
                "unexpected program re-formation during {phase} warmup/measurement: \
                 delta programs={d_programs}, compiles={d_compiles}, load_misses={d_load_misses} \
                 (before={self:?}, after={after:?})"
            ));
        }
        Ok(())
    }

    fn assert_zero_delta(self, programs: &DevicePrograms, phase: &str) -> Result<(), String> {
        self.check_zero_delta(Self::capture(programs), phase)
    }
}

/// A GPU calibration probe that owns the strong backend `Formed<...>` handle
/// (keeping its `Arc<Compile>` live in `ProgramFormer::live` through warmup and
/// measurement) together with its `ProgramEntry` and diagnostic cold-form time.
///
/// `warmup_gpu` and `submit_gpu_batch` accept only `&PreparedGpuProbe` (never
/// `&CompiledProbeSource` or `&DevicePrograms`), making it structurally
/// unrepresentable to re-form a program inside any warmup or timed arm path.
struct PreparedGpuProbe {
    formed: PreparedBackendProgram,
    entry: ProgramEntry,
    /// Wall-clock seconds spent in the `form(...)` call that formed this probe
    /// (single or batch), measured strictly outside `warmup_gpu` and timed windows.
    cold_form_seconds: f64,
}

impl PreparedGpuProbe {
    fn cold_form_seconds(&self) -> f64 {
        self.cold_form_seconds
    }

    fn symbol(&self) -> &str {
        &self.entry.symbol
    }

    fn prepare_one(
        kind: &OpenedKind,
        programs: &DevicePrograms,
        probe: &CompiledProbeSource,
    ) -> Result<Self, ExecutionError> {
        let mut batch = Self::prepare_batch(kind, programs, std::slice::from_ref(probe))?;
        Ok(batch.pop().expect("single prepared GPU probe"))
    }

    fn prepare_batch(
        kind: &OpenedKind,
        programs: &DevicePrograms,
        probes: &[CompiledProbeSource],
    ) -> Result<Vec<Self>, ExecutionError> {
        if probes.is_empty() {
            return Ok(Vec::new());
        }
        let sources: Vec<ProgramSource> = probes.iter().map(|p| p.source.clone()).collect();
        let workers = (probes.len() > 1).then(|| CalibrationWorkersGuard::enter(programs));
        let form_start = std::time::Instant::now();
        let formed_programs: Vec<PreparedBackendProgram> = match (kind, programs) {
            #[cfg(target_os = "macos")]
            (OpenedKind::Metal(_), DevicePrograms::Metal { metal }) => metal
                .programs()
                .form(&sources)
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe form: {e}")))?
                .into_iter()
                .map(PreparedBackendProgram::Metal)
                .collect(),
            (OpenedKind::Cuda(_), DevicePrograms::Cuda { cuda_ptx, .. }) => cuda_ptx
                .programs()
                .form(&sources)
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe form: {e}")))?
                .into_iter()
                .map(PreparedBackendProgram::Cuda)
                .collect(),
            #[cfg(not(target_os = "macos"))]
            (OpenedKind::Vulkan(_), DevicePrograms::Vulkan { vulkan_spirv, .. }) => vulkan_spirv
                .programs()
                .form(&sources)
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe form: {e}")))?
                .into_iter()
                .map(PreparedBackendProgram::Vulkan)
                .collect(),
            _ => {
                drop(workers);
                return Err(ExecutionError::SubmissionFailed(
                    "mismatched OpenedKind and DevicePrograms during hardware probe preparation"
                        .into(),
                ));
            }
        };
        let cold_form_seconds = form_start.elapsed().as_secs_f64();
        drop(workers);
        assert_eq!(
            formed_programs.len(),
            probes.len(),
            "ProgramFormer::form must return one Formed handle per requested source"
        );
        tracing::debug!(
            count = probes.len(),
            cold_form_ms = cold_form_seconds * 1e3,
            "prepared GPU calibration probe batch"
        );
        Ok(formed_programs
            .into_iter()
            .zip(probes)
            .map(|(formed, probe)| Self {
                formed,
                entry: probe.entry.clone(),
                cold_form_seconds,
            })
            .collect())
    }
}

fn emit_probe_for_backend(
    device_spec: &DeviceSpec,
    symbol: &str,
    abi: DirectLaunchAbi,
    block_threads: u32,
    build_msl: impl FnOnce(&MslEmitter) -> Result<(), String>,
    build_ptx: impl FnOnce(&PtxEmitter) -> Result<(), String>,
    build_spirv: impl FnOnce(&SpirvEmitter) -> Result<(), String>,
) -> Result<CompiledProbeSource, String> {
    let entry_symbol = match device_spec.dialect_floor() {
        DialectVersionFloor::VulkanSpirv { .. } => "main".to_string(),
        _ => symbol.to_string(),
    };
    let entry = ProgramEntry {
        symbol: entry_symbol.clone(),
        group_size: Some([block_threads, 1, 1]),
        constants: Vec::new(),
    };
    let text = match device_spec.dialect_floor() {
        DialectVersionFloor::CudaPtx { .. } => {
            let ptx_target = PtxTarget::from_device_spec(device_spec)?;
            let emitter = PtxEmitter::new(ptx_target, symbol, abi);
            build_ptx(&emitter)?;
            emitter.try_finish_module()?.ptx
        }
        DialectVersionFloor::MetalMsl { .. } => {
            let emitter = MslEmitter::from_device_spec(device_spec, symbol, abi)?;
            build_msl(&emitter)?;
            emitter.try_finish()?
        }
        DialectVersionFloor::VulkanSpirv { .. } => {
            let spirv_target = SpirvTarget::from_device_spec(device_spec)?;
            let emitter = SpirvEmitter::new(spirv_target, "main", abi);
            build_spirv(&emitter)?;
            let module = emitter.try_finish()?;
            crate::compile_bridge::register_spirv_words(&module.words, module.subgroup_mode)
        }
        DialectVersionFloor::CpuIsa { .. } => return Err("CPU uses native probe runner".into()),
    };
    Ok(CompiledProbeSource {
        source: ProgramSource {
            text,
            entries: vec![entry.clone()],
        },
        entry,
    })
}

fn allocate_probe_buffer(
    kind: &OpenedKind,
    memory: &DeviceStores,
    candidates: &[u64],
) -> Result<(Arc<Allocation>, u64), ExecutionError> {
    let entry = memory.store(Contract::DeviceOnly).own();
    let kinds = memory.kinds(Contract::DeviceOnly);
    let mut last_err = None;
    for &bytes in candidates {
        let charge = crate::memory::AllocationCharge {
            entry: &entry,
            kinds,
        };
        match kind.allocate_contract(charge, bytes, 256, None) {
            Ok(alloc) => return Ok((alloc, bytes)),
            Err(err) if err.capacity_refusal().is_some() => last_err = Some(err),
            Err(err) => return Err(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        ExecutionError::SubmissionFailed("no candidate probe buffer size succeeded".into())
    }))
}

const STREAM_SEED: u32 = 0xA5A5_5A5B;
// Limit the transient host copy independently of the device-visible footprint.
const STAGING_BYTES: usize = 4 << 20;
fn stream_word(seed: u32, index: u32) -> u32 {
    seed.wrapping_add(index.wrapping_mul(0x9E37_79B9)) | 1
}

// Only capacity refusals are retryable. Drop all allocations on each failure.
fn admit_grid<T>(
    mut groups: u64,
    mut attempt: impl FnMut(u64) -> Result<T, ExecutionError>,
) -> Result<(u64, T), ExecutionError> {
    assert!(groups > 0);
    loop {
        match attempt(groups) {
            Ok(value) => return Ok((groups, value)),
            Err(err) if groups > 1 && err.capacity_refusal().is_some() => groups /= 2,
            Err(err) => return Err(err),
        }
    }
}

// Reserve simultaneously-live validation arrays in a single charge.
fn oracle_charge(
    memory: &DeviceStores,
    bytes: u64,
) -> Result<crate::memory::Charge, ExecutionError> {
    let entry = memory.host_store().own();
    let page =
        seismic_memory::host_page().map_err(|e| ExecutionError::AllocationFailed(e.to_string()))?;
    let change = entry.change();
    Ok(crate::memory::Charge::take(
        &change,
        &entry,
        bytes.next_multiple_of(page),
        crate::memory::Wiring::Pageable,
    )?)
}

fn host_scratch<T: Default + Clone>(
    memory: &DeviceStores,
    count: usize,
) -> Result<crate::memory::Backed<Vec<T>>, ExecutionError> {
    let page =
        seismic_memory::host_page().map_err(|e| ExecutionError::AllocationFailed(e.to_string()))?;
    let bytes = (count * std::mem::size_of::<T>()) as u64;
    crate::memory::Backed::take(
        &memory.host_store().own(),
        bytes.next_multiple_of(page),
        crate::memory::Wiring::Pageable,
        |_| {
            let mut data = Vec::new();
            data.try_reserve_exact(count)
                .map_err(|e| ExecutionError::AllocationFailed(e.to_string()))?;
            data.resize(count, T::default());
            Ok(data)
        },
    )
}

// Sum the arithmetic progression modulo 2^32. Setting the low bit
// adds one to every other word since the seed and increment are odd.
fn stream_prefix_checksum(words: u64) -> u32 {
    let indices = words * words.saturating_sub(1) / 2;
    STREAM_SEED
        .wrapping_mul(words as u32)
        .wrapping_add((indices as u32).wrapping_mul(0x9E37_79B9))
        .wrapping_add((words / 2) as u32)
}

/// Fill `alloc` with non-cancelling seeded `u32` words for streaming bandwidth
/// probing, returning the wrapping sum checksum of all initialized words.
fn init_stream_probe_buffer(
    alloc: &Allocation,
    bytes: u64,
    host: &mut [u8],
) -> Result<u32, ExecutionError> {
    let total = bytes as usize;
    for offset in (0..total).step_by(STAGING_BYTES) {
        let chunk = &mut host[..(total - offset).min(STAGING_BYTES)];
        for (i, slot) in chunk.chunks_exact_mut(4).enumerate() {
            slot.copy_from_slice(&stream_word(STREAM_SEED, (offset / 4 + i) as u32).to_le_bytes());
        }
        alloc.storage().write(offset as u64, chunk)?;
    }
    Ok(stream_prefix_checksum(bytes / 4))
}

/// Fill `alloc` with a 256-byte strided randomized single-cycle permutation
/// (Sattolo) of byte offsets for dependent pointer-chase latency probing.
/// Return the cycle so the host can verify each measured endpoint.
fn init_pointer_chase_buffer(
    alloc: &Allocation,
    bytes: u64,
    host: &mut [u8],
    perm: &mut [usize],
) -> Result<(), ExecutionError> {
    const STRIDE: usize = 256;
    let total = (bytes as usize) & !(STRIDE - 1);
    let nodes = total / STRIDE;
    if nodes < 2 {
        return Err(ExecutionError::SubmissionFailed(
            "insufficient chase geometry".into(),
        ));
    }
    assert_eq!(nodes, perm.len());
    for (i, x) in perm.iter_mut().enumerate() {
        *x = i;
    }
    cycle_swaps(nodes, 0x5EED_CAFE_BABE_1234, |i, j| perm.swap(i, j));
    for (i, nodes) in perm.chunks(STAGING_BYTES / STRIDE).enumerate() {
        let chunk = &mut host[..nodes.len() * STRIDE];
        for (slot, next) in chunk.chunks_exact_mut(STRIDE).zip(nodes) {
            slot[..4].copy_from_slice(&((*next * STRIDE) as u32).to_le_bytes());
        }
        alloc.storage().write((i * STAGING_BYTES) as u64, chunk)?;
    }
    Ok(())
}

fn pack_words(words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

const WARMUP_MIN_DISPATCHES: usize = 4;
/// Minimum guaranteed GPU device execution time (50 ms >= 20 ms Rev 32 floor) for DVFS pre-conditioning.
const WARMUP_MIN_DEVICE_SECONDS: f64 = 0.050;
const _: () = assert!(WARMUP_MIN_DISPATCHES >= 4 && WARMUP_MIN_DEVICE_SECONDS >= 0.020);
const WARMUP_TARGET_BATCH_SECONDS: f64 = 0.005;
const WARMUP_MAX_HOST_SAFETY: std::time::Duration = std::time::Duration::from_millis(500);
const WARMUP_MAX_BATCH_REPS: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq)]
struct WarmupStats {
    dispatches: usize,
    device_seconds: f64,
    host_seconds: f64,
    first_dispatch_host_seconds: f64,
    first_dispatch_device_seconds: f64,
}

/// Core device-time GPU warmup loop extracted over injectable submission and
/// host-deadline clocks.
///
/// Guarantees at least `WARMUP_MIN_DISPATCHES` (4) dispatches AND at least
/// `WARMUP_MIN_DEVICE_SECONDS` (50 ms) of accumulated device-reported GPU time.
/// Never silently returns `Ok` on a zero-timer or below-minimum device clock:
/// if the host safety deadline expires before the device-time threshold is met,
/// returns an explicit unresolved `Err` distinguishing first-dispatch host wait
/// from device execution time.
fn warmup_gpu_with(
    mut run_batch: impl FnMut(usize) -> Result<f64, String>,
    mut host_elapsed: impl FnMut() -> std::time::Duration,
) -> Result<WarmupStats, String> {
    let mut dispatches = 0usize;
    let mut device_seconds = 0.0_f64;
    let mut batch_reps = 1usize;
    let mut first_dispatch: Option<(f64, f64)> = None;
    while dispatches < WARMUP_MIN_DISPATCHES || device_seconds < WARMUP_MIN_DEVICE_SECONDS {
        let before_host = host_elapsed();
        let secs = run_batch(batch_reps)?;
        let after_host = host_elapsed();
        if !secs.is_finite() || secs < 0.0 {
            return Err(format!("invalid GPU warmup device duration {secs}"));
        }
        let (first_host, first_dev) = *first_dispatch.get_or_insert_with(|| {
            (
                after_host.saturating_sub(before_host).as_secs_f64(),
                secs,
            )
        });
        dispatches += batch_reps;
        device_seconds += secs;
        if dispatches >= WARMUP_MIN_DISPATCHES && device_seconds >= WARMUP_MIN_DEVICE_SECONDS {
            return Ok(WarmupStats {
                dispatches,
                device_seconds,
                host_seconds: after_host.as_secs_f64(),
                first_dispatch_host_seconds: first_host,
                first_dispatch_device_seconds: first_dev,
            });
        }
        if after_host >= WARMUP_MAX_HOST_SAFETY {
            return Err(format!(
                "unresolved GPU DVFS warmup: accumulated {:.3} ms device time across {dispatches} dispatches in {:.3} ms host time (first dispatch host_wait={:.3} ms, device={:.3} ms) before {:.0} ms host safety deadline (required >= {:.1} ms and >= {WARMUP_MIN_DISPATCHES} dispatches)",
                device_seconds * 1e3,
                after_host.as_secs_f64() * 1e3,
                first_host * 1e3,
                first_dev * 1e3,
                WARMUP_MAX_HOST_SAFETY.as_secs_f64() * 1e3,
                WARMUP_MIN_DEVICE_SECONDS * 1e3,
            ));
        }
        if secs < WARMUP_TARGET_BATCH_SECONDS {
            batch_reps = (batch_reps * 2).min(WARMUP_MAX_BATCH_REPS);
        }
    }
    let (first_host, first_dev) = first_dispatch.unwrap_or((0.0, 0.0));
    Ok(WarmupStats {
        dispatches,
        device_seconds,
        host_seconds: host_elapsed().as_secs_f64(),
        first_dispatch_host_seconds: first_host,
        first_dispatch_device_seconds: first_dev,
    })
}

/// Sustained GPU DVFS pre-conditioning burst driven by **device execution time**:
/// executes at least 4 dispatches AND accumulates at least 50 ms of actual
/// device-reported GPU execution time (`sub.device_seconds()`), never host sleep.
///
/// Accepts only a pre-formed `&PreparedGpuProbe` so cold formation is strictly
/// outside the host safety window and reported separately from first-dispatch
/// submit/wait and device time.
fn warmup_gpu(
    kind: &OpenedKind,
    probe: &PreparedGpuProbe,
    buffers: &[&Allocation],
    words: &[u64],
    groups: [u64; 3],
    threads: [u64; 3],
) -> Result<(), String> {
    let host_start = std::time::Instant::now();
    let res = warmup_gpu_with(
        |batch_reps| {
            let sub = submit_gpu_batch(
                kind,
                probe,
                &[buffers],
                false,
                words,
                groups,
                threads,
                batch_reps,
            )
            .map_err(|e| e.to_string())?;
            sub().map_err(|e| e.to_string())
        },
        || host_start.elapsed(),
    );
    match res {
        Ok(stats) => {
            tracing::debug!(
                probe = probe.symbol(),
                cold_form_ms = probe.cold_form_seconds() * 1e3,
                first_submit_wait_ms = stats.first_dispatch_host_seconds * 1e3,
                first_device_ms = stats.first_dispatch_device_seconds * 1e3,
                warmup_host_ms = stats.host_seconds * 1e3,
                warmup_device_ms = stats.device_seconds * 1e3,
                warmup_dispatches = stats.dispatches,
                "GPU probe warmup complete"
            );
            Ok(())
        }
        Err(err) => Err(format!(
            "{err} (probe={}, cold_form_ms={:.3})",
            probe.symbol(),
            probe.cold_form_seconds() * 1e3,
        )),
    }
}

/// Summary of a completed working-set GPU priming burst.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrimeSummary {
    pub dispatches: usize,
    pub device_seconds: f64,
    pub host_seconds: f64,
}

/// Single-authority fail-closed GPU working-set priming loop shared by
/// production `probe_gpu` (`prime_gpu_working_set`) and the production-equivalent
/// hold-out harness (`calibration_fresh_restore_drift`).
///
/// Enforces a minimum GPU activity and cache-priming floor (`>= 2` dispatches
/// and `>= 10 ms` of actual device-reported execution time) under a bounded
/// host wall-clock safety deadline (`250 ms`). Note: `10 ms` of GPU activity is
/// a minimum cache-priming and wakeup floor — not an independent hardware proof
/// of P0 boost-clock residency.
///
/// Fails closed (`Err`) on:
/// - any non-finite or non-positive measured duration (`!dt.is_finite() || dt <= 0.0`), OR
/// - host wall-clock deadline expiry before BOTH `dispatches >= 2` AND `device_seconds >= 10 ms`.
pub fn prime_gpu_working_set_with(
    mut dispatch_s: impl FnMut(usize) -> Result<f64, String>,
    mut host_elapsed: impl FnMut() -> std::time::Duration,
) -> Result<PrimeSummary, String> {
    const PRIME_MIN_DISPATCHES: usize = 2;
    const PRIME_MIN_DEVICE_SECONDS: f64 = 0.010;
    const PRIME_TARGET_BATCH_SECONDS: f64 = 0.002;
    const PRIME_MAX_HOST_WALL: std::time::Duration = std::time::Duration::from_millis(250);
    let mut dispatches = 0usize;
    let mut device_seconds = 0.0_f64;
    let mut batch_reps = 1usize;
    while dispatches < PRIME_MIN_DISPATCHES || device_seconds < PRIME_MIN_DEVICE_SECONDS {
        let elapsed_before = host_elapsed();
        if elapsed_before >= PRIME_MAX_HOST_WALL {
            return Err(format!(
                "unresolved GPU working-set prime: accumulated {:.3} ms device time across {dispatches} dispatches in {:.3} ms host time before {:.0} ms wall deadline (required >= {PRIME_MIN_DISPATCHES} dispatches and >= {:.1} ms device time)",
                device_seconds * 1e3,
                elapsed_before.as_secs_f64() * 1e3,
                PRIME_MAX_HOST_WALL.as_secs_f64() * 1e3,
                PRIME_MIN_DEVICE_SECONDS * 1e3,
            ));
        }
        let secs = dispatch_s(batch_reps)?;
        if !secs.is_finite() || secs <= 0.0 {
            return Err(format!(
                "invalid non-positive GPU prime device duration {secs} at batch_reps={batch_reps}"
            ));
        }
        dispatches += batch_reps;
        device_seconds += secs;
        let elapsed_after = host_elapsed();
        if dispatches >= PRIME_MIN_DISPATCHES && device_seconds >= PRIME_MIN_DEVICE_SECONDS {
            return Ok(PrimeSummary {
                dispatches,
                device_seconds,
                host_seconds: elapsed_after.as_secs_f64(),
            });
        }
        if elapsed_after >= PRIME_MAX_HOST_WALL {
            return Err(format!(
                "unresolved GPU working-set prime: accumulated {:.3} ms device time across {dispatches} dispatches in {:.3} ms host time before {:.0} ms wall deadline (required >= {PRIME_MIN_DISPATCHES} dispatches and >= {:.1} ms device time)",
                device_seconds * 1e3,
                elapsed_after.as_secs_f64() * 1e3,
                PRIME_MAX_HOST_WALL.as_secs_f64() * 1e3,
                PRIME_MIN_DEVICE_SECONDS * 1e3,
            ));
        }
        if secs < PRIME_TARGET_BATCH_SECONDS {
            batch_reps = (batch_reps * 2).min(WARMUP_MAX_BATCH_REPS);
        }
    }
    Ok(PrimeSummary {
        dispatches,
        device_seconds,
        host_seconds: host_elapsed().as_secs_f64(),
    })
}

/// Device-time working-set priming burst called immediately after CPU oracle
/// construction and before timed working-set passes, delegating to the
/// single-authority fail-closed [`prime_gpu_working_set_with`] loop.
#[allow(clippy::too_many_arguments)]
fn prime_gpu_working_set(
    kind: &OpenedKind,
    probe: &PreparedGpuProbe,
    buffers: &[&Allocation],
    words: &[u64],
    groups: [u64; 3],
    threads: [u64; 3],
) -> Result<PrimeSummary, String> {
    let host_start = std::time::Instant::now();
    prime_gpu_working_set_with(
        |batch_reps| {
            let sub = submit_gpu_batch(
                kind,
                probe,
                &[buffers],
                false,
                words,
                groups,
                threads,
                batch_reps,
            )
            .map_err(|e| e.to_string())?;
            sub().map_err(|e| e.to_string())
        },
        || host_start.elapsed(),
    )
}

/// Maximum base repetition multiplier applied inside one timed GPU batch for
/// fast scalar / matrix / issue probes before handing off to `protocol::windowed_series_certified`.
const MAX_GPU_ARM_REPS: u32 = 1024;
/// Conservative GPU event/command-buffer timer tick in nanoseconds (`1 us`).
const CONSERVATIVE_GPU_TICK_NS: u64 = 1_000;
/// Minimum contrast duration in known backend timer units (`>= 100` ticks
/// bounds quantization error on `t_long - t_short` to `<= 1%`).
const ARM_QUANTIZATION_TICKS: f64 = 100.0;
/// Target contrast duration in backend timer units during `resolve_gpu_arm_reps`
/// (`500` ticks = `5x` safety headroom above the `100`-tick certification bar
/// so minor thermal/clock jitter does not flip `includes_dispatch()`).
const ARM_RESOLVE_TARGET_TICKS: f64 = 500.0;
/// Minimum signal-to-spread ratio (`delta / replicate_err >= 20` bounds
/// replicate uncertainty on the contrast to `<= 5%`).
const ARM_REPLICATE_SNR: f64 = 20.0;
/// Target signal-to-spread ratio during `resolve_gpu_arm_reps` (`40x` = `2x`
/// safety headroom above the `20x` certification bar).
const ARM_RESOLVE_TARGET_SNR: f64 = 40.0;
/// Fraction of observed host-sync gap that a single long arm should reach so a
/// queued burst sustains high GPU duty cycle and avoids idle P8 downclocking.
const ARM_SYNC_DUTY_FACTOR: f64 = 0.25;

/// Typed reason why base arm repetition pre-scaling did not certify contrast.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum ArmRepsUnresolvedReason {
    ZeroDurationTie,
    SingleArmExceededReplicateBudget,
    NonPositiveContrastAtCap,
    BelowContrastFloorAtCap,
    ExceededScalingIterations,
}

/// Outcome of resolving base per-batch repetitions before `protocol::windowed_series_guarded`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
enum ResolvedArmReps {
    /// Contrast met BOTH the known backend timer-unit floor (`>= 100 * timer_unit_s`)
    /// AND the measured replicate-SNR floor (`>= 20 * replicate_err`) within the
    /// `WatchdogPolicy` budget.
    Resolved {
        base_reps: u32,
        observed_max_arm_s: f64,
        achieved_delta_s: f64,
        replicate_err_s: f64,
    },
    /// Hit `MAX_GPU_ARM_REPS` or the per-arm watchdog safety ceiling while
    /// contrast was still zero, tied, non-positive, or below the timer-unit /
    /// replicate-SNR floor.
    Unresolved {
        base_reps: u32,
        observed_max_arm_s: f64,
        achieved_delta_s: f64,
        replicate_err_s: f64,
        required_delta_s: f64,
        reason: ArmRepsUnresolvedReason,
    },
}

impl ResolvedArmReps {
    fn base_reps(self) -> u32 {
        match self {
            Self::Resolved { base_reps, .. } | Self::Unresolved { base_reps, .. } => base_reps,
        }
    }

    fn observed_max_arm_s(self) -> f64 {
        match self {
            Self::Resolved {
                observed_max_arm_s, ..
            }
            | Self::Unresolved {
                observed_max_arm_s, ..
            } => observed_max_arm_s,
        }
    }

    #[cfg(test)]
    fn is_resolved(self) -> bool {
        matches!(self, Self::Resolved { .. })
    }

    /// Validate that `base_reps * protocol_reps` stays within `WatchdogPolicy`'s
    /// single-arm ceiling BEFORE submitting a timed GPU batch.
    fn checked_total_reps(
        self,
        protocol_reps: u32,
        policy: protocol::WatchdogPolicy,
    ) -> Result<usize, String> {
        let base = self.base_reps();
        let total = base
            .checked_mul(protocol_reps)
            .ok_or_else(|| "GPU arm repetition overflow".to_string())?;
        if let Some(cap) = policy.cap_seconds() {
            let projected = self.observed_max_arm_s() * f64::from(protocol_reps);
            if projected > cap {
                return Err(format!(
                    "effective GPU arm batch ({base} * {protocol_reps} = {total} reps, projected {:.3}s) exceeds watchdog cap {:.3}s",
                    projected, cap
                ));
            }
        }
        Ok(total as usize)
    }
}

/// Strict half-range wrap horizon `2^(validBits - 1) * period` (in seconds)
/// for a Vulkan GPU timestamp counter. Any elapsed interval `>= half_range`
/// risks ambiguous counter wrap and must fail closed.
fn vulkan_timestamp_half_range_seconds(valid_bits: u32, period_ns: f64) -> Result<f64, String> {
    if valid_bits == 0 {
        return Err("Vulkan queue does not support timestamps (timestampValidBits == 0)".into());
    }
    if !period_ns.is_finite() || period_ns <= 0.0 {
        return Err(format!(
            "Vulkan device reported invalid timestamp_period ({period_ns} ns); cannot certify GPU timer resolution"
        ));
    }
    let bits = valid_bits.min(64);
    let half_range_s = 2.0_f64.powi((bits - 1) as i32) * (period_ns * 1e-9);
    if !half_range_s.is_finite() || half_range_s <= 0.0 {
        return Err(format!(
            "invalid Vulkan timestamp half-range ({half_range_s}s for {valid_bits}-bit, {period_ns} ns)"
        ));
    }
    Ok(half_range_s)
}

/// Fail closed if either the enclosing host duration or reported GPU device
/// duration reaches or exceeds `2^(validBits - 1) * period`.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn check_vulkan_timestamp_half_range(
    host_elapsed_s: f64,
    device_s: f64,
    half_range_s: f64,
    valid_bits: u32,
    period_ns: f64,
) -> Result<(), String> {
    if !host_elapsed_s.is_finite() || host_elapsed_s < 0.0 || host_elapsed_s >= half_range_s {
        return Err(format!(
            "Vulkan {valid_bits}-bit timestamp guard violated: host elapsed {host_elapsed_s:.6}s >= half-range {half_range_s:.6}s (2^({valid_bits}-1) * {period_ns} ns)"
        ));
    }
    if !device_s.is_finite() || device_s < 0.0 || device_s >= half_range_s {
        return Err(format!(
            "Vulkan {valid_bits}-bit timestamp guard violated: device elapsed {device_s:.6}s >= half-range {half_range_s:.6}s (2^({valid_bits}-1) * {period_ns} ns)"
        ));
    }
    Ok(())
}

/// Known documented device timer resolution for each GPU backend in nanoseconds:
/// - CUDA `cuEventElapsedTime`: 0.5–1.0 us hardware event tick -> conservative `1_000 ns`
/// - Metal `GPUStartTime`/`GPUEndTime`: conservative `1_000 ns`
/// - Vulkan `VkPhysicalDeviceLimits::timestampPeriod`: exact hardware period (ceiled),
///   floored at `1_000 ns`, failing closed when non-finite, `<= 0.0`, or `timestampValidBits == 0`
fn backend_timer_unit_ns(kind: &OpenedKind) -> Result<u64, String> {
    match kind {
        OpenedKind::Cuda(_) => Ok(CONSERVATIVE_GPU_TICK_NS),
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(_) => Ok(CONSERVATIVE_GPU_TICK_NS),
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            let limits = &opened.service().info().limits;
            let _ = vulkan_timestamp_half_range_seconds(
                limits.timestamp_valid_bits,
                limits.timestamp_period,
            )?;
            Ok((limits.timestamp_period.ceil() as u64).max(CONSERVATIVE_GPU_TICK_NS))
        }
        OpenedKind::Cpu(_) => Err("GPU arm repetition resolver called on CPU".into()),
    }
}

fn backend_timer_unit_seconds(kind: &OpenedKind) -> Result<f64, String> {
    Ok(backend_timer_unit_ns(kind)? as f64 * 1e-9)
}

/// Single-authority GPU contrast certification floor shared by
/// `protocol::windowed_series_certified`, `protocol::final_trial_certified`,
/// and `certified_paired_rate`.
fn gpu_contrast_floor(timer_unit_s: f64) -> protocol::ContrastFloor {
    protocol::ContrastFloor {
        timer_unit_s,
        min_ticks: ARM_QUANTIZATION_TICKS,
        min_snr: ARM_REPLICATE_SNR,
    }
}

/// Single-authority final-trial rate estimator shared by `gpu_scalar`, `matrix`
/// (`Observation::measured`), and `issue`, identical across fresh calibration
/// and cache restore.
///
/// Certifies a dispatch-free differential rate (`includes_dispatch == false`)
/// ONLY when the **actual final balanced trial** passes
/// [`protocol::Paired::is_certified`] against [`gpu_contrast_floor`]:
/// 1. Three strictly positive contrasts,
/// 2. Median actual batch contrast `delta >= 100 * timer_unit_s` (`<= 1%` timer quantization), AND
/// 3. Median actual batch contrast `delta >= 20 * contrast_half_spread` (`<= 5%` replicate spread).
///
/// Otherwise returns the inclusive achieved rate (`trial.achieved(...)`,
/// `includes_dispatch == true`) so sub-floor / noisy contrasts are never
/// misrepresented as dispatch-free differential measurements.
fn certified_paired_rate(
    trial: &protocol::Paired,
    work_per_iteration: f64,
    policy: protocol::WatchdogPolicy,
    timer_unit_s: f64,
) -> Result<SampledRate, String> {
    let floor = gpu_contrast_floor(timer_unit_s);
    if trial.is_certified(policy, Some(floor))? {
        if let Some(differential) = trial.differential(work_per_iteration, policy)? {
            return Ok(differential);
        }
    }
    trial.achieved(work_per_iteration, policy)
}

/// Watchdog-sound arm repetition resolver sharing `protocol::WatchdogPolicy`'s
/// exact preflight and stop authority on **every single `(short, long)` pair**
/// (initial preflight AND every replicate):
/// 1. For EVERY pair `0..4`, times `short` FIRST and checks BOTH `t_short <= cap`
///    AND `projected_long = t_short * (long_work / short_work) <= cap` BEFORE
///    submitting that pair's `long` arm (failing closed on first overrun).
/// 2. Times `long` and stops immediately if `t_long > cap`.
/// 3. Certifies [`ResolvedArmReps::Resolved`] ONLY when achieved contrast meets
///    BOTH the known backend timer-unit floor (`>= 100 * timer_unit_s`) AND the
///    measured replicate-SNR floor (`>= 20 * replicate_err`).
/// 4. Returns [`ResolvedArmReps::Unresolved`] with exact achieved contrast and
///    spread whenever `MAX_GPU_ARM_REPS` or the watchdog cap is reached before
///    both floors are met.
#[allow(clippy::too_many_arguments)]
fn resolve_gpu_arm_reps_with(
    short_work: u64,
    long_work: u64,
    policy: protocol::WatchdogPolicy,
    timer_unit_s: f64,
    mut probe_short: impl FnMut(u32) -> Result<(f64, f64), String>,
    mut probe_long: impl FnMut(u32) -> Result<(f64, f64), String>,
) -> Result<ResolvedArmReps, String> {
    policy.validate()?;
    if short_work == 0 || long_work <= short_work {
        return Err(format!(
            "invalid arm work span ({short_work}, {long_work})"
        ));
    }
    if !timer_unit_s.is_finite() || timer_unit_s <= 0.0 {
        return Err(format!("invalid backend timer unit {timer_unit_s}"));
    }
    let cap = policy.cap_seconds();
    let max_q = policy.max_queued();
    let per_arm_cap = cap
        .map(|c| c / (4.0 * max_q as f64))
        .unwrap_or(f64::INFINITY);
    let replicate_pair_cap = cap.map(|c| c / 4.0).unwrap_or(f64::INFINITY);
    let span_ratio = long_work as f64 / short_work as f64;
    let min_delta_quant = ARM_QUANTIZATION_TICKS * timer_unit_s;
    let mut reps = 1u32;

    let mut run_checked_pair =
        |reps: u32, pair_idx: usize| -> Result<(f64, f64, f64, f64), String> {
            let (sd, sh) = probe_short(reps)?;
            if !sd.is_finite() || sd < 0.0 {
                return Err(format!("invalid GPU short arm duration {sd}"));
            }
            if let Some(c) = cap {
                if sd > c {
                    return Err(format!(
                        "GPU arm pair {pair_idx} short ({:.3}s) exceeded watchdog cap {:.3}s at base_reps={reps}",
                        sd, c
                    ));
                }
                let projected_long = sd * span_ratio;
                if projected_long > c {
                    return Err(format!(
                        "GPU arm pair {pair_idx} projected long ({:.3}s = {:.3}s * {long_work}/{short_work}) exceeded watchdog cap {:.3}s before submitting long",
                        projected_long, sd, c
                    ));
                }
            }
            let (ld, lh) = probe_long(reps)?;
            if !ld.is_finite() || ld < 0.0 {
                return Err(format!("invalid GPU long arm duration {ld}"));
            }
            if let Some(c) = cap {
                if ld > c {
                    return Err(format!(
                        "GPU arm pair {pair_idx} long ({:.3}s) exceeded watchdog cap {:.3}s at base_reps={reps}",
                        ld, c
                    ));
                }
            }
            Ok((sd, sh, ld, lh))
        };

    for _ in 0..16 {
        // Pair 0 preflight (short -> projected long check -> long).
        let (s0, sh0, l0, lh0) = run_checked_pair(reps, 0)?;
        let mut running_ub = s0.max(l0);

        // If either preflight arm tied at exact 0.0, escalate immediately without
        // wasting 3 more pairs (or surface Unresolved if at cap / MAX_GPU_ARM_REPS).
        if s0 == 0.0 || l0 == 0.0 {
            let can_double = reps < MAX_GPU_ARM_REPS
                && (running_ub == 0.0 || running_ub * 2.0 <= per_arm_cap);
            if can_double {
                reps = reps.saturating_mul(2).min(MAX_GPU_ARM_REPS);
                continue;
            }
            return Ok(ResolvedArmReps::Unresolved {
                base_reps: reps,
                observed_max_arm_s: running_ub,
                achieved_delta_s: l0 - s0,
                replicate_err_s: 0.0,
                required_delta_s: min_delta_quant,
                reason: ArmRepsUnresolvedReason::ZeroDurationTie,
            });
        }

        // If a single arm is already too close to the watchdog ceiling to safely
        // collect 3 more replicate pairs, stop immediately and surface Unresolved
        // (never falsely certifying Resolved without replicate spread evidence).
        if running_ub > replicate_pair_cap {
            return Ok(ResolvedArmReps::Unresolved {
                base_reps: reps,
                observed_max_arm_s: running_ub,
                achieved_delta_s: l0 - s0,
                replicate_err_s: f64::NAN,
                required_delta_s: min_delta_quant,
                reason: ArmRepsUnresolvedReason::SingleArmExceededReplicateBudget,
            });
        }

        // Collect 3 more interleaved (short, long) replicates, enforcing the exact
        // same WatchdogPolicy preflight (short + projected long <= cap) on EVERY pair!
        let mut s_dev = [s0, 0.0, 0.0, 0.0];
        let mut l_dev = [l0, 0.0, 0.0, 0.0];
        let mut sync_gaps = [
            (sh0 - s0).max(0.0),
            (lh0 - l0).max(0.0),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        for i in 1..4 {
            let (sd, sh, ld, lh) = run_checked_pair(reps, i)?;
            running_ub = running_ub.max(sd).max(ld);
            s_dev[i] = sd;
            l_dev[i] = ld;
            sync_gaps[2 * i] = (sh - sd).max(0.0);
            sync_gaps[2 * i + 1] = (lh - ld).max(0.0);
        }

        let mut s_sorted = s_dev;
        let mut l_sorted = l_dev;
        let med_short = median_f64(&mut s_sorted);
        let med_long = median_f64(&mut l_sorted);
        let med_sync = median_f64(&mut sync_gaps);
        let delta = med_long - med_short;
        let spread_s = s_sorted[3] - s_sorted[0];
        let spread_l = l_sorted[3] - l_sorted[0];
        let replicate_err = 0.5 * (spread_s + spread_l);
        let min_delta_noise = ARM_REPLICATE_SNR * replicate_err;
        let required_delta = min_delta_quant.max(min_delta_noise);
        let target_delta = (ARM_RESOLVE_TARGET_TICKS * timer_unit_s)
            .max(ARM_RESOLVE_TARGET_SNR * replicate_err);

        let has_zero = s_sorted[0] == 0.0 || l_sorted[0] == 0.0;
        let contrast_proven = !has_zero && delta >= required_delta;
        let headroom_satisfied = !has_zero && delta >= target_delta;
        let min_long = ARM_SYNC_DUTY_FACTOR * med_sync;
        let duty_satisfied = med_long >= min_long;

        if headroom_satisfied && duty_satisfied {
            return Ok(ResolvedArmReps::Resolved {
                base_reps: reps,
                observed_max_arm_s: running_ub,
                achieved_delta_s: delta,
                replicate_err_s: replicate_err,
            });
        }

        let mult_needed: f64 = if has_zero || delta <= 0.0 {
            2.0
        } else {
            let mult_c = if delta < target_delta {
                (target_delta / delta).ceil()
            } else {
                1.0
            };
            let mult_d = if med_long < min_long {
                (min_long / med_long).ceil()
            } else {
                1.0
            };
            mult_c.max(mult_d)
        };

        let desired_factor = (mult_needed.min(f64::from(MAX_GPU_ARM_REPS)) as u32)
            .max(2)
            .next_power_of_two();
        let mut factor = desired_factor;
        while factor > 1 {
            let candidate = reps.saturating_mul(factor);
            let projected = running_ub * f64::from(factor);
            if candidate <= MAX_GPU_ARM_REPS && (running_ub == 0.0 || projected <= per_arm_cap) {
                break;
            }
            factor /= 2;
        }
        if factor <= 1 {
            return Ok(if contrast_proven {
                // Both timer-unit AND replicate-SNR contrast criteria are met;
                // only duty-cycle target was capped by the watchdog safety ceiling.
                ResolvedArmReps::Resolved {
                    base_reps: reps,
                    observed_max_arm_s: running_ub,
                    achieved_delta_s: delta,
                    replicate_err_s: replicate_err,
                }
            } else {
                let reason = if has_zero {
                    ArmRepsUnresolvedReason::ZeroDurationTie
                } else if delta <= 0.0 {
                    ArmRepsUnresolvedReason::NonPositiveContrastAtCap
                } else {
                    ArmRepsUnresolvedReason::BelowContrastFloorAtCap
                };
                ResolvedArmReps::Unresolved {
                    base_reps: reps,
                    observed_max_arm_s: running_ub,
                    achieved_delta_s: delta,
                    replicate_err_s: replicate_err,
                    required_delta_s: required_delta,
                    reason,
                }
            });
        }
        reps = reps.saturating_mul(factor).min(MAX_GPU_ARM_REPS);
    }

    Ok(ResolvedArmReps::Unresolved {
        base_reps: reps,
        observed_max_arm_s: 0.0,
        achieved_delta_s: 0.0,
        replicate_err_s: 0.0,
        required_delta_s: min_delta_quant,
        reason: ArmRepsUnresolvedReason::ExceededScalingIterations,
    })
}

/// Resolve base per-batch repetitions for a warmed-up GPU probe kernel under
/// `protocol::WatchdogPolicy` and the backend's documented timer unit.
/// Shared single owner for `gpu_scalar` and `matrix`.
#[allow(clippy::too_many_arguments)]
fn resolve_gpu_arm_reps(
    kind: &OpenedKind,
    probe: &PreparedGpuProbe,
    buffers: &[&Allocation],
    short_work: u64,
    long_work: u64,
    short_words: &[u64],
    long_words: &[u64],
    groups: [u64; 3],
    threads: [u64; 3],
    max_queued: usize,
) -> Result<ResolvedArmReps, String> {
    let policy = protocol::WatchdogPolicy::gpu_chunk_cap(max_queued)?;
    let timer_unit_s = backend_timer_unit_seconds(kind)?;
    let run = |words: &[u64], reps: u32| -> Result<(f64, f64), String> {
        let host_start = std::time::Instant::now();
        let sub = submit_gpu_batch(
            kind,
            probe,
            &[buffers],
            false,
            words,
            groups,
            threads,
            reps as usize,
        )
        .map_err(|e| e.to_string())?;
        let dev_s = sub().map_err(|e| e.to_string())?;
        let host_s = host_start.elapsed().as_secs_f64();
        Ok((dev_s, host_s))
    };
    let resolved = resolve_gpu_arm_reps_with(
        short_work,
        long_work,
        policy,
        timer_unit_s,
        |r| run(short_words, r),
        |r| run(long_words, r),
    )?;
    tracing::debug!(
        probe = probe.symbol(),
        resolved = ?resolved,
        timer_unit_us = timer_unit_s * 1e6,
        max_queued,
        "resolved GPU arm repetition count"
    );
    Ok(resolved)
}

/// Drain every already-enqueued GPU submission handle before returning, even
/// when an earlier enqueue or completion failed, so no in-flight GPU work is
/// ever left dangling on an error path.
fn drain_pending(pending: Vec<GpuSample>, first_err: Option<String>) -> Result<Vec<f64>, String> {
    let mut err = first_err;
    let mut results = Vec::with_capacity(pending.len());
    for sample in pending {
        match sample() {
            Ok(secs) => results.push(secs),
            Err(e) => {
                if err.is_none() {
                    err = Some(e.to_string());
                }
            }
        }
    }
    match err {
        Some(e) => Err(e),
        None => Ok(results),
    }
}

/// Back-to-back queued GPU arm submission with zero inter-arm host sync gaps.
///
/// For each chunk of up to `sinks.len().min(protocol::WINDOW_ARMS)` arms
/// (pre-budgeted by `protocol::windowed_series_guarded`):
/// 1. Pre-poison every disjoint destination sink in the chunk.
/// 2. Enqueue every arm's independent observed submission back-to-back.
/// 3. Drain ALL enqueued submissions unconditionally (even on partial enqueue
///    or mid-chunk failure so no GPU work is ever left in-flight).
/// 4. Verify every disjoint destination sink after all GPU work has completed.
pub(super) fn queued_gpu_window<S>(
    state: &mut S,
    sinks: &[Arc<Allocation>],
    plan: &[u64],
    times: &mut [f64],
    mut poison: impl FnMut(&mut S, u64, &Allocation) -> Result<(), String>,
    mut enqueue: impl FnMut(u64, &Arc<Allocation>) -> Result<GpuSample, String>,
    mut verify: impl FnMut(&mut S, u64, &Allocation) -> Result<(), String>,
) -> Result<(), String> {
    assert!(!sinks.is_empty());
    assert_eq!(plan.len(), times.len());
    let max_chunk = sinks.len().min(protocol::WINDOW_ARMS);
    for (arms, slots) in plan.chunks(max_chunk).zip(times.chunks_mut(max_chunk)) {
        let chunk_sinks = &sinks[..arms.len()];
        for (&arg, sink) in arms.iter().zip(chunk_sinks) {
            poison(state, arg, sink)?;
        }
        let mut pending = Vec::with_capacity(arms.len());
        let mut enqueue_err = None;
        for (&arg, sink) in arms.iter().zip(chunk_sinks) {
            match enqueue(arg, sink) {
                Ok(sample) => pending.push(sample),
                Err(e) => {
                    enqueue_err = Some(e);
                    break;
                }
            }
        }
        let drained = drain_pending(pending, enqueue_err)?;
        slots.copy_from_slice(&drained);
        for (&arg, sink) in arms.iter().zip(chunk_sinks) {
            verify(state, arg, sink)?;
        }
    }
    Ok(())
}

type GpuSample = Box<dyn Fn() -> Result<f64, ExecutionError>>;

/// Each repetition submits the entire rotation in a single observed batch.
/// A measurement session already supplies its own lead before each sample.
///
/// Accepts only a pre-formed `&PreparedGpuProbe` so program formation cannot
/// occur inside any warmup or timed GPU arm path.
#[allow(clippy::too_many_arguments)]
fn submit_gpu_batch(
    kind: &OpenedKind,
    probe: &PreparedGpuProbe,
    rotations: &[&[&Allocation]],
    warmup: bool,
    words: &[u64],
    groups: [u64; 3],
    threads: [u64; 3],
    reps: usize,
) -> Result<GpuSample, ExecutionError> {
    let word_bytes = pack_words(words);
    match (kind, &probe.formed) {
        #[cfg(target_os = "macos")]
        (OpenedKind::Metal(opened), PreparedBackendProgram::Metal(formed)) => {
            let (pipelines, idx) = formed.program(&probe.entry);
            let pipeline = &pipelines[idx];
            let typed: Vec<Vec<(&seismic_metal::MetalBuffer, u64)>> = rotations
                .iter()
                .map(|buffers| {
                    buffers
                        .iter()
                        .map(|a| (crate::backends::metal_buffer(a), 0u64))
                        .collect()
                })
                .collect();
            let launch = |index: usize| seismic_metal::DirectLaunch {
                pipeline,
                buffers: &typed[index],
                words: &word_bytes,
                scalar_results: None,
                threadgroups: groups,
                grid: None,
                threads_per_threadgroup: threads,
                threadgroup_bytes: 0,
            };
            if warmup {
                let mut warm = seismic_metal::DirectBatch::new(opened.service())?;
                warm.encode(&launch(0))?;
                warm.commit().finish()?;
            }

            // Measured batch (`observed` uses GPU timestamps).
            let mut batch = seismic_metal::DirectBatch::observed(opened.service())?;
            for _ in 0..reps {
                for index in 0..typed.len() {
                    batch.encode(&launch(index))?;
                }
            }
            let sub = batch.commit();
            Ok(Box::new(move || {
                sub.finish()?;
                sub.device_seconds()
            }))
        }
        (OpenedKind::Cuda(opened), PreparedBackendProgram::Cuda(formed)) => {
            let (module, function) = formed.program(&probe.entry);
            let typed: Vec<Vec<(&seismic_cuda::Buffer, u64)>> = rotations
                .iter()
                .map(|buffers| {
                    buffers
                        .iter()
                        .map(|a| (crate::backends::cuda_buffer(a), 0u64))
                        .collect()
                })
                .collect();
            let launch = |index: usize| seismic_cuda::direct::DirectLaunch {
                module,
                function,
                buffers: &typed[index],
                words: &word_bytes,
                scalar_results: None,
                grid: groups,
                block: threads,
                shared_bytes: 0,
            };
            if warmup {
                let mut warm = seismic_cuda::direct::DirectBatch::unobserved(
                    opened.service(),
                    seismic_cuda::NativeStream::Compute,
                )?;
                warm.launch(&launch(0))?;
                warm.commit()?.finish()?;
            }
            let mut batch = seismic_cuda::direct::DirectBatch::new(
                opened.service(),
                seismic_cuda::NativeStream::Compute,
            )?;
            for _ in 0..reps {
                for index in 0..typed.len() {
                    batch.launch(&launch(index))?;
                }
            }
            let sub = batch.commit()?;
            Ok(Box::new(move || {
                sub.finish()?;
                sub.device_seconds()
            }))
        }
        #[cfg(not(target_os = "macos"))]
        (OpenedKind::Vulkan(opened), PreparedBackendProgram::Vulkan(formed)) => {
            let (module, function) = formed.program(&probe.entry);
            let typed: Vec<Vec<(&seismic_vulkan::Buffer, u64)>> = rotations
                .iter()
                .map(|buffers| {
                    buffers
                        .iter()
                        .map(|a| (crate::backends::vulkan_buffer(a), 0u64))
                        .collect()
                })
                .collect();
            let launch = |index: usize| seismic_vulkan::direct::DirectLaunch {
                module,
                function,
                buffers: &typed[index],
                words: &word_bytes,
                scalar_results: None,
                groups,
                grid: None,
            };
            if warmup {
                let mut warm = seismic_vulkan::direct::DirectBatch::unmeasured(opened.service())?;
                warm.launch(&launch(0))?;
                warm.commit()?.finish()?;
            }
            let limits = &opened.service().info().limits;
            let valid_bits = limits.timestamp_valid_bits;
            let period_ns = limits.timestamp_period;
            let half_range_s = vulkan_timestamp_half_range_seconds(valid_bits, period_ns)
                .map_err(ExecutionError::SubmissionFailed)?;
            let mut batch = seismic_vulkan::direct::DirectBatch::new(opened.service())?;
            for _ in 0..reps {
                for index in 0..typed.len() {
                    batch.launch(&launch(index))?;
                }
            }
            let submitted_at = std::time::Instant::now();
            let sub = batch.commit()?;
            Ok(Box::new(move || {
                sub.finish()?;
                let host_elapsed_s = submitted_at.elapsed().as_secs_f64();
                let device_s = sub.device_seconds()?;
                check_vulkan_timestamp_half_range(
                    host_elapsed_s,
                    device_s,
                    half_range_s,
                    valid_bits,
                    period_ns,
                )
                .map_err(ExecutionError::SubmissionFailed)?;
                Ok(device_s)
            }))
        }
        _ => Err(ExecutionError::SubmissionFailed(
            "mismatched OpenedKind and PreparedGpuProbe during hardware probe".into(),
        )),
    }
}

fn probe_gpu(
    kind: &OpenedKind,
    programs: &DevicePrograms,
    memory: &DeviceStores,
    props: &DeviceProperties,
    cache: CacheSize,
    device_spec: &DeviceSpec,
) -> Result<HardwareProfile, ExecutionError> {
    let raw_units = match props {
        DeviceProperties::Cuda(p) => p.units.get(),
        DeviceProperties::Vulkan(p) => p.units.get(),
        DeviceProperties::Metal(p) => p.units.get(),
        DeviceProperties::Cpu(p) => p.units.get(),
    };
    let num_sms = u32::try_from(raw_units).unwrap_or(1).max(1);
    let subgroup_size = device_spec.capabilities().subgroup.fixed_width_or_scalar();
    let limits = device_spec.limits();
    let max_block = limits.max_threads_per_cta.min(limits.max_local_size[0]);
    let block_threads = 256u32.max(subgroup_size).min(max_block) / subgroup_size * subgroup_size;
    if block_threads == 0 {
        return Err(ExecutionError::SubmissionFailed(
            "no legal full-width probe block".into(),
        ));
    }
    let reported_l2 = cache.bytes;
    let l2_hint = if reported_l2 > 0 {
        reported_l2
    } else {
        (u64::from(num_sms) * 1024 * 1024).clamp(4 * 1024 * 1024, 64 * 1024 * 1024)
    };

    // The actual allocation determines which tiers can be measured. A small
    // allocation can still serve the other probes after stream qualification
    // declines it. Never infer a working set from the preferred size.
    let desired_stream = (l2_hint.saturating_mul(4)).clamp(32 * 1024 * 1024, 256 * 1024 * 1024);
    let sizes = std::iter::successors(Some(desired_stream & !4095), |bytes| {
        Some((bytes / 2) & !4095)
    })
    .take_while(|bytes| *bytes >= 65536)
    .collect::<Vec<_>>();
    let desired_ctas = u64::from(num_sms)
        .saturating_mul(8)
        .max(32)
        .min(u64::from(limits.max_grid_dim[0]));
    let thread_sink_bytes = desired_ctas
        .saturating_mul(u64::from(block_threads))
        .saturating_mul(4);
    let probes = matrix::probes(device_spec);
    let mma_sink_bytes = probes
        .iter()
        .map(|probe| desired_ctas.saturating_mul(probe.bytes_per_cta()))
        .max()
        .unwrap_or(0);
    let desired_sink_bytes = thread_sink_bytes.max(mma_sink_bytes).max(65536);
    // Admit simultaneous buffers together. Failed attempts release their
    // charges before the next smaller footprint or grid is tried.
    let minimum_sink = probes
        .iter()
        .map(|p| p.bytes_per_cta())
        .max()
        .unwrap_or(0)
        .max(4096);
    let mut sink_bytes = desired_sink_bytes;
    let (sink_buf, extra_stream_sinks, big_buf, big_bytes, mut stage, mut cycle, read_charge) = loop {
        let attempt = (|| {
            let sink = allocate_probe_buffer(kind, memory, &[sink_bytes])?.0;
            let mut candidates = sizes.iter().copied().peekable();
            while let Some(bytes) = candidates.next() {
                let trial = (|| {
                    let stage = host_scratch::<u8>(memory, STAGING_BYTES.min(bytes as usize))?;
                    let cycle = host_scratch::<usize>(memory, bytes as usize / 256)?;
                    let big = allocate_probe_buffer(kind, memory, &[bytes])?.0;
                    let output = sink_bytes
                        .min(desired_ctas * u64::from(block_threads) * 4)
                        .min(bytes / 8);
                    let mut extra_sinks = Vec::with_capacity(protocol::WINDOW_ARMS - 1);
                    for _ in 1..protocol::WINDOW_ARMS {
                        extra_sinks
                            .push(allocate_probe_buffer(kind, memory, &[output.max(4096)])?.0);
                    }
                    let windows = 2 + traversal::read_passes(1, bytes).len() as u64;
                    let charge = oracle_charge(memory, 3 * output * windows)?;
                    Ok::<_, ExecutionError>((extra_sinks, big, stage, cycle, charge))
                })();
                match trial {
                    Ok((extra_sinks, big, stage, cycle, charge)) => {
                        return Ok((sink, extra_sinks, big, bytes, stage, cycle, charge));
                    }
                    Err(e) if candidates.peek().is_none() || e.capacity_refusal().is_none() => {
                        return Err(e);
                    }
                    Err(_) => continue,
                }
            }
            unreachable!("sweep always includes 64 KiB")
        })();
        match attempt {
            Ok(buffers) => break buffers,
            Err(e) if sink_bytes > minimum_sink && e.capacity_refusal().is_some() => {
                sink_bytes = (sink_bytes / 2).max(minimum_sink)
            }
            Err(e) => return Err(e),
        }
    };
    let max_thread_ctas = (sink_bytes / (u64::from(block_threads) * 4)).max(1);

    // Emit all core and matrix probes up front and form them together in one
    // bounded parallel batch, holding the strong `PreparedGpuProbe` handles
    // alive through every warmup and measurement arm in `probe_gpu`.
    let launch_source = emit_probe_for_backend(
        device_spec,
        "seismic_probe_launch",
        DirectLaunchAbi::new(0, 0),
        1,
        |b| emit_launch_overhead(b),
        |b| emit_launch_overhead(b),
        |b| emit_launch_overhead(b),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    // Use normal cached global loads (`streaming = false`, `EVICT_NORMAL`) for
    // the primed working-set hierarchy (`working_set_reads`) and resident L2
    // probe: on SM120, `L2::evict_first` cannot evict `EVICT_NORMAL` lines left
    // behind by chunked HtoD buffer initialization, artificially halving
    // effective L2 capacity across `40..96 MiB`, whereas `EVICT_NORMAL` cleanly
    // caches `<= L2` working sets and spills `> L2` footprints to DRAM via LRU.
    let stream_ctas = desired_ctas
        .min(max_thread_ctas)
        .min(big_bytes / (32 * u64::from(block_threads)));
    let stream_threads = stream_ctas * u64::from(block_threads);
    let stream_source = emit_probe_for_backend(
        device_spec,
        "seismic_probe_stream_bw",
        DirectLaunchAbi::new(2, 3),
        block_threads,
        |b| emit_stream_bw(b, block_threads, subgroup_size, false),
        |b| emit_stream_bw(b, block_threads, subgroup_size, false),
        |b| emit_stream_bw(b, block_threads, subgroup_size, false),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let l2_ws_bytes = ((l2_hint / 4).clamp(4096, 2 * 1024 * 1024).min(big_bytes)) & !15;
    let l2_vec4s = (l2_ws_bytes / 16).max(1);

    let fma_source = emit_probe_for_backend(
        device_spec,
        "seismic_probe_vec_fma",
        DirectLaunchAbi::new(1, 4),
        block_threads,
        |b| emit_vec_fma(b, block_threads, subgroup_size, FMA_CHAINS),
        |b| emit_vec_fma(b, block_threads, subgroup_size, FMA_CHAINS),
        |b| emit_vec_fma(b, block_threads, subgroup_size, FMA_CHAINS),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let chase_source = emit_probe_for_backend(
        device_spec,
        "seismic_probe_mem_lat",
        DirectLaunchAbi::new(2, 2),
        1,
        |b| emit_mem_latency(b),
        |b| emit_mem_latency(b),
        |b| emit_mem_latency(b),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let mut all_sources = Vec::with_capacity(4 + probes.len());
    all_sources.push(launch_source);
    all_sources.push(stream_source);
    all_sources.push(fma_source);
    all_sources.push(chase_source);
    for probe in &probes {
        all_sources.push(probe.emit(device_spec).map_err(|reason| {
            ExecutionError::SubmissionFailed(format!("matrix probe {probe:?}: {reason}"))
        })?);
    }
    let mut prepared = PreparedGpuProbe::prepare_batch(kind, programs, &all_sources)?;
    let formed_after_prepare = FormedProgramsSnapshot::capture(programs);
    let matrix_prepared = prepared.split_off(4);
    let [launch_probe, stream_probe, fma_probe, chase_probe]: [PreparedGpuProbe; 4] =
        prepared
            .try_into()
            .ok()
            .expect("four prepared core GPU probes");

    // Sustained DVFS warmup before empty launch measurement.
    let fma_warm_words = [
        VECTOR_SHORT,
        u64::from(PROBE_FMA_SEED_A.to_bits()),
        u64::from(PROBE_FMA_SEED_C.to_bits()),
        u64::from(PROBE_FMA_SEED_X0.to_bits()),
    ];
    warmup_gpu(
        kind,
        &fma_probe,
        &[sink_buf.as_ref()],
        &fma_warm_words,
        [stream_ctas.max(1), 1, 1],
        [u64::from(block_threads), 1, 1],
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    // The empty dispatch deliberately has no memory dependency. Its only
    // witness is completion of the submitted batch. Enqueue all arms in each
    // window back-to-back without inter-arm host sync gaps.
    let launch_trials = protocol::windowed_series_guarded(
        SHORT_BATCH,
        LONG_BATCHES,
        protocol::WINDOW_ARMS,
        |plan, reps, times| {
            let mut pending = Vec::with_capacity(plan.len());
            let mut enqueue_err = None;
            for &count in plan {
                let total_reps = match usize::try_from(count)
                    .ok()
                    .and_then(|c| c.checked_mul(reps as usize))
                {
                    Some(v) => v,
                    None => {
                        enqueue_err = Some("launch batch count overflow".to_string());
                        break;
                    }
                };
                match submit_gpu_batch(
                    kind,
                    &launch_probe,
                    &[&[]],
                    false,
                    &[],
                    [1, 1, 1],
                    [1, 1, 1],
                    total_reps,
                ) {
                    Ok(sample) => pending.push(sample),
                    Err(err) => {
                        enqueue_err = Some(err.to_string());
                        break;
                    }
                }
            }
            let drained = drain_pending(pending, enqueue_err)?;
            times.copy_from_slice(&drained);
            Ok(())
        },
    )
    .map_err(ExecutionError::SubmissionFailed)?;
    let launch_policy = protocol::WatchdogPolicy::gpu_full_window();
    let launch_overhead_us = protocol::final_trial(
        &launch_trials,
        SHORT_BATCH,
        LONG_BATCHES,
        launch_policy,
    )
    .and_then(|t| t.launch_rate(launch_policy))
    .map_err(ExecutionError::SubmissionFailed)?
    .nominal()
        / 1e3;

    // The warmup, measured passes and working-set controls have identical
    // grids. Every lane contributes one checksum, verified after timing.
    init_stream_probe_buffer(&big_buf, big_bytes, &mut stage)?;
    // Re-warm GPU DVFS clocks after the host->device stream buffer upload so
    // the working-set sweep starts at steady-state boost clocks rather than
    // idle P8.
    warmup_gpu(
        kind,
        &stream_probe,
        &[&big_buf, &sink_buf],
        &[big_bytes / 16, 1, stream_threads],
        [stream_ctas, 1, 1],
        [u64::from(block_threads), 1, 1],
    )
    .map_err(ExecutionError::SubmissionFailed)?;
    let mut working_set_reads = Vec::new();
    let mut traversal_trials = Vec::new();
    let stream_sink_len = stream_threads as usize * 4;
    let mut stream_sinks = Vec::with_capacity(protocol::WINDOW_ARMS);
    stream_sinks.push(sink_buf.clone());
    stream_sinks.extend(extra_stream_sinks);
    debug_assert_eq!(stream_sinks.len(), protocol::WINDOW_ARMS);

    let sample_five_reads = |probe: &PreparedGpuProbe,
                             bytes: u64,
                             oracle: &mut CheckedOutput|
     -> Result<[f64; 5], String> {
        // Prime `[0..bytes)` and hold steady-state P0 GPU clocks AFTER CPU
        // oracle construction, then enqueue all 5 independently observed
        // single-pass reads back-to-back into disjoint sinks with zero host
        // sync/verify idle gap between passes.
        prime_gpu_working_set(
            kind,
            probe,
            &[&big_buf, &sink_buf],
            &[bytes / 16, 1, stream_threads],
            [stream_ctas, 1, 1],
            [u64::from(block_threads), 1, 1],
        )?;
        let plan = [1u64; 5];
        let mut times = [0.0f64; 5];
        queued_gpu_window(
            oracle,
            &stream_sinks[..5],
            &plan,
            &mut times,
            |oracle, _, dst| oracle.poison(dst, stream_sink_len),
            |passes, dst| {
                submit_gpu_batch(
                    kind,
                    probe,
                    &[&[&big_buf, dst.as_ref()]],
                    false,
                    &[bytes / 16, passes, stream_threads],
                    [stream_ctas, 1, 1],
                    [u64::from(block_threads), 1, 1],
                    1,
                )
                .map_err(|e| e.to_string())
            },
            |oracle, _, dst| oracle.verify(dst, stream_sink_len),
        )?;
        for &seconds in &times {
            if !(seconds > 0. && seconds.is_finite()) {
                return Err(format!("invalid grid read duration {seconds}"));
            }
        }
        Ok(times)
    };
    let series = |probe: &PreparedGpuProbe, bytes: u64, short: u64, longs: &[u64]| {
        // Precompute all read oracles before priming and timing.
        let mut outputs = std::collections::BTreeMap::new();
        for &passes in std::iter::once(&short).chain(longs) {
            outputs.insert(
                passes,
                CheckedOutput::new(traversal::read_output(
                    bytes,
                    stream_threads,
                    block_threads,
                    passes,
                )),
            );
        }
        // Re-hold GPU clocks and prime `[0..bytes)` after CPU oracle construction
        // so the paired multi-pass series starts at steady-state P0 clocks.
        prime_gpu_working_set(
            kind,
            probe,
            &[&big_buf, &sink_buf],
            &[bytes / 16, short, stream_threads],
            [stream_ctas, 1, 1],
            [u64::from(block_threads), 1, 1],
        )?;
        protocol::windowed_series_guarded(
            short,
            longs,
            stream_sinks.len().min(protocol::WINDOW_ARMS),
            |plan, reps, times| {
            queued_gpu_window(
                &mut outputs,
                &stream_sinks,
                plan,
                times,
                |outputs, passes, dst| outputs[&passes].poison(dst, stream_sink_len),
                |passes, dst| {
                    submit_gpu_batch(
                        kind,
                        probe,
                        &[&[&big_buf, dst.as_ref()]],
                        false,
                        &[bytes / 16, passes, stream_threads],
                        [stream_ctas, 1, 1],
                        [u64::from(block_threads), 1, 1],
                        reps as usize,
                    )
                    .map_err(|e| e.to_string())
                },
                |outputs, passes, dst| {
                    outputs
                        .get_mut(&passes)
                        .expect("prepared stream oracle")
                        .verify(dst, stream_sink_len)
                },
            )
        })
    };
    let mut first = None;
    let mut paired_reads: Vec<(seismic_operand::ReadObservation, TraversalTrial)> = Vec::new();
    let stream = stream::measure_observed_batched(
        big_bytes,
        cache,
        u64::from(block_threads) * 16,
        16,
        |bytes| {
            if !matches!(first, Some((size, _)) if size == bytes) {
                first = Some((
                    bytes,
                    CheckedOutput::new(traversal::read_output(
                        bytes,
                        stream_threads,
                        block_threads,
                        1,
                    )),
                ));
            }
            sample_five_reads(&stream_probe, bytes, &mut first.as_mut().unwrap().1)
                .map_err(ExecutionError::SubmissionFailed)
        },
        Some(&mut |bytes, rates| {
            let key = seismic_operand::PrimedGridRead {
                bytes,
                grid_ctas: stream_ctas,
                block_threads,
                subgroup_width: subgroup_size,
            };
            // Bound additional traffic per arm while increasing the dose
            // on small footprints where launch time dominates one pass.
            let trials = series(
                &stream_probe,
                bytes,
                1,
                traversal::read_passes(bytes, big_bytes),
            )
            .map_err(ExecutionError::SubmissionFailed)?;
            let last = trials.last().expect("nonempty sweep");
            let obs = seismic_operand::ReadObservation::paired_grid(
                key,
                rates,
                last.long(),
                last.differences(protocol::WatchdogPolicy::gpu_full_window())
                    .map_err(ExecutionError::SubmissionFailed)?,
            )
            .map_err(ExecutionError::SubmissionFailed)?;
            paired_reads.push((obs, TraversalTrial::PrimedRead { bytes, trials }));
            Ok(())
        }),
    )?;
    // `measure_observed_batched` invokes `observe` immediately after each knot's
    // first pass (preserving thermal/clock cohort parity); sort paired
    // observations and trials together strictly descending for `OperationalReads`
    // and `check_grid_trials`.
    paired_reads.sort_by(|a, b| b.0.key().bytes().cmp(&a.0.key().bytes()));
    for (obs, trial) in paired_reads {
        working_set_reads.push(obs);
        traversal_trials.push(trial);
    }

    let l2_bw_gb_s = if reported_l2 >= l2_ws_bytes && l2_ws_bytes >= 4096 {
        warmup_gpu(
            kind,
            &stream_probe,
            &[&big_buf, &sink_buf],
            &[l2_vec4s, 4, stream_threads],
            [stream_ctas, 1, 1],
            [u64::from(block_threads), 1, 1],
        )
        .map_err(ExecutionError::SubmissionFailed)?;
        let trials = series(&stream_probe, l2_vec4s * 16, 4, &[32, 128])
            .map_err(ExecutionError::SubmissionFailed)?;
        let trial = TraversalTrial::ResidentRead {
            bytes: l2_vec4s * 16,
            grid: stream_ctas,
            threads: block_threads,
            trials,
        };
        let rate = trial.samples().map_err(ExecutionError::SubmissionFailed)?;
        traversal_trials.push(trial);
        Some(rate.nominal())
    } else {
        None
    };

    // A sparse chase over a large allocation can still hit in cache.
    // Preserve its raw trial separately from any loaded DRAM latency.
    init_pointer_chase_buffer(&big_buf, big_bytes, &mut stage, &mut cycle)?;
    drop(stage);
    let long = (cycle.len() as u64).min(32_768);
    let chase_short = long / 4;
    let chase_longs = [long, long * 2];
    let mut chase_expected = std::collections::BTreeMap::new();
    for &steps in std::iter::once(&chase_short).chain(&chase_longs) {
        let end = (0..steps).fold(0usize, |node, _| cycle[node]);
        chase_expected.insert(steps, ((end * 256) as u32).to_le_bytes());
    }
    let trials = protocol::windowed_series_guarded(
        chase_short,
        &chase_longs,
        stream_sinks.len().min(protocol::WINDOW_ARMS),
        |plan, reps, times| {
        queued_gpu_window(
            &mut (),
            &stream_sinks,
            plan,
            times,
            |_, _steps, dst| dst.storage().write(0, &[0xff; 4]).map_err(|e| e.to_string()),
            |steps, dst| {
                submit_gpu_batch(
                    kind,
                    &chase_probe,
                    &[&[&big_buf, dst.as_ref()]],
                    false,
                    &[steps, 0],
                    [1, 1, 1],
                    [1, 1, 1],
                    reps as usize,
                )
                .map_err(|e| e.to_string())
            },
            |_, steps, dst| {
                let mut word = [0u8; 4];
                dst.storage().read(0, &mut word).map_err(|e| e.to_string())?;
                if word != chase_expected[&steps] {
                    return Err(format!(
                        "pointer chase endpoint mismatch after {steps} hops"
                    ));
                }
                Ok(())
            },
        )
    })
    .map_err(ExecutionError::SubmissionFailed)?;
    let chase = TraversalTrial::SparseChase {
        nodes: cycle.len(),
        trials,
    };
    let _ = chase.samples().map_err(ExecutionError::SubmissionFailed)?;
    traversal_trials.push(chase);

    drop(stream_sinks);
    drop(cycle);
    drop(big_buf);
    drop(first);
    drop(read_charge);

    // 4a. Separate singleton and repeated FMA dispatch windows. Poison and
    // verify a distinct result buffer for each measured dispatch.
    // Vector and matrix validation reuse one budget. Each larger
    // matrix trial acquires only the difference while it runs.
    let matrix_min = probes
        .iter()
        .map(|probe| probe.validation_bytes(1))
        .max()
        .unwrap_or(0);
    let (fma_ctas, (buffers, validation_budget, _vector_charge)) =
        admit_grid(desired_ctas.min(max_thread_ctas), |groups| {
            let lanes = groups * u64::from(block_threads);
            let budget = (lanes * 4 * 3 * (1 + VECTOR_LONGS.len() as u64)).max(matrix_min);
            let charge = oracle_charge(memory, budget)?;
            let mut outputs = vec![sink_buf.clone()];
            for _ in 1..VECTOR_WINDOWS[1] {
                outputs.push(allocate_probe_buffer(kind, memory, &[lanes * 4])?.0);
            }
            Ok((outputs, budget, charge))
        })?;
    let fma_lanes = fma_ctas * u64::from(block_threads);
    // Hoist ALL `FmaOutput::new` oracle constructions outside `measure` and BEFORE
    // DVFS warmup so CPU oracle computation never introduces idle gaps between arms.
    let mut fma_oracles = std::collections::BTreeMap::new();
    for &iters in std::iter::once(&VECTOR_SHORT).chain(&VECTOR_LONGS) {
        fma_oracles.insert(
            iters,
            FmaOutput::new(fma_lanes, iters, FMA_CHAINS)
                .map_err(ExecutionError::SubmissionFailed)?,
        );
    }

    let mut vector_samples = Vec::new();
    let mut observe_fma = |repetitions: u32| -> Result<(), ExecutionError> {
        let lanes = fma_lanes;
        // Keep a distinct checked destination for each dispatch. Stage all
        // poison writes before enqueueing, then defer every read until all
        // timestamps in the chunk have been submitted. Capacity can change
        // the readback cadence, never the launch grid or dispatch count.
        let width = repetitions as usize;
        let mut sinks = buffers.clone();
        while sinks.len() < protocol::WINDOW_ARMS * width {
            match allocate_probe_buffer(kind, memory, &[lanes * 4]) {
                Ok((buffer, _)) => sinks.push(buffer),
                Err(e) if e.capacity_refusal().is_some() => break,
                Err(e) => return Err(e),
            }
        }
        let queued = (sinks.len() / width).min(protocol::WINDOW_ARMS);
        sinks.truncate(queued * width);

        // Sustained DVFS warmup immediately before timing each FMA operating window.
        warmup_gpu(
            kind,
            &fma_probe,
            &[sinks[0].as_ref()],
            &fma_warm_words,
            [fma_ctas, 1, 1],
            [u64::from(block_threads), 1, 1],
        )
        .map_err(ExecutionError::SubmissionFailed)?;

        let mut measure = |plan: &[u64], reps: u32, times: &mut [f64]| -> Result<(), String> {
            for (arms, slots) in plan.chunks(queued).zip(times.chunks_mut(queued)) {
                for (&iters, row) in arms.iter().zip(sinks.chunks_exact(width)) {
                    fma_oracles[&iters].poison(row)?;
                }
                // Each call creates its own observed command buffer, event
                // pair or timestamp queries. Never split a shared duration.
                let mut pending = Vec::with_capacity(arms.len());
                let mut enqueue_err = None;
                for (&iters, row) in arms.iter().zip(sinks.chunks_exact(width)) {
                    match FmaOutput::enqueue_reps(
                        kind,
                        &fma_probe,
                        row,
                        fma_ctas,
                        block_threads,
                        iters,
                        reps as usize,
                    ) {
                        Ok(sample) => pending.push(sample),
                        Err(e) => {
                            enqueue_err = Some(e);
                            break;
                        }
                    }
                }
                let drained = drain_pending(pending, enqueue_err)?;
                slots.copy_from_slice(&drained);
                for (&iters, row) in arms.iter().zip(sinks.chunks_exact(width)) {
                    fma_oracles
                        .get_mut(&iters)
                        .expect("prepared FMA oracle")
                        .verify(row, iters)?;
                }
            }
            Ok(())
        };
        let trials = protocol::windowed_series_guarded(
            VECTOR_SHORT,
            &VECTOR_LONGS,
            queued,
            &mut measure,
        )
        .map_err(ExecutionError::SubmissionFailed)?;
        vector_samples.push(VectorTrial::Gpu {
            groups: fma_ctas,
            threads: block_threads,
            repetitions,
            queued_arms: queued as u8,
            trials,
        });
        Ok(())
    };
    observe_fma(VECTOR_WINDOWS[0])?;

    let mut matrix = MatrixMeasurements::default();
    for (probe, prepared_matrix) in probes.iter().zip(&matrix_prepared) {
        let (matrix_ctas, _extra) = admit_grid(
            desired_ctas.min(sink_bytes / probe.bytes_per_cta()),
            |groups| {
                let extra = probe
                    .validation_bytes(groups)
                    .saturating_sub(validation_budget);
                (extra > 0)
                    .then(|| oracle_charge(memory, extra))
                    .transpose()
            },
        )?;
        probe
            .measure(
                kind,
                prepared_matrix,
                memory,
                &sink_buf,
                sink_bytes,
                matrix_ctas,
                &mut matrix,
            )
            .map_err(|reason| {
                ExecutionError::SubmissionFailed(format!("matrix probe {probe:?}: {reason}"))
            })?;
    }

    observe_fma(VECTOR_WINDOWS[1])?;
    formed_after_prepare
        .assert_zero_delta(programs, "probe_gpu")
        .map_err(ExecutionError::SubmissionFailed)?;
    let vec_fp32_tflops = vector_response(&vector_samples)
        .map_err(ExecutionError::SubmissionFailed)?
        .nominal()
        / 1e3;

    Ok(HardwareProfile {
        stream,
        working_set_reads,
        vector_samples,
        launch_trials,
        traversal_trials,
        l2_bw_gb_s,
        vec_fp32_tflops,
        matrix,
        launch_overhead_us,
        l1d_bytes: 0,
    })
}

mod cpu;
use cpu::probe_cpu;

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_native_target::MemoryStore;
    use seismic_operand::{DispatchEstimatorOrigin, PhysicalService};
    use seismic_topology::BackendName;

    #[test]
    fn calibration_grid_retries_capacity_only_and_releases_attempts() {
        let held = std::cell::Cell::new(0);
        struct Reservation<'a>(&'a std::cell::Cell<u64>);
        impl Drop for Reservation<'_> {
            fn drop(&mut self) {
                self.0.set(0);
            }
        }
        let mut attempted = Vec::new();
        let (grid, admitted) = admit_grid(31, |groups| {
            assert_eq!(held.replace(groups), 0);
            let reservation = Reservation(&held);
            attempted.push(groups);
            if groups > 5 {
                return Err(ExecutionError::AllocationCapacity {
                    required: groups.into(),
                    available: 5,
                });
            }
            Ok(reservation)
        })
        .unwrap();
        assert_eq!(attempted, [31, 15, 7, 3]);
        assert_eq!(held.get(), grid);
        drop(admitted);
        assert_eq!(held.get(), 0);
        let mut attempts = 0;
        let failed = admit_grid::<()>(64, |_| {
            attempts += 1;
            Err(ExecutionError::DeviceLost("terminal".into()))
        });
        assert!(matches!(failed, Err(ExecutionError::DeviceLost(_))));
        assert_eq!(attempts, 1);
    }

    #[test]
    fn primed_prefix_checksum_matches_seeded_words() {
        for n in [1, 2, 4, 235, 256, 8192, 65_537] {
            assert_eq!(
                stream_prefix_checksum(n),
                fill_non_cancelling_stream_words(&mut vec![0; n as usize], STREAM_SEED)
            );
        }
    }

    #[test]
    fn vector_response_keeps_distinct_operating_windows() {
        let observation = |repetitions, scale| VectorTrial::Gpu {
            groups: 1,
            threads: 32,
            repetitions,
            queued_arms: protocol::WINDOW_ARMS as u8,
            trials: protocol::series(VECTOR_SHORT, &VECTOR_LONGS, |n| Ok(n as f64 * scale))
                .unwrap(),
        };
        let isolated = observation(1, 1e-6);
        let repeated = observation(16, 1e-5);
        assert!(vector_response(std::slice::from_ref(&isolated)).is_err());
        assert!(vector_response(&[repeated.clone(), isolated.clone()]).is_err());
        let rate = vector_response(&[isolated, repeated]).unwrap();
        assert_eq!(rate.sample_count(), 3);
        assert!((rate.nominal() - 512. / 1e3).abs() < 1e-12);
    }

    #[test]
    fn vector_response_retains_flat_trials_and_uses_the_measured_long_arm() {
        let mut trials = Vec::new();
        for repetitions in VECTOR_WINDOWS {
            trials.push(VectorTrial::Gpu {
                groups: 1,
                threads: 32,
                repetitions,
                queued_arms: protocol::WINDOW_ARMS as u8,
                trials: protocol::series(VECTOR_SHORT, &VECTOR_LONGS, |_| Ok(1e-6)).unwrap(),
            });
        }
        let response = vector_response(&trials).unwrap();
        assert!(response.includes_dispatch());
        assert!((response.nominal() - 512. * 8192. / 1e3).abs() < 1e-9);
        trials.remove(0);
        assert!(vector_response(&trials).is_err());
    }

    #[test]
    fn launch_amortized_batch_vs_differential_slope_roundtrip() {
        let (_, base) = fixture_profile();
        let spec = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let width = spec.capabilities().subgroup.fixed_width_or_scalar();
        let reads = [32u64, 16]
            .into_iter()
            .map(|bytes| {
                seismic_operand::ReadObservation::new(
                    seismic_operand::PrimedGridRead {
                        bytes,
                        grid_ctas: 1,
                        block_threads: width,
                        subgroup_width: width,
                    },
                    [500.0; 5],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();

        for (expected_origin, trials) in [
            (
                DispatchEstimatorOrigin::DifferentialSlope,
                protocol::series(SHORT_BATCH, LONG_BATCHES, |n| Ok((10.0 + n as f64) * 1e-6))
                    .unwrap(),
            ),
            (
                DispatchEstimatorOrigin::AmortizedBatch,
                protocol::series(SHORT_BATCH, LONG_BATCHES, |_| Ok(25.6e-6)).unwrap(),
            ),
        ] {
            let full = protocol::WatchdogPolicy::gpu_full_window();
            let launch_rate = protocol::final_trial(
                &trials,
                SHORT_BATCH,
                LONG_BATCHES,
                full,
            )
            .unwrap()
            .launch_rate(full)
            .unwrap();
            assert_eq!(launch_rate.origin(), expected_origin);
            assert!(
                !launch_rate.rate().includes_dispatch(),
                "Launch must never be tagged .inclusive()"
            );

            let profile = HardwareProfile {
                launch_overhead_us: launch_rate.nominal() / 1e3,
                launch_trials: trials,
                ..base.clone()
            };
            let extracted = profile.launch_rate().unwrap();
            assert_eq!(extracted, launch_rate);

            // Full DevicePhysics -> CalibrationRecord -> postcard -> restore_calibration roundtrip.
            let physics = spec
                .calibrate_with_launch(false, false, reads.clone(), Ok(extracted), |_svc| {
                    SampledRate::single(100.0)
                })
                .unwrap();
            assert_eq!(physics.launch_origin(), expected_origin);
            assert_eq!(physics.launch_rate(), extracted);
            assert!(!physics.launch_samples().includes_dispatch());

            let encoded = postcard::to_allocvec(&physics.observations()).unwrap();
            let decoded: seismic_operand::CalibrationRecord =
                postcard::from_bytes(&encoded).unwrap();
            let restored = spec.restore_calibration(decoded).unwrap();
            assert_eq!(restored.launch_origin(), expected_origin);
            assert_eq!(restored.launch_rate(), extracted);
            assert!(!restored.launch_samples().includes_dispatch());
        }
    }

    #[test]
    fn warmup_gpu_requires_minimum_device_time_and_rejects_zero_timer_deadline() {
        use std::cell::Cell;
        use std::time::Duration;
        // 1. Zero-timer hitting the host deadline MUST return Err (never Ok)
        //    and distinguish first-dispatch host wait from device time.
        let fake_ms = Cell::new(0u64);
        let err = warmup_gpu_with(
            |_reps| {
                fake_ms.set(fake_ms.get() + 25);
                Ok(0.0)
            },
            || Duration::from_millis(fake_ms.get()),
        )
        .expect_err("zero-timer hitting deadline must return Err");
        assert!(
            err.contains("first dispatch host_wait=25.000 ms, device=0.000 ms"),
            "unexpected warmup err: {err}"
        );

        // 2. Below-minimum accumulated device time (15 ms < 50 ms) hitting deadline MUST return Err.
        let fake_ms = Cell::new(0u64);
        let mut batches = 0usize;
        let err = warmup_gpu_with(
            |_reps| {
                batches += 1;
                fake_ms.set(fake_ms.get() + 100);
                Ok(0.003) // 5 batches * 3 ms = 15 ms < 50 ms at 500 ms deadline
            },
            || Duration::from_millis(fake_ms.get()),
        )
        .expect_err("below-minimum device time must return Err");
        assert!(batches >= 4);
        assert!(
            err.contains("first dispatch host_wait=100.000 ms, device=3.000 ms"),
            "unexpected warmup err: {err}"
        );

        // 3. Real accumulated device time >= 50 ms with >= 4 dispatches returns Ok with exact stats.
        let fake_ms = Cell::new(0u64);
        let mut total_dispatches = 0usize;
        let stats = warmup_gpu_with(
            |reps| {
                total_dispatches += reps;
                fake_ms.set(fake_ms.get() + 10);
                Ok(reps as f64 * 0.002)
            },
            || Duration::from_millis(fake_ms.get()),
        )
        .unwrap();
        assert_eq!(stats.dispatches, total_dispatches);
        assert!(stats.dispatches >= WARMUP_MIN_DISPATCHES);
        assert!(stats.device_seconds >= WARMUP_MIN_DEVICE_SECONDS);
        assert!((stats.device_seconds - total_dispatches as f64 * 0.002).abs() < 1e-12);
        assert!((stats.first_dispatch_host_seconds - 0.010).abs() < 1e-12);
        assert!((stats.first_dispatch_device_seconds - 0.002).abs() < 1e-12);

        // 4. Single slow batch (60 ms in 1 dispatch) still completes >= 4 dispatches before Ok.
        let slow_calls = Cell::new(0usize);
        let stats = warmup_gpu_with(
            |reps| {
                assert_eq!(reps, 1);
                slow_calls.set(slow_calls.get() + 1);
                Ok(0.060)
            },
            || Duration::from_millis(slow_calls.get() as u64 * 60),
        )
        .unwrap();
        assert_eq!(slow_calls.get(), WARMUP_MIN_DISPATCHES);
        assert_eq!(stats.dispatches, WARMUP_MIN_DISPATCHES);
        assert!((stats.device_seconds - 0.240).abs() < 1e-12);
        assert!((stats.first_dispatch_host_seconds - 0.060).abs() < 1e-12);
        assert!((stats.first_dispatch_device_seconds - 0.060).abs() < 1e-12);
    }

    #[test]
    fn formed_programs_snapshot_enforces_zero_delta_on_all_counters() {
        let base = crate::formation::FormedPrograms {
            programs: 5,
            seconds: 0.42,
            compiles: 3,
            load_misses: 1,
        };
        let snap = FormedProgramsSnapshot::from_formed(base);
        // Identical counters pass (even if `seconds` is irrelevant to the snapshot).
        let same = FormedProgramsSnapshot::from_formed(crate::formation::FormedPrograms {
            seconds: 0.99,
            ..base
        });
        assert!(snap.check_zero_delta(same, "test_phase").is_ok());

        // Any increment in `programs`, `compiles`, or `load_misses` fails closed.
        for (label, mutated) in [
            (
                "programs=1",
                crate::formation::FormedPrograms {
                    programs: base.programs + 1,
                    ..base
                },
            ),
            (
                "compiles=1",
                crate::formation::FormedPrograms {
                    compiles: base.compiles + 1,
                    ..base
                },
            ),
            (
                "load_misses=1",
                crate::formation::FormedPrograms {
                    load_misses: base.load_misses + 1,
                    ..base
                },
            ),
        ] {
            let err = snap
                .check_zero_delta(FormedProgramsSnapshot::from_formed(mutated), "gpu_scalar::StrictDivF32")
                .expect_err("non-zero formation delta must fail closed");
            assert!(err.contains("gpu_scalar::StrictDivF32"), "{err}");
            assert!(err.contains(label), "{err}");
        }
    }

    #[test]
    fn prepared_gpu_probe_rejects_empty_and_cpu_programs_without_forming() {
        let cpu_programs = DevicePrograms::Cpu {
            formed: std::sync::Mutex::new(crate::formation::FormedPrograms::default()),
        };
        assert!(cpu_programs.workers().is_none());
        let guard = CalibrationWorkersGuard::enter(&cpu_programs);
        assert!(!guard.installed);
        assert!(cpu_programs.workers().is_none());
        drop(guard);
        assert!(cpu_programs.workers().is_none());
        let snap = FormedProgramsSnapshot::capture(&cpu_programs);
        assert!(snap.assert_zero_delta(&cpu_programs, "cpu_noop").is_ok());
    }

    #[test]
    fn resolve_gpu_arm_reps_enforces_watchdog_preflight_timer_units_noise_and_unresolved_ties() {
        let policy = protocol::WatchdogPolicy::gpu_full_window();
        let unit = 1.0e-6; // 1 us documented backend timer unit

        // (a) Tied / zero-contrast timers MUST return Unresolved (never Resolved!).
        let zero_res = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |_| Ok((0.0, 100e-6)),
            |_| Ok((0.0, 100e-6)),
        )
        .unwrap();
        assert!(matches!(
            zero_res,
            ResolvedArmReps::Unresolved {
                base_reps: MAX_GPU_ARM_REPS,
                reason: ArmRepsUnresolvedReason::ZeroDurationTie,
                ..
            }
        ));
        let tied_res = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |r| Ok((f64::from(r) * 50e-6, f64::from(r) * 50e-6 + 100e-6)),
            |r| Ok((f64::from(r) * 50e-6, f64::from(r) * 50e-6 + 100e-6)),
        )
        .unwrap();
        assert!(matches!(
            tied_res,
            ResolvedArmReps::Unresolved {
                reason: ArmRepsUnresolvedReason::NonPositiveContrastAtCap,
                ..
            }
        ));
        assert!(tied_res.observed_max_arm_s() <= protocol::WATCHDOG_CAP_SECONDS / 48.0);

        // (b) Noisy jittery timers: 1 us backend unit, 10 us true contrast with
        //     4 us replicate spread -> must scale until contrast >= 20 * spread!
        let mut s_idx = 0usize;
        let mut l_idx = 0usize;
        let jitter = [-2.0e-6, -0.5e-6, 0.5e-6, 2.0e-6];
        let noisy_res = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |r| {
                let d = (f64::from(r) * 10e-6 + jitter[s_idx % 4]).max(1e-6);
                s_idx += 1;
                Ok((d, d + 50e-6))
            },
            |r| {
                let d = (f64::from(r) * 20e-6 + jitter[l_idx % 4]).max(1e-6);
                l_idx += 1;
                Ok((d, d + 50e-6))
            },
        )
        .unwrap();
        assert!(noisy_res.is_resolved());
        assert!(noisy_res.base_reps() >= 16);
        assert!(f64::from(noisy_res.base_reps()) * 10e-6 >= ARM_REPLICATE_SNR * 4.0e-6);

        // (c) First `short` projecting an unsafe `long` (> 150 ms watchdog cap):
        //     MUST fail closed BEFORE submitting `long` (`long_calls == 0`)!
        let mut long_calls = 0usize;
        let err = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |_| Ok((0.080, 0.081)), // 80 ms short -> projects 160 ms long > 150 ms cap!
            |_| {
                long_calls += 1;
                Ok((0.160, 0.161))
            },
        )
        .expect_err("unsafe projected long must fail closed");
        assert_eq!(long_calls, 0, "long arm must NEVER be submitted on unsafe projection");
        assert!(err.contains("exceeded watchdog cap"), "{err}");

        // (c2) Cheap pair 0 (`1 ms / 2 ms`) followed by replicate pair 1 `short = 80 ms`
        //      (`projected long = 160 ms > 150 ms` cap): callback log MUST prove
        //      replicate 1's `long` is NEVER submitted!
        let log = std::cell::RefCell::new(Vec::new());
        let mut s_rep = 0usize;
        let rep_err = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |r| {
                log.borrow_mut().push(format!("S({r})"));
                s_rep += 1;
                if s_rep == 1 {
                    Ok((0.001, 0.0011))
                } else {
                    Ok((0.080, 0.081))
                }
            },
            |r| {
                log.borrow_mut().push(format!("L({r})"));
                Ok((0.002, 0.0021))
            },
        )
        .expect_err("unsafe replicate projected long must fail closed");
        assert_eq!(*log.borrow(), ["S(1)", "L(1)", "S(1)"]);
        assert!(rep_err.contains("pair 1 projected long"), "{rep_err}");

        // (c3) 1-tick noise contrast at cap (`short = 2.000 ms, long = 2.001 ms`,
        //      delta = 1 us < 100 us timer-unit floor): MUST return Unresolved
        //      (NEVER falsely Resolved!) with achieved_delta_s & required_delta_s.
        let one_tick_res = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |r| Ok((f64::from(r) * 2.000e-3, f64::from(r) * 2.000e-3 + 100e-6)),
            |r| Ok((f64::from(r) * 2.001e-3, f64::from(r) * 2.001e-3 + 100e-6)),
        )
        .unwrap();
        assert!(
            matches!(
                one_tick_res,
                ResolvedArmReps::Unresolved {
                    base_reps: 1,
                    reason: ArmRepsUnresolvedReason::BelowContrastFloorAtCap,
                    ..
                }
            ),
            "1-tick contrast at cap must be Unresolved, got {one_tick_res:?}"
        );
        if let ResolvedArmReps::Unresolved {
            achieved_delta_s,
            required_delta_s,
            ..
        } = one_tick_res
        {
            assert!((achieved_delta_s - 1e-6).abs() < 1e-9);
            assert!((required_delta_s - 100e-6).abs() < 1e-9);
        }

        // (d) Stable noiseless fast timer (short=10us, long=20us, 0 jitter):
        //     uses known 1us backend timer unit and targets 5x headroom
        //     (`500 us` = 500 ticks), scaling cleanly to base_reps=64 (`delta=640us`).
        let stable_res = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |r| Ok((f64::from(r) * 10e-6, f64::from(r) * 10e-6 + 50e-6)),
            |r| Ok((f64::from(r) * 20e-6, f64::from(r) * 20e-6 + 50e-6)),
        )
        .unwrap();
        assert!(stable_res.is_resolved());
        assert_eq!(stable_res.base_reps(), 64);

        // (d2) Cap-bounded contrast between 100..500 ticks (`short=2ms, long=2.2ms`,
        //      `delta=200us` >= `100us` certification bar, doubling would exceed
        //      per_arm_cap = 150ms / 48 = 3.125ms): STILL certifies Resolved cleanly!
        let capped_ok = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |r| Ok((f64::from(r) * 2.0e-3, f64::from(r) * 2.0e-3 + 0.1e-3)),
            |r| Ok((f64::from(r) * 2.2e-3, f64::from(r) * 2.2e-3 + 0.1e-3)),
        )
        .unwrap();
        assert!(capped_ok.is_resolved());
        assert_eq!(capped_ok.base_reps(), 1);

        // (e) Slow GPU (2 ms short / 4 ms long): stays at base_reps=1 cleanly,
        //     and checked_total_reps rejects protocol_reps that would exceed cap.
        let slow_res = resolve_gpu_arm_reps_with(
            1,
            2,
            policy,
            unit,
            |r| Ok((f64::from(r) * 2e-3, f64::from(r) * 2e-3 + 0.5e-3)),
            |r| Ok((f64::from(r) * 4e-3, f64::from(r) * 4e-3 + 0.5e-3)),
        )
        .unwrap();
        assert_eq!(slow_res.base_reps(), 1);
        assert!(slow_res.is_resolved());
        assert!(slow_res.checked_total_reps(1, policy).is_ok());
        assert!(slow_res.checked_total_reps(64, policy).is_err());
    }

    #[test]
    fn prime_gpu_working_set_with_fails_closed_on_invalid_durations_and_wall_shortfall() {
        use std::cell::Cell;
        use std::time::Duration;

        // (a) Non-positive, zero, NaN, and infinite device durations MUST fail closed immediately.
        for bad in [0.0, -1e-6, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = prime_gpu_working_set_with(|_| Ok(bad), || Duration::ZERO)
                .expect_err(&format!("invalid duration {bad:?} must fail closed"));
            assert!(
                err.contains("invalid non-positive"),
                "unexpected error for {bad:?}: {err}"
            );
        }

        // (b1) Slow first dispatch hitting wall deadline with `dispatches < 2`
        //      (even if `device_seconds >= 10 ms`) MUST fail closed!
        let wall_ms = Cell::new(0u64);
        let err_short_dispatches = prime_gpu_working_set_with(
            |reps| {
                assert_eq!(reps, 1);
                wall_ms.set(300);
                Ok(0.020)
            },
            || Duration::from_millis(wall_ms.get()),
        )
        .expect_err("wall expiry with dispatches < 2 must fail closed");
        assert!(err_short_dispatches.contains("unresolved GPU working-set prime"));

        // (b2) Wall deadline expiring with `dispatches >= 2` but `device_seconds < 10 ms`
        //      MUST fail closed!
        let wall_ms2 = Cell::new(0u64);
        let err_short_device = prime_gpu_working_set_with(
            |reps| {
                wall_ms2.set(wall_ms2.get() + 150);
                Ok(f64::from(reps as u32) * 0.001)
            },
            || Duration::from_millis(wall_ms2.get()),
        )
        .expect_err("wall expiry with device_seconds < 10 ms must fail closed");
        assert!(err_short_device.contains("unresolved GPU working-set prime"));

        // (c) Normal warm dispatches double batch_reps cleanly and return Ok(PrimeSummary).
        let wall_ok = Cell::new(0u64);
        let mut seen_reps = Vec::new();
        let summary = prime_gpu_working_set_with(
            |reps| {
                seen_reps.push(reps);
                let dt = (reps as f64) * 0.0005; // 0.5 ms per rep
                wall_ok.set(wall_ok.get() + (dt * 1e3).ceil() as u64);
                Ok(dt)
            },
            || Duration::from_millis(wall_ok.get()),
        )
        .expect("normal warm prime burst must succeed");
        assert!(summary.dispatches >= 2);
        assert!(summary.device_seconds >= 0.010);
        assert!(seen_reps.windows(2).any(|w| w[1] > w[0]), "expected batch_reps doubling: {seen_reps:?}");
    }

    #[test]
    fn certified_paired_rate_enforces_timer_unit_and_snr_across_all_spans() {
        let policy = protocol::WatchdogPolicy::gpu_full_window();
        let unit = 1.0e-6; // 1 us -> min_delta_quant = 100 us

        // 1. Positive below-floor `long0` (`1 us` positive contrast < `100 us`):
        //    MUST return inclusive (`includes_dispatch == true`), NOT dispatch-free!
        let trials_1tick = protocol::series(1, &[2, 4], |n| Ok(100e-6 + n as f64 * 1e-6)).unwrap();
        let final_1tick = protocol::final_trial(&trials_1tick, 1, &[2, 4], policy).unwrap();
        assert_eq!(final_1tick.long(), 2);
        let rate_1tick = certified_paired_rate(final_1tick, 1024.0, policy, unit).unwrap();
        assert!(
            rate_1tick.includes_dispatch(),
            "1 us positive contrast at long0 must degrade to inclusive, got {rate_1tick:?}"
        );

        // 2. Escalated below-floor (`long0` flat -> escalates to `longs[1] = 4`,
        //    which is positive at `3 us` but STILL below `100 us` timer floor):
        //    MUST ALSO return inclusive (`includes_dispatch == true`)!
        let trials_esc_low = protocol::series(1, &[2, 4], |n| {
            Ok(if n <= 2 { 100e-6 } else { 103e-6 })
        })
        .unwrap();
        let final_esc_low = protocol::final_trial(&trials_esc_low, 1, &[2, 4], policy).unwrap();
        assert_eq!(final_esc_low.long(), 4);
        let rate_esc_low = certified_paired_rate(final_esc_low, 1024.0, policy, unit).unwrap();
        assert!(
            rate_esc_low.includes_dispatch(),
            "escalated below-floor contrast at longs[1] must degrade to inclusive, got {rate_esc_low:?}"
        );

        // 3. Noisy contrast above timer floor (`delta = 200 us` but blocks vary
        //    by ±40 us -> half_spread = 40 us, SNR = 5 < 20): MUST degrade to inclusive!
        let mut call = 0usize;
        let trials_noisy = protocol::series(1, &[2, 4], |n| {
            call += 1;
            // Pilot uses 8 calls (2 preflight + 6 pilot); window uses 12 calls (3 blocks of 4).
            let block_jitter = if call > 8 {
                let block = ((call - 9) / 4) % 3;
                match block {
                    0 => -40e-6,
                    1 => 0.0,
                    _ => 40e-6,
                }
            } else {
                0.0
            };
            Ok(if n == 1 {
                100e-6
            } else {
                300e-6 + block_jitter
            })
        })
        .unwrap();
        let final_noisy = protocol::final_trial(&trials_noisy, 1, &[2, 4], policy).unwrap();
        let rate_noisy = certified_paired_rate(final_noisy, 1024.0, policy, unit).unwrap();
        assert!(
            rate_noisy.includes_dispatch(),
            "low-SNR noisy contrast must degrade to inclusive, got {rate_noisy:?}"
        );

        // 4. Truly resolved escalation (`long0` flat -> escalates to `longs[1] = 4`,
        //    where `delta = 300 us >= 100 us` with low spread): MUST return
        //    dispatch-free differential (`includes_dispatch == false`)!
        let trials_esc_ok = protocol::series(1, &[2, 4], |n| {
            Ok(if n <= 2 { 100e-6 } else { 400e-6 })
        })
        .unwrap();
        let final_esc_ok = protocol::final_trial(&trials_esc_ok, 1, &[2, 4], policy).unwrap();
        assert_eq!(final_esc_ok.long(), 4);
        let rate_esc_ok = certified_paired_rate(final_esc_ok, 1024.0, policy, unit).unwrap();
        assert!(
            !rate_esc_ok.includes_dispatch(),
            "resolved escalated contrast meeting timer & SNR floors must be dispatch-free, got {rate_esc_ok:?}"
        );
    }

    #[test]
    fn drain_pending_always_drains_all_handles_on_partial_enqueue_or_completion_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let drained = Arc::new(AtomicUsize::new(0));
        let make_ok = |counter: Arc<AtomicUsize>, val: f64| -> GpuSample {
            Box::new(move || {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(val)
            })
        };
        let make_err = |counter: Arc<AtomicUsize>| -> GpuSample {
            Box::new(move || {
                counter.fetch_add(1, Ordering::SeqCst);
                Err(ExecutionError::SubmissionFailed("mid-chunk fail".into()))
            })
        };

        // Partial enqueue error: 3 handles already enqueued must all be drained.
        let pending = vec![
            make_ok(drained.clone(), 0.001),
            make_ok(drained.clone(), 0.002),
            make_ok(drained.clone(), 0.003),
        ];
        let res = drain_pending(pending, Some("enqueue arm 3 failed".into()));
        assert_eq!(res.unwrap_err(), "enqueue arm 3 failed");
        assert_eq!(drained.load(Ordering::SeqCst), 3);

        // Mid-chunk completion error: handle 0 fails, handles 1 & 2 must still drain.
        drained.store(0, Ordering::SeqCst);
        let pending = vec![
            make_err(drained.clone()),
            make_ok(drained.clone(), 0.002),
            make_ok(drained.clone(), 0.003),
        ];
        let res = drain_pending(pending, None);
        assert!(res.unwrap_err().contains("mid-chunk fail"));
        assert_eq!(drained.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn emit_launch_overhead_omits_subgroup_pin_on_1x1x1_kernel() {
        use crate::compile_bridge::{
            cuda_device_spec_from_props, metal_device_spec_from_props,
            vulkan_device_spec_from_props,
        };
        for spec in [
            cuda_device_spec_from_props(None, Some((8, 6))),
            metal_device_spec_from_props(None, false),
            vulkan_device_spec_from_props(None),
        ] {
            let probe = emit_probe_for_backend(
                &spec,
                "seismic_probe_launch",
                DirectLaunchAbi::new(0, 0),
                1,
                |b| emit_launch_overhead(b),
                |b| emit_launch_overhead(b),
                |b| emit_launch_overhead(b),
            )
            .expect("1x1x1 empty launch probe emits without subgroup pin");
            assert_eq!(probe.entry.group_size, Some([1, 1, 1]));
        }
    }

    #[test]
    fn round_sig3_canonicalizes_jitter() {
        assert_eq!(round_sig3(543.21), 543.0);
        assert_eq!(round_sig3(543.49), 543.0);
        assert_eq!(round_sig3(0.01234), 0.0123);
        assert_eq!(round_sig3(1.854), 1.85);
        assert_eq!(round_sig3(0.0), 0.0);
    }

    fn fixture_profile() -> (Identity, HardwareProfile) {
        let identity = Identity {
            physical: seismic_topology::PhysicalIdentity::Registry(1),
            backend: BackendName::Cpu,
            driver: "test-driver".into(),
        };
        let profile = HardwareProfile {
            stream: StreamMeasurement::from_reported_cache(64 << 20, 16 << 20, [123.45; 5]),
            working_set_reads: Vec::new(),
            launch_trials: Vec::new(),
            traversal_trials: Vec::new(),
            vector_samples: Vec::new(),
            l2_bw_gb_s: Some(456.78),
            vec_fp32_tflops: 1.234,
            matrix: MatrixMeasurements::fixture(2.345, Some(4.567)),
            launch_overhead_us: 1.234,
            l1d_bytes: 64 * 1024,
        };
        (identity, profile)
    }

    #[test]
    fn calibration_identity_preserves_launch_order_and_context() {
        let (identity, mut profile) = fixture_profile();
        profile.traversal_trials.push(TraversalTrial::WorkerPool {
            service: PhysicalService::Launch,
            work: 1.,
            seconds: [1e-3, 2e-5, 3e-6, 4e-6, 5e-6],
        });
        let key = services::service_key(&identity, "pool-a", &profile);
        let launch = profile.launch_ns_samples().unwrap();
        assert_ne!(key, services::service_key(&identity, "pool-b", &profile));
        let TraversalTrial::WorkerPool { seconds, .. } = &mut profile.traversal_trials[0] else {
            unreachable!()
        };
        seconds.reverse();
        assert_eq!(launch, profile.launch_ns_samples().unwrap());
        assert_ne!(key, services::service_key(&identity, "pool-a", &profile));
    }

    #[test]
    fn caller_profile_and_host_pool_never_alias() {
        let store = MemoryStore::default();
        let (identity, profile) = fixture_profile();
        let pool = observations_key(&identity, false);
        let caller = observations_key(&identity, true);
        store_observations(&store, &caller, "caller", &profile);
        assert!(stored_hardware_profile(&store, &identity).is_none());
        store_observations(&store, &pool, "pool", &profile);
        assert_eq!(stored_observations(&store, &caller).unwrap().0, "caller");
        assert_eq!(stored_observations(&store, &pool).unwrap().0, "pool");
    }

    #[test]
    fn hardware_profile_store_roundtrip_and_corrupt_miss() {
        let store = MemoryStore::default();
        let (identity, profile) = fixture_profile();
        let key = observations_key(&identity, false);
        assert!(stored_hardware_profile(&store, &identity).is_none());
        store_observations(&store, &key, "pool-1", &profile.clone().canonicalize());
        let loaded = stored_hardware_profile(&store, &identity).expect("stored profile loads");
        assert_eq!(loaded, profile.clone().canonicalize());
        assert_eq!(loaded.stream_bw_gb_s(), Some(123.0));
        assert_eq!(loaded.l2_bw_gb_s, Some(457.0));
        assert_eq!(loaded.matrix.fp_tflops(), Some(2.35));
        assert_eq!(loaded.matrix.s8_tops(), Some(4.57));
        assert_eq!(loaded.l1d_bytes, 64 * 1024);
        assert_eq!(
            stored_observations(&store, &key).unwrap(),
            ("pool-1".to_owned(), loaded)
        );

        // Unknown tc_tflops (None) must validate and round-trip cleanly without substituting vec_fp32_tflops.
        let unknown_tc = HardwareProfile {
            matrix: MatrixMeasurements::default(),
            ..profile
        };
        assert!(unknown_tc.validate().is_ok());
        store_observations(&store, &key, "pool-2", &unknown_tc.canonicalize());
        let loaded_unknown = stored_hardware_profile(&store, &identity).expect("unknown tc loads");
        assert_eq!(loaded_unknown.matrix.fp_tflops(), None);
        assert_eq!(loaded_unknown.matrix.s8_tops(), None);

        // Corrupt bytes -> treated as miss (returns None).
        let key = hardware_profile_key(&identity, HARDWARE_PROBE_REV);
        let _ = store.put(crate::probes::NAMESPACE, &key, b"corrupt-bytes");
        assert!(stored_hardware_profile(&store, &identity).is_none());
    }

    #[test]
    fn cpu_probe_produces_valid_hardware_profile() {
        let devices = crate::devices::Devices::discover(&[]).unwrap();
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open the CPU pool");
        let OpenedKind::Cpu(cpu) = &device.kind else {
            unreachable!()
        };
        let spec = device.calibration.physics.spec();
        let profile = probe_cpu(
            cpu.executor(),
            spec,
            false,
            CacheSize::UNREPORTED,
            device.memory.host_store().as_ref(),
        )
        .unwrap()
        .canonicalize();
        assert!(
            profile.validate_live(spec).is_ok(),
            "CPU profile invalid: {profile:?}"
        );
        assert_eq!(
            profile.l1d_bytes,
            cpu::query_cpu_cache_sizes().0.unwrap_or(0)
        );
    }

    #[test]
    fn tc_mma_s8_16x8x32_probe_emits_valid_sm120_ptx_with_k_contiguous_b() {
        let mut device_spec =
            crate::compile_bridge::cuda_device_spec_from_props(None, Some((12, 0)));
        let (id, caps, limits, _, hierarchy) = device_spec.into_parts();
        device_spec = DeviceSpec::try_new(
            id,
            caps,
            limits,
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            hierarchy,
        )
        .expect("valid sm120 DeviceSpec");
        let probes = matrix::probes(&device_spec);
        let signed = probes
            .iter()
            .find(|p| p.atom.a == MatrixElem::S8)
            .expect("opened sm120 S8 atom");
        let probe = signed
            .emit(&device_spec)
            .expect("16x8x32 S8 MMA probe must emit valid sm_120 PTX");
        assert_eq!(
            probe
                .source
                .text
                .matches("ldmatrix.sync.aligned.x2.m8n8.shared.b16")
                .count(),
            2,
            "each independent B chain loads one untampered K-contiguous fragment",
        );
    }

    #[test]
    fn stored_and_calibrated_physics_states_and_miss_taxonomy() {
        assert_eq!(HARDWARE_PROBE_REV, 32);
        let store = MemoryStore::default();
        let identity = Identity {
            physical: seismic_topology::PhysicalIdentity::Registry(77),
            backend: BackendName::Cuda,
            driver: "rev32-test".into(),
        };
        let spec = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let scope = "scope-pool-1";

        // 1. Absent record -> CalibrationMiss::Absent.
        assert_eq!(
            load_stored_device_physics(&store, &identity, false, scope, &spec),
            Err(CalibrationMiss::Absent)
        );

        // 2. Corrupted bytes -> CalibrationMiss::Corrupted.
        let key = stored_device_physics_key(&identity, false, scope);
        store.put(crate::probes::NAMESPACE, &key, b"corrupt-calibration-bytes");
        assert!(matches!(
            load_stored_device_physics(&store, &identity, false, scope, &spec),
            Err(CalibrationMiss::Corrupted(_))
        ));

        // 3. Probe revision mismatch -> CalibrationMiss::ProbeRevMismatch.
        let physics = spec.calibrate_fixture(|_| Ok(5.0)).unwrap();
        let _ = store_device_physics_at_rev(
            &store,
            &identity,
            false,
            scope,
            &physics,
            HARDWARE_PROBE_REV - 1,
        );
        assert_eq!(
            load_stored_device_physics(&store, &identity, false, scope, &spec),
            Err(CalibrationMiss::ProbeRevMismatch {
                found: HARDWARE_PROBE_REV - 1,
                expected: HARDWARE_PROBE_REV,
            })
        );

        // 4. Valid rev 32 record -> StoredDevicePhysics round-trip & bind_opening -> CalibratedPhysics.
        let expected_app = store_device_physics(&store, &identity, false, scope, &physics);
        let stored = load_stored_device_physics(&store, &identity, false, scope, &spec)
            .expect("rev 32 calibration must restore cleanly");
        assert_eq!(stored.applicability(), &expected_app);
        assert_eq!(stored.applicability().probe_rev, HARDWARE_PROBE_REV);
        assert_eq!(stored.physics().as_ref(), &physics);

        // 4b. A caller_only store uses a disjoint key and never overwrites multi-worker physics.
        let caller_physics = spec.calibrate_fixture(|_| Ok(1.0)).unwrap();
        let _ = store_device_physics(&store, &identity, true, scope, &caller_physics);
        let still_pool = load_stored_device_physics(&store, &identity, false, scope, &spec)
            .expect("caller_only store must never overwrite multi-worker physics");
        assert_eq!(still_pool.physics().as_ref(), &physics);
        let caller_loaded = load_stored_device_physics(&store, &identity, true, scope, &spec)
            .expect("caller_only record restores under its own key");
        assert_eq!(caller_loaded.physics().as_ref(), &caller_physics);

        // 4c. Different scope digest misses instead of aliasing.
        assert_eq!(
            load_stored_device_physics(&store, &identity, false, "scope-other", &spec),
            Err(CalibrationMiss::Absent)
        );

        let opened = stored.bind_opening(seismic_lang::program::DeviceId(9), 42);
        assert_eq!(opened.device_id(), seismic_lang::program::DeviceId(9));
        assert_eq!(opened.open_generation(), 42);
        assert_eq!(opened.applicability(), &expected_app);
        assert_eq!(opened.physics().as_ref(), &physics);

        // 5. Changed legality digest -> CalibrationMiss::LegalityChanged.
        let different_spec = crate::compile_bridge::cuda_device_spec_from_props(None, Some((12, 0)));
        assert_eq!(
            load_stored_device_physics(&store, &identity, false, scope, &different_spec),
            Err(CalibrationMiss::LegalityChanged)
        );
    }

    #[test]
    fn vulkan_timestamp_wrap_guard_enforces_strict_half_range() {
        assert!(vulkan_timestamp_half_range_seconds(0, 1.0).is_err());
        assert!(vulkan_timestamp_half_range_seconds(32, 0.0).is_err());
        assert!(vulkan_timestamp_half_range_seconds(32, f64::NAN).is_err());

        // 24-bit counter @ 10 ns period -> half-range = 2^23 * 10 ns = 0.08388608 s.
        let half = vulkan_timestamp_half_range_seconds(24, 10.0).unwrap();
        assert!((half - 0.083_886_08).abs() < 1e-12);
        assert!(check_vulkan_timestamp_half_range(0.05, 0.04, half, 24, 10.0).is_ok());
        assert!(check_vulkan_timestamp_half_range(half, 0.04, half, 24, 10.0).is_err());
        assert!(check_vulkan_timestamp_half_range(0.05, half, half, 24, 10.0).is_err());
    }
}
