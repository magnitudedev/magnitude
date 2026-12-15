//! Dedicated hardware calibration, read-only restore, primary-hit / service-absent
//! negative control, cross-opening drift, production-equivalent hold-out
//! working-set interpolation, and split-K branch-and-bound mechanism accounting
//! harness (`DevicePhysics` single-authority APIs).
//!
//! Pure-host unit tests run unconditionally under `cargo test`.
//! Every test that opens or discovers a real device is gated with
//! `#[ignore = "opens real device; run via mrig"]` for targeted execution on
//! M4 Pro Metal, V710 Vulkan, RTX 5090 CUDA, Zen 4 CPU, and Intel AMX via
//! `mrig test`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use seismic_codegen::DirectLaunchAbi;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
use seismic_lang::registry::{self, representation, BackendName};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::ViewDecl;
use seismic_loop_ir::{TensorId, TensorRole};
use seismic_measure::pricing::MissingServiceRates;
use seismic_native_target::{ProgramEntry, ProgramSource, Toolchain};
use seismic_operand::{
    CalibrationRecord, CpuScalarOp, DevicePhysics, DeviceSpec, DispatchEstimatorOrigin,
    ExecutionPhysics, GpuNarrowCvtOp, GpuScalarOp, GpuUniversalScalarOp, OperationalReads,
    PhysicalService, PrimedGridRead, ReadObservation, ReadTraversal, RepeatMarginal, SampledRate,
};
use seismic_runtime::api::device::DeviceInner;
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{
    DeviceOptions, DirectoryStore, Eviction, MemoryStore, ProgramStore, DEFAULT_CAPACITY,
};
use seismic_runtime::devices::{Devices, OpenError};
use seismic_runtime::execution::{
    build_formed_regions_for_device, FormedRegionCompileCache, RegionEntrySourceSpec, RowRegime,
};
use seismic_runtime::hardware_profile::{
    emit_stream_bw, fill_non_cancelling_stream_words, hardware_profile_key, median_f64,
    prime_gpu_working_set_with, stored_hardware_profile, sum_stream_words, unresolved_cliff_at,
    unresolved_cliffs, HardwareProfile, UnresolvedCliff, HARDWARE_PROBE_REV,
};
use seismic_runtime::memory::{Charges, Store};
use seismic_schedule::planner::{
    evaluate_resource_services, project_resource_services, EventDemand, ResourceServiceDemand,
};
use seismic_schedule::planning::family::{ParametricSplitKind, RealizationFamily};
use seismic_schedule::planning::partition::{
    prepare_bound_plan_graph_families, FormationDomain, FormationExclusions,
    RegionAlternative, SpanExclusion,
};
use seismic_schedule::planning::plan_graph::build_plan_graph_from_composed_for_device_spec;
use seismic_schedule::planning::providers::{ContractMapPayload, TypedOpExecutionPayload};
use seismic_schedule::planning::{
    compose_region_for_device_spec, EntryPortBinding, EntryResourceEstimate, OpBarrierFlags,
    ParallelDomainSummary, RegionDispatchRegime, RegionEntryInput, RegionPortTarget,
};
use seismic_schedule::ScheduleProgramOptions;
use seismic_topology::{Availability, ExecutorId, ExecutorSelector, Identity};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const CHILD_MODE_ENV: &str = "SEISMIC_CALIBRATION_CHILD_MODE";
const CHILD_BACKEND_ENV: &str = "SEISMIC_CALIBRATION_BACKEND";
const CHILD_SELECTOR_ENV: &str = "SEISMIC_CALIBRATION_SELECTOR_HEX";
const CHILD_OUT_ENV: &str = "SEISMIC_CALIBRATION_OUT";
const TEST1_NAME: &str = "calibration_fresh_a_readonly_restore_a_and_independent_fresh_b_drift";

const HOLDOUT_CHILD_BACKEND_ENV: &str = "SEISMIC_HOLDOUT_CHILD_BACKEND";
const HOLDOUT_CHILD_CACHE_ENV: &str = "SEISMIC_HOLDOUT_CHILD_CACHE_HOME";
const TEST2_NAME: &str = "calibration_holdout_working_set_points_between_knots";

/// Seed matching `hardware_profile.rs::STREAM_SEED`.
const STREAM_SEED: u32 = 0xA5A5_5A5B;

const FEED_FORWARD_SOURCE: &str =
    include_str!("../../../engine/kernels/computations/feed_forward.seismic");

// ---------------------------------------------------------------------------
// Drift, Holdout Interpolation, Pruning Accounting, and Read-Only Guard Math
// ---------------------------------------------------------------------------

/// Relative cross-opening drift `|a - b| / max(a, b)`.
/// Fails closed if either rate is non-finite or non-positive.
fn relative_drift(a: f64, b: f64) -> Result<f64, String> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(format!("non-positive or non-finite rate pair ({a}, {b})"));
    }
    Ok((a - b).abs() / a.max(b))
}

/// Relative prediction error `|predicted - measured| / measured`.
/// Fails closed if either value is non-finite or non-positive.
fn relative_prediction_error(predicted: f64, measured: f64) -> Result<f64, String> {
    if !predicted.is_finite() || predicted <= 0.0 || !measured.is_finite() || measured <= 0.0 {
        return Err(format!(
            "non-positive or non-finite rate comparison (predicted={predicted}, measured={measured})"
        ));
    }
    Ok((predicted - measured).abs() / measured)
}

/// Exact traversal-time linear interpolation (harmonic bandwidth interpolation)
/// matching `OperationalReads::interpolated_samples` between `lo_bytes < bytes < hi_bytes`.
fn harmonic_time_interp_rate(
    lo_bytes: u64,
    lo_rate: f64,
    hi_bytes: u64,
    hi_rate: f64,
    bytes: u64,
) -> Result<f64, String> {
    if !(lo_bytes > 0 && lo_bytes < bytes && bytes < hi_bytes) {
        return Err(format!(
            "query {bytes} must lie strictly inside ({lo_bytes}, {hi_bytes})"
        ));
    }
    if !lo_rate.is_finite() || lo_rate <= 0.0 || !hi_rate.is_finite() || hi_rate <= 0.0 {
        return Err(format!(
            "non-positive or non-finite endpoint rates ({lo_rate}, {hi_rate})"
        ));
    }
    let weight =
        ((bytes - lo_bytes) as f64 / (hi_bytes - lo_bytes) as f64) * (hi_bytes as f64 / bytes as f64);
    let scale = lo_rate.min(hi_rate);
    let pred = scale / ((1.0 - weight) * (scale / lo_rate) + weight * (scale / hi_rate));
    if !pred.is_finite() || pred <= 0.0 {
        return Err(format!("invalid interpolated rate {pred}"));
    }
    Ok(pred)
}

#[derive(Clone, Debug, PartialEq)]
struct HoldoutMidpointCandidate {
    /// Index `i` into descending `knots`, representing interval `(knots[i+1], knots[i])`.
    interval_index: usize,
    lo_bytes: u64,
    mid_bytes: u64,
    hi_bytes: u64,
    lo_rate: f64,
    hi_rate: f64,
    /// Relative jump `|lo_rate - hi_rate| / max(lo_rate, hi_rate)` across this interval.
    step_jump_ratio: f64,
    role: &'static str,
}

/// Select held-out working-set midpoints strictly between adjacent calibrated
/// knots (given in strictly descending `(bytes, nominal_rate)` order), aligned
/// to `align` bytes (`16` on GPU, `16 * workers` on CPU). Always includes the
/// steepest cache-knee transition interval(s), the largest external/DRAM
/// interval, and a smaller cache-tier interval when distinct and representable
/// at `align`.
fn select_holdout_midpoints(
    knots_desc: &[(u64, f64)],
    align: u64,
) -> Result<Vec<HoldoutMidpointCandidate>, String> {
    if align == 0 {
        return Err("alignment must be non-zero".into());
    }
    if knots_desc.len() < 2 {
        return Err(format!(
            "need at least 2 working-set knots, got {}",
            knots_desc.len()
        ));
    }
    for pair in knots_desc.windows(2) {
        if pair[0].0 <= pair[1].0 {
            return Err(format!(
                "knots must be strictly descending: {} <= {}",
                pair[0].0, pair[1].0
            ));
        }
    }

    let mut all_intervals = Vec::new();
    for (idx, pair) in knots_desc.windows(2).enumerate() {
        let (hi_bytes, hi_rate) = pair[0];
        let (lo_bytes, lo_rate) = pair[1];
        if !lo_bytes.is_multiple_of(align) || !hi_bytes.is_multiple_of(align) {
            continue;
        }
        let raw_mid = lo_bytes + (hi_bytes - lo_bytes) / 2;
        let mid_bytes = (raw_mid / align) * align;
        if !(mid_bytes > lo_bytes && mid_bytes < hi_bytes) {
            continue;
        }
        let step_jump_ratio = relative_drift(lo_rate, hi_rate)?;
        all_intervals.push(HoldoutMidpointCandidate {
            interval_index: idx,
            lo_bytes,
            mid_bytes,
            hi_bytes,
            lo_rate,
            hi_rate,
            step_jump_ratio,
            role: "interior",
        });
    }
    if all_intervals.is_empty() {
        return Err(format!(
            "no adjacent knot intervals admit an {align}-byte aligned interior midpoint"
        ));
    }

    let mut picked_indices: Vec<(usize, &'static str)> = Vec::new();
    let mut seen = BTreeSet::new();

    // 1. Steepest FALLING bandwidth transition intervals (real cache-capacity
    //    cliffs where larger footprints drop to a slower memory tier, rather
    //    than rising constant-time dispatch-floor ramps). Fall back to overall
    //    steepest only if no falling interval exists.
    let mut by_jump: Vec<usize> = (0..all_intervals.len()).collect();
    by_jump.sort_by(|&a, &b| {
        all_intervals[b]
            .step_jump_ratio
            .total_cmp(&all_intervals[a].step_jump_ratio)
            .then_with(|| all_intervals[a].interval_index.cmp(&all_intervals[b].interval_index))
    });
    let mut falling_by_jump: Vec<usize> = all_intervals
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (c.hi_rate < c.lo_rate).then_some(i))
        .collect();
    falling_by_jump.sort_by(|&a, &b| {
        all_intervals[b]
            .step_jump_ratio
            .total_cmp(&all_intervals[a].step_jump_ratio)
            .then_with(|| all_intervals[a].interval_index.cmp(&all_intervals[b].interval_index))
    });
    let knee_order = if falling_by_jump.is_empty() {
        &by_jump
    } else {
        &falling_by_jump
    };
    let primary_pos = knee_order[0];
    for (rank, &pos) in knee_order.iter().take(2).enumerate() {
        if seen.insert(pos) {
            let role = if rank == 0 {
                "knee_primary"
            } else {
                "knee_secondary"
            };
            picked_indices.push((pos, role));
        }
    }

    // 1b. Independent unseen hold-out intervals flanking BOTH sides of the
    // steepest cliff (`cliff_cold_side` on the larger/slower side and
    // `cliff_hot_side` on the smaller/faster side) after adaptive refinement.
    if primary_pos > 0 && seen.insert(primary_pos - 1) {
        picked_indices.push((primary_pos - 1, "cliff_cold_side"));
    }
    if primary_pos + 1 < all_intervals.len() && seen.insert(primary_pos + 1) {
        picked_indices.push((primary_pos + 1, "cliff_hot_side"));
    }

    // 2. Largest external / DRAM plateau interval.
    if seen.insert(0) {
        picked_indices.push((0, "largest_tier"));
    }

    // 3. Smaller hot / cache-resident interval (if distinct).
    let last_pos = all_intervals.len() - 1;
    if seen.insert(last_pos) {
        picked_indices.push((last_pos, "hot_tier"));
    }

    // 4. Smooth-looking low-jump interior interval (if distinct): adaptive
    //    bisection intentionally skips equal/near-equal endpoints, so live
    //    hold-out independently validates a smooth interior interval too.
    if let Some(&smooth_pos) = by_jump.iter().rev().find(|&&pos| !seen.contains(&pos)) {
        if seen.insert(smooth_pos) {
            picked_indices.push((smooth_pos, "smooth_interior"));
        }
    }

    // 5. Non-cliff rising-rate interval (`hi_rate > lo_rate`, if distinct):
    //    adaptive bisection is scoped to falling cache-capacity drops, and
    //    rising rate alone does not guarantee affine time, so live hold-out
    //    independently checks a rising-region midpoint against the `< 5%` gate.
    if let Some(&rising_pos) = by_jump
        .iter()
        .find(|&&pos| !seen.contains(&pos) && all_intervals[pos].hi_rate > all_intervals[pos].lo_rate)
    {
        if seen.insert(rising_pos) {
            picked_indices.push((rising_pos, "rising_ramp"));
        }
    }

    picked_indices.sort_by_key(|&(pos, _)| all_intervals[pos].interval_index);
    Ok(picked_indices
        .into_iter()
        .map(|(pos, role)| {
            let mut item = all_intervals[pos].clone();
            item.role = role;
            item
        })
        .collect())
}

/// Per-service cross-opening drift and dispatch-flag parity check.
#[derive(Clone, Debug, PartialEq)]
struct ServiceDriftCheck {
    name: &'static str,
    drift_pct: f64,
    dispatch_parity: bool,
}

/// Single-authority structured cross-opening drift & parity gate shared between
/// diagnostic logging and hard test assertions (so no printed check can silently
/// pass ungated, and no expected service can be skipped via `filter_map`).
#[derive(Clone, Debug, PartialEq)]
struct DriftGateReport {
    is_gpu: bool,
    fma_drift_pct: f64,
    launch_origin_eq: bool,
    launch_drift_pct: f64,
    load_store_drift_pct: f64,
    curve_ab_median_drift_pct: f64,
    curve_ab_max_drift_pct: f64,
    unresolved_cliffs_a: Vec<UnresolvedCliff>,
    unresolved_cliffs_b: Vec<UnresolvedCliff>,
    /// Evaluated Fresh A/B working-set footprints (cross-opening knots and
    /// selected hold-out midpoints — NOT planner winner/contender footprints,
    /// which are gated separately on ranked paths) that fell strictly inside an
    /// unresolved cliff interval reported by `unresolved_cliff_at`.
    evaluated_footprints_in_unresolved_cliff: Vec<(u64, UnresolvedCliff)>,
    /// Failure returned when selecting hold-out midpoints from Fresh A's
    /// calibrated knots (`select_holdout_midpoints`); must be `None` (never
    /// silently skipped).
    holdout_midpoint_selection_error: Option<String>,
    marginal_common: usize,
    marginal_resolved: usize,
    marginal_unresolved_a: usize,
    marginal_unresolved_b: usize,
    marginal_invalid_drifts: usize,
    marginal_median_drift_pct: f64,
    marginal_max_drift_pct: f64,
    gpu_issue: Vec<ServiceDriftCheck>,
    missing_services: Vec<&'static str>,
    scalar_count: usize,
    scalar_median_drift_pct: f64,
    scalar_max_drift_pct: f64,
    scalar_dispatch_mismatches: usize,
    matrix_count: usize,
    matrix_median_drift_pct: f64,
    matrix_max_drift_pct: f64,
    matrix_dispatch_mismatches: usize,
}

impl DriftGateReport {
    fn check(&self) -> Result<(), Vec<String>> {
        let mut failures = Vec::new();
        if !self.missing_services.is_empty() {
            failures.push(format!(
                "missing required calibrated services: {:?}",
                self.missing_services
            ));
        }
        if !self.fma_drift_pct.is_finite() || self.fma_drift_pct >= 10.0 {
            failures.push(format!(
                "VectorF32 / FMA drift {:.3}% >= 10.0%",
                self.fma_drift_pct
            ));
        }
        if !self.launch_origin_eq {
            failures.push("Launch DispatchEstimatorOrigin diverged between Fresh A and Fresh B".into());
        }
        if !self.launch_drift_pct.is_finite() || self.launch_drift_pct >= 35.0 {
            failures.push(format!(
                "Launch drift {:.3}% >= 35.0%",
                self.launch_drift_pct
            ));
        }
        if !self.load_store_drift_pct.is_finite() || self.load_store_drift_pct >= 20.0 {
            failures.push(format!(
                "LoadStore drift {:.3}% >= 20.0%",
                self.load_store_drift_pct
            ));
        }
        if !self.curve_ab_median_drift_pct.is_finite() || self.curve_ab_median_drift_pct >= 10.0 {
            failures.push(format!(
                "ReadCurve common-footprint median drift {:.3}% >= 10.0% (max={:.3}%)",
                self.curve_ab_median_drift_pct, self.curve_ab_max_drift_pct
            ));
        }
        if self.unresolved_cliffs_a.len() != self.unresolved_cliffs_b.len() {
            failures.push(format!(
                "unresolved working-set cliff count diverged between Fresh A ({}) and Fresh B ({})",
                self.unresolved_cliffs_a.len(),
                self.unresolved_cliffs_b.len()
            ));
        }
        if self.unresolved_cliffs_a.len() > 2 || self.unresolved_cliffs_b.len() > 2 {
            failures.push(format!(
                "excessive unresolved working-set cliffs (A={}, B={}, limit <= 2)",
                self.unresolved_cliffs_a.len(),
                self.unresolved_cliffs_b.len()
            ));
        }
        for ca in &self.unresolved_cliffs_a {
            if !self.unresolved_cliffs_b.iter().any(|cb| ca.overlaps(*cb)) {
                failures.push(format!(
                    "unresolved cliff [{}, {}] bytes in Fresh A has no overlapping interval in Fresh B ({:?})",
                    ca.lo_bytes, ca.hi_bytes, self.unresolved_cliffs_b
                ));
            }
        }
        for cb in &self.unresolved_cliffs_b {
            if !self.unresolved_cliffs_a.iter().any(|ca| cb.overlaps(*ca)) {
                failures.push(format!(
                    "unresolved cliff [{}, {}] bytes in Fresh B has no overlapping interval in Fresh A ({:?})",
                    cb.lo_bytes, cb.hi_bytes, self.unresolved_cliffs_a
                ));
            }
        }
        if let Some(err) = &self.holdout_midpoint_selection_error {
            failures.push(format!(
                "hold-out midpoint selection failed on calibrated working-set curve: {err}"
            ));
        }
        if !self.evaluated_footprints_in_unresolved_cliff.is_empty() {
            failures.push(format!(
                "evaluated Fresh A/B working-set footprint(s) (knots / hold-out midpoints) landed inside an unresolved cliff interval: {:?}",
                self.evaluated_footprints_in_unresolved_cliff
            ));
        }
        if self.marginal_invalid_drifts > 0 {
            failures.push(format!(
                "{} common repeated-read marginals had invalid (non-positive/non-finite) drift",
                self.marginal_invalid_drifts
            ));
        }
        if self.is_gpu {
            for expected in ["GpuGroup", "GpuFmaStep", "GpuFmaWave"] {
                match self.gpu_issue.iter().find(|s| s.name == expected) {
                    None => failures.push(format!("missing GPU issue check for {expected}")),
                    Some(check) => {
                        if !check.dispatch_parity {
                            failures.push(format!(
                                "{expected} includes_dispatch() parity mismatch between Fresh A and Fresh B"
                            ));
                        }
                        if !check.drift_pct.is_finite() || check.drift_pct >= 20.0 {
                            failures.push(format!(
                                "{expected} drift {:.3}% >= 20.0%",
                                check.drift_pct
                            ));
                        }
                    }
                }
            }
            if self.marginal_common < 2 {
                failures.push(format!(
                    "expected >= 2 common GPU working-set knots for repeat marginal check, got {}",
                    self.marginal_common
                ));
            } else if self.marginal_resolved * 2 < self.marginal_common {
                failures.push(format!(
                    "insufficient resolved repeated-read marginals on GPU ({}/{} < 50%, unres_a={}, unres_b={})",
                    self.marginal_resolved,
                    self.marginal_common,
                    self.marginal_unresolved_a,
                    self.marginal_unresolved_b
                ));
            }
        }
        if self.marginal_resolved > 0
            && (!self.marginal_median_drift_pct.is_finite()
                || self.marginal_median_drift_pct >= 25.0)
        {
            failures.push(format!(
                "repeated-read marginal median drift {:.3}% >= 25.0% (max={:.3}%)",
                self.marginal_median_drift_pct, self.marginal_max_drift_pct
            ));
        }
        if self.scalar_count > 0 {
            if self.scalar_dispatch_mismatches > 0 {
                failures.push(format!(
                    "{} scalar service(s) flipped includes_dispatch() between Fresh A and Fresh B",
                    self.scalar_dispatch_mismatches
                ));
            }
            if !self.scalar_median_drift_pct.is_finite() || self.scalar_median_drift_pct >= 15.0 {
                failures.push(format!(
                    "scalar median drift {:.3}% >= 15.0%",
                    self.scalar_median_drift_pct
                ));
            }
            if !self.scalar_max_drift_pct.is_finite() || self.scalar_max_drift_pct >= 35.0 {
                failures.push(format!(
                    "scalar max drift {:.3}% >= 35.0%",
                    self.scalar_max_drift_pct
                ));
            }
        }
        if self.matrix_count > 0 {
            if self.matrix_dispatch_mismatches > 0 {
                failures.push(format!(
                    "{} matrix atom(s) flipped includes_dispatch() between Fresh A and Fresh B",
                    self.matrix_dispatch_mismatches
                ));
            }
            if !self.matrix_median_drift_pct.is_finite() || self.matrix_median_drift_pct >= 15.0 {
                failures.push(format!(
                    "matrix median drift {:.3}% >= 15.0%",
                    self.matrix_median_drift_pct
                ));
            }
            if !self.matrix_max_drift_pct.is_finite() || self.matrix_max_drift_pct >= 25.0 {
                failures.push(format!(
                    "matrix max drift {:.3}% >= 25.0%",
                    self.matrix_max_drift_pct
                ));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures)
        }
    }
}

/// Compare two independent calibrated [`OperationalReads`] curves across their
/// shared calibrated domain (union of all observed knots plus interior
/// midpoints), so cross-opening consistency is measured even when adaptive
/// cliff bisection inserts slightly different knot lists in A vs B.
fn evaluate_ab_curve_consistency(
    curve_a: &OperationalReads,
    curve_b: &OperationalReads,
) -> Result<(usize, f64, f64), String> {
    let obs_a = curve_a.observations();
    let obs_b = curve_b.observations();
    if obs_a.is_empty() || obs_b.is_empty() {
        return Err("empty OperationalReads curve".into());
    }
    let min_a = obs_a.last().unwrap().key().bytes();
    let max_a = obs_a.first().unwrap().key().bytes();
    let min_b = obs_b.last().unwrap().key().bytes();
    let max_b = obs_b.first().unwrap().key().bytes();
    let shared_lo = min_a.max(min_b);
    let shared_hi = max_a.min(max_b);
    if shared_lo >= shared_hi {
        return Err(format!(
            "disjoint calibrated working-set domains [{min_a}, {max_a}] vs [{min_b}, {max_b}]"
        ));
    }
    let mut union_knots = BTreeSet::new();
    for o in obs_a.iter().chain(obs_b.iter()) {
        let b = o.key().bytes();
        if (shared_lo..=shared_hi).contains(&b) {
            union_knots.insert(b);
        }
    }
    let sorted: Vec<u64> = union_knots.iter().copied().collect();
    let mut probes = sorted.clone();
    for pair in sorted.windows(2) {
        let mid = pair[0] + (pair[1] - pair[0]) / 2;
        if mid > pair[0] && mid < pair[1] {
            probes.push(mid);
        }
    }
    let mut drifts = Vec::with_capacity(probes.len());
    for bytes in probes {
        let ra = curve_a.interpolated_samples(bytes).nominal();
        let rb = curve_b.interpolated_samples(bytes).nominal();
        drifts.push(relative_drift(ra, rb)?);
    }
    if drifts.is_empty() {
        return Err("no common footprints in shared calibrated domain".into());
    }
    let max_drift = drifts.iter().copied().fold(0.0_f64, f64::max);
    let med_drift = median_f64(&mut drifts);
    Ok((drifts.len(), med_drift, max_drift))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileDigestEntry {
    len: u64,
    sha256: [u8; 32],
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

type TreeSnapshot = BTreeMap<PathBuf, FileDigestEntry>;

/// Recursively snapshot every regular file under `root` by relative path, byte
/// length, SHA-256 content hash, and (on Unix) `(dev, ino)` identity.
///
/// Note: `seismic_io::store::read_used` (`io/store.rs:443`) intentionally calls
/// `used()` to refresh `mtime` as an LRU hint on owner-mutable files, so
/// read-only artifact immutability is proven by `chmod 0o555`/`0o444` plus exact
/// `(rel_path, len, sha256, dev, ino)` equality (zero creations, deletions,
/// replacements, or payload mutations), while `probe_runs == 0 && probe_misses == 0`
/// proves zero live hardware/capability probes were invoked.
fn snapshot_tree_digests(root: &Path) -> Result<TreeSnapshot, String> {
    let mut snapshot = TreeSnapshot::new();
    collect_tree_digests(root, root, &mut snapshot)?;
    Ok(snapshot)
}

fn collect_tree_digests(base: &Path, dir: &Path, out: &mut TreeSnapshot) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("read_dir {} failed: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry in {} failed: {e}", dir.display()))?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("metadata {} failed: {e}", path.display()))?;
        if meta.is_dir() {
            collect_tree_digests(base, &path, out)?;
        } else if meta.is_file() {
            let bytes =
                fs::read(&path).map_err(|e| format!("read {} failed: {e}", path.display()))?;
            let digest: [u8; 32] = Sha256::digest(&bytes).into();
            let rel = path
                .strip_prefix(base)
                .map_err(|e| format!("strip_prefix {} failed: {e}", path.display()))?
                .to_path_buf();
            #[cfg(unix)]
            let (dev, ino) = {
                use std::os::unix::fs::MetadataExt;
                (meta.dev(), meta.ino())
            };
            out.insert(
                rel,
                FileDigestEntry {
                    len: meta.len(),
                    sha256: digest,
                    #[cfg(unix)]
                    dev,
                    #[cfg(unix)]
                    ino,
                },
            );
        }
    }
    Ok(())
}

/// Assert that `root`'s entire file tree has identical file set, byte lengths,
/// SHA-256 payload digests, and (on Unix) `(dev, ino)` identities compared to
/// `before`.
fn verify_tree_unchanged(root: &Path, before: &TreeSnapshot) -> Result<(), String> {
    let after = snapshot_tree_digests(root)?;
    if after == *before {
        return Ok(());
    }
    let mut diffs = Vec::new();
    for (path, b) in before {
        match after.get(path) {
            None => diffs.push(format!("deleted: {}", path.display())),
            Some(a) if a != b => diffs.push(format!(
                "mutated: {} (len {} -> {}, hash_eq={})",
                path.display(),
                b.len,
                a.len,
                b.sha256 == a.sha256
            )),
            Some(_) => {}
        }
    }
    for path in after.keys() {
        if !before.contains_key(path) {
            diffs.push(format!("created: {}", path.display()));
        }
    }
    Err(format!(
        "read-only cache tree {} was modified: {}",
        root.display(),
        diffs.join("; ")
    ))
}

/// Recursively set every file (`0o444`) and directory (`0o555`) under `root`
/// read-only (post-order on directories so children are updated before locking
/// their parent directory).
fn set_tree_readonly(root: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(root)
        .map_err(|e| format!("metadata {} failed: {e}", root.display()))?;
    if meta.is_dir() {
        for entry in
            fs::read_dir(root).map_err(|e| format!("read_dir {} failed: {e}", root.display()))?
        {
            let entry =
                entry.map_err(|e| format!("dir entry {} failed: {e}", root.display()))?;
            set_tree_readonly(&entry.path())?;
        }
        set_readonly_mode(root, true)?;
    } else if meta.is_file() {
        set_readonly_mode(root, false)?;
    }
    Ok(())
}

/// Recursively restore writable owner permissions (`0o755` dirs, `0o644` files)
/// in pre-order so directories are unlocked before descending into children.
fn set_tree_writable(root: &Path) -> Result<(), String> {
    if !root.exists() {
        return Ok(());
    }
    let meta = fs::symlink_metadata(root)
        .map_err(|e| format!("metadata {} failed: {e}", root.display()))?;
    if meta.is_dir() {
        set_writable_mode(root, true)?;
        for entry in
            fs::read_dir(root).map_err(|e| format!("read_dir {} failed: {e}", root.display()))?
        {
            let entry =
                entry.map_err(|e| format!("dir entry {} failed: {e}", root.display()))?;
            set_tree_writable(&entry.path())?;
        }
    } else if meta.is_file() {
        set_writable_mode(root, false)?;
    }
    Ok(())
}

/// Recursively copy `src` into `dst` (creating fresh writable directories and
/// files), omitting any file whose path relative to `src` equals `omit_rel`.
/// Returns the exact count of omitted entries so callers can assert the target
/// artifact was actually present and removed.
fn copy_tree_omitting_relative(
    src: &Path,
    dst: &Path,
    omit_rel: &Path,
) -> Result<usize, String> {
    let mut omitted = 0usize;
    copy_tree_omitting_inner(src, src, dst, omit_rel, &mut omitted)?;
    Ok(omitted)
}

fn copy_tree_omitting_inner(
    base_src: &Path,
    cur_src: &Path,
    cur_dst: &Path,
    omit_rel: &Path,
    omitted: &mut usize,
) -> Result<(), String> {
    fs::create_dir_all(cur_dst)
        .map_err(|e| format!("create_dir_all {} failed: {e}", cur_dst.display()))?;
    let entries = fs::read_dir(cur_src)
        .map_err(|e| format!("read_dir {} failed: {e}", cur_src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry in {} failed: {e}", cur_src.display()))?;
        let src_path = entry.path();
        let rel = src_path
            .strip_prefix(base_src)
            .map_err(|e| format!("strip_prefix {} failed: {e}", src_path.display()))?;
        if rel == omit_rel {
            *omitted += 1;
            continue;
        }
        let dst_path = cur_dst.join(entry.file_name());
        let meta = fs::symlink_metadata(&src_path)
            .map_err(|e| format!("metadata {} failed: {e}", src_path.display()))?;
        if meta.is_dir() {
            copy_tree_omitting_inner(base_src, &src_path, &dst_path, omit_rel, omitted)?;
        } else if meta.is_file() {
            let bytes = fs::read(&src_path)
                .map_err(|e| format!("read {} failed: {e}", src_path.display()))?;
            fs::write(&dst_path, &bytes)
                .map_err(|e| format!("write {} failed: {e}", dst_path.display()))?;
        }
    }
    Ok(())
}

/// Captured `"device calibration"` tracing receipt from
/// `seismic_runtime::hardware_profile::load_or_probe`, recording primary
/// `profile_origin`, secondary `services_origin`, and `service_key`
/// (`profile_id`) separately.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct CalibrationOriginReceipt {
    profile_origin: String,
    services_origin: String,
    service_key: String,
}

#[derive(Default)]
struct CalibrationEventVisitor {
    message: Option<String>,
    profile: Option<String>,
    services: Option<String>,
    profile_id: Option<String>,
}

impl CalibrationEventVisitor {
    fn record_value(&mut self, name: &str, value: String) {
        match name {
            "message" => self.message = Some(value),
            "profile" => self.profile = Some(value),
            "services" => self.services = Some(value),
            "profile_id" => self.profile_id = Some(value),
            _ => {}
        }
    }
}

impl tracing::field::Visit for CalibrationEventVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.record_value(field.name(), value.to_owned());
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.record_value(field.name(), format!("{value:?}"));
    }
}

struct CalibrationOriginCapture {
    events: Arc<Mutex<Vec<CalibrationOriginReceipt>>>,
}

impl tracing::Subscriber for CalibrationOriginCapture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.level() <= &tracing::Level::DEBUG
    }

    fn register_callsite(
        &self,
        metadata: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        if self.enabled(metadata) {
            tracing::subscriber::Interest::always()
        } else {
            tracing::subscriber::Interest::never()
        }
    }

    fn max_level_hint(&self) -> Option<tracing::metadata::LevelFilter> {
        Some(tracing::metadata::LevelFilter::DEBUG)
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut visitor = CalibrationEventVisitor::default();
        event.record(&mut visitor);
        if visitor.message.as_deref() == Some("device calibration") {
            let profile_origin = visitor
                .profile
                .expect("device calibration event missing `profile` field");
            let services_origin = visitor
                .services
                .expect("device calibration event missing `services` field");
            let service_key = visitor
                .profile_id
                .expect("device calibration event missing `profile_id` field");
            self.events
                .lock()
                .expect("calibration events mutex poisoned")
                .push(CalibrationOriginReceipt {
                    profile_origin,
                    services_origin,
                    service_key,
                });
        }
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

/// Run `f` under a thread-local `tracing::Subscriber` that captures the
/// `"device calibration"` receipt(s) emitted by `load_or_probe`.
fn capture_calibration_origins<T>(f: impl FnOnce() -> T) -> (T, Vec<CalibrationOriginReceipt>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let subscriber = CalibrationOriginCapture {
        events: Arc::clone(&events),
    };
    let out = tracing::subscriber::with_default(subscriber, f);
    let captured = events
        .lock()
        .expect("calibration events mutex poisoned")
        .clone();
    (out, captured)
}

fn require_single_calibration_origin(
    context: &str,
    mut receipts: Vec<CalibrationOriginReceipt>,
) -> CalibrationOriginReceipt {
    assert_eq!(
        receipts.len(),
        1,
        "{context}: expected exactly 1 `device calibration` event, captured {receipts:?}"
    );
    let receipt = receipts.remove(0);
    assert!(
        matches!(receipt.profile_origin.as_str(), "Measured" | "Restored"),
        "{context}: unexpected profile_origin {:?}",
        receipt.profile_origin
    );
    assert!(
        matches!(receipt.services_origin.as_str(), "Measured" | "Restored"),
        "{context}: unexpected services_origin {:?}",
        receipt.services_origin
    );
    assert!(
        !receipt.service_key.is_empty(),
        "{context}: empty service_key (`profile_id`) in calibration event"
    );
    receipt
}

#[cfg(unix)]
fn set_readonly_mode(path: &Path, is_dir: bool) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mode = if is_dir { 0o555 } else { 0o444 };
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
        .map_err(|e| format!("chmod {:o} {} failed: {e}", mode, path.display()))
}

#[cfg(not(unix))]
fn set_readonly_mode(path: &Path, is_dir: bool) -> Result<(), String> {
    if !is_dir {
        let mut perms = fs::metadata(path)
            .map_err(|e| format!("metadata {} failed: {e}", path.display()))?
            .permissions();
        perms.set_readonly(true);
        fs::set_permissions(path, perms)
            .map_err(|e| format!("set_readonly {} failed: {e}", path.display()))?;
    }
    Ok(())
}

#[cfg(unix)]
fn set_writable_mode(path: &Path, is_dir: bool) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mode = if is_dir { 0o755 } else { 0o644 };
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
        .map_err(|e| format!("chmod {:o} {} failed: {e}", mode, path.display()))
}

#[cfg(not(unix))]
fn set_writable_mode(path: &Path, is_dir: bool) -> Result<(), String> {
    if !is_dir {
        let mut perms = fs::metadata(path)
            .map_err(|e| format!("metadata {} failed: {e}", path.display()))?
            .permissions();
        perms.set_readonly(false);
        fs::set_permissions(path, perms)
            .map_err(|e| format!("set_writable {} failed: {e}", path.display()))?;
    }
    Ok(())
}

/// RAII temporary directory that unlocks read-only permissions before cleanup.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{seq}_{nanos}"));
        fs::create_dir_all(&path)
            .unwrap_or_else(|e| panic!("failed to create temp dir {}: {e}", path.display()));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = set_tree_writable(&self.path);
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Exact mechanism accounting for split-K candidate generation, BnB exclusion,
/// and unexcluded survivors indexed 1:1 over provider alternative ordinals.
#[derive(Clone, Debug, PartialEq)]
struct SplitKMechanismAccounting {
    generated_total: usize,
    generated_split_k_count: usize,
    generated_by_s: BTreeMap<u32, usize>,
    bnb_excluded_spans: usize,
    bnb_excluded_total: usize,
    bnb_excluded_split_k_count: usize,
    bnb_excluded_by_s: BTreeMap<u32, usize>,
    unexcluded_total: usize,
    unexcluded_split_k_count: usize,
    unexcluded_by_s: BTreeMap<u32, usize>,
    ceiling_us: Option<f64>,
    min_excluded_lower_us: Option<f64>,
}

fn account_split_k_mechanism(
    ordinal_splits: &[u32],
    exclusions: Option<&FormationExclusions>,
) -> Result<SplitKMechanismAccounting, String> {
    let mut generated_by_s = BTreeMap::<u32, usize>::new();
    let mut generated_split_k_count = 0usize;
    for &s in ordinal_splits {
        *generated_by_s.entry(s).or_default() += 1;
        if s >= 2 {
            generated_split_k_count += 1;
        }
    }

    let mut excluded_ordinals = BTreeSet::<usize>::new();
    let (bnb_excluded_spans, ceiling_us, min_excluded_lower_us) = match exclusions {
        None => (0, None, None),
        Some(ex) => {
            for span in &ex.spans {
                for range in &span.domain.alternatives {
                    if range.end > ordinal_splits.len() {
                        return Err(format!(
                            "FormationExclusions ordinal range {range:?} exceeds generated domain len {}",
                            ordinal_splits.len()
                        ));
                    }
                    for ord in range.clone() {
                        excluded_ordinals.insert(ord);
                    }
                }
            }
            let min_lower = ex.spans.iter().map(|s| s.lower_us).reduce(f64::min);
            (ex.spans.len(), Some(ex.ceiling_us), min_lower)
        }
    };

    let mut bnb_excluded_by_s = BTreeMap::<u32, usize>::new();
    let mut bnb_excluded_split_k_count = 0usize;
    let mut unexcluded_by_s = BTreeMap::<u32, usize>::new();
    let mut unexcluded_split_k_count = 0usize;
    for (ord, &s) in ordinal_splits.iter().enumerate() {
        if excluded_ordinals.contains(&ord) {
            *bnb_excluded_by_s.entry(s).or_default() += 1;
            if s >= 2 {
                bnb_excluded_split_k_count += 1;
            }
        } else {
            *unexcluded_by_s.entry(s).or_default() += 1;
            if s >= 2 {
                unexcluded_split_k_count += 1;
            }
        }
    }

    let generated_total = ordinal_splits.len();
    let bnb_excluded_total = excluded_ordinals.len();
    let unexcluded_total = generated_total - bnb_excluded_total;

    Ok(SplitKMechanismAccounting {
        generated_total,
        generated_split_k_count,
        generated_by_s,
        bnb_excluded_spans,
        bnb_excluded_total,
        bnb_excluded_split_k_count,
        bnb_excluded_by_s,
        unexcluded_total,
        unexcluded_split_k_count,
        unexcluded_by_s,
        ceiling_us,
        min_excluded_lower_us,
    })
}

fn alternative_split_k_partitions(alt: &RegionAlternative) -> u32 {
    let mut max_s = 1u32;
    for unit in &alt.launch_units {
        if let TypedOpExecutionPayload::ContractMap(
            ContractMapPayload::ContractMultiRowWarp { realization, .. },
        ) = &unit.payload
        {
            if let Some(split) = &realization.split {
                max_s = max_s.max(split.partitions);
            }
        }
    }
    max_s
}

fn gpu_scalar_op_to_cpu_op(op: GpuScalarOp) -> CpuScalarOp {
    match op {
        GpuScalarOp::Universal(u) => match u {
            GpuUniversalScalarOp::StrictDivF32 => CpuScalarOp::StrictDivF32,
            GpuUniversalScalarOp::StrictSqrtF32 => CpuScalarOp::StrictSqrtF32,
            GpuUniversalScalarOp::StrictNegF32 => CpuScalarOp::StrictNegF32,
            GpuUniversalScalarOp::StrictExpF32 => CpuScalarOp::StrictExpF32,
            GpuUniversalScalarOp::StrictMaxF32 => CpuScalarOp::StrictMaxF32,
            GpuUniversalScalarOp::StrictTanhF32 => CpuScalarOp::StrictTanhF32,
            GpuUniversalScalarOp::StrictUpperF32 => CpuScalarOp::StrictUpperF32,
            GpuUniversalScalarOp::StrictLowerF32 => CpuScalarOp::StrictLowerF32,
            GpuUniversalScalarOp::F16Roundtrip => CpuScalarOp::F16Roundtrip,
            GpuUniversalScalarOp::Bf16Roundtrip => CpuScalarOp::Bf16Roundtrip,
            GpuUniversalScalarOp::I32ToF32 => CpuScalarOp::I32ToF32,
            GpuUniversalScalarOp::RhtSign => CpuScalarOp::RhtSign,
            GpuUniversalScalarOp::RsqrtF32 => CpuScalarOp::RsqrtF32,
            GpuUniversalScalarOp::DivF32 => CpuScalarOp::DivF32,
            GpuUniversalScalarOp::Exp2F32 => CpuScalarOp::Exp2F32,
            GpuUniversalScalarOp::BitOrU32 => CpuScalarOp::BitOrU32,
            GpuUniversalScalarOp::CmpSelectF32 => CpuScalarOp::CmpSelectF32,
            GpuUniversalScalarOp::CmpSelectI32 => CpuScalarOp::CmpSelectI32,
        },
        GpuScalarOp::NarrowCvt(n) => match n {
            GpuNarrowCvtOp::F16ToF32 => CpuScalarOp::F16ToF32,
            GpuNarrowCvtOp::F32ToF16 => CpuScalarOp::F32ToF16,
            GpuNarrowCvtOp::Bf16ToF32 => CpuScalarOp::Bf16ToF32,
            GpuNarrowCvtOp::F32ToBf16 => CpuScalarOp::F32ToBf16,
        },
    }
}

/// Verify that EVERY legal scalar operation on `physics` prices through the
/// shared resource-service evaluator with zero `MissingServiceRates::SCALAR`
/// and zero missing service bits.
fn verify_zero_missing_scalar_rates(physics: &DevicePhysics) {
    match physics.execution() {
        ExecutionPhysics::Gpu(_) => {
            let ops = physics.spec().gpu_scalar_ops();
            assert!(
                !ops.is_empty(),
                "GPU DeviceSpec must expose universal scalar ops"
            );
            for op in ops {
                let sample = physics
                    .get_samples(PhysicalService::GpuScalar(op))
                    .unwrap_or_else(|e| panic!("missing calibrated GPU scalar op {op:?}: {e}"));
                assert!(
                    sample.nominal().is_finite() && sample.nominal() > 0.0,
                    "invalid calibrated GPU scalar rate for {op:?}: {sample:?}"
                );
                let mut demand = ResourceServiceDemand {
                    launch_count: 1,
                    ..Default::default()
                };
                demand
                    .arithmetic
                    .set(gpu_scalar_op_to_cpu_op(op), EventDemand::Exact(4096));
                let (cost, load) = project_resource_services(&demand, physics)
                    .unwrap_or_else(|e| panic!("project_resource_services failed for {op:?}: {e}"));
                assert!(
                    !load.missing.contains(MissingServiceRates::SCALAR),
                    "GPU scalar op {op:?} produced missing |= Rate::SCALAR: {:?}",
                    load.missing
                );
                assert!(
                    load.missing.is_empty(),
                    "GPU scalar op {op:?} left missing rates: {:?}",
                    load.missing
                );
                let full = evaluate_resource_services(&demand, physics)
                    .unwrap_or_else(|e| panic!("evaluate_resource_services failed for {op:?}: {e}"));
                assert!(
                    cost.total_us.is_finite()
                        && cost.total_us > 0.0
                        && full.total_us == cost.total_us,
                    "GPU scalar op {op:?} produced invalid cost: {cost:?} vs {full:?}"
                );
            }
        }
        ExecutionPhysics::Cpu(_) => {
            let lanes = physics
                .spec()
                .cpu_simd_lanes()
                .expect("CPU ExecutionPhysics requires cpu_simd_lanes");
            assert!(lanes >= 1, "CPU SIMD lanes must be >= 1");
            for active_lanes in 1..=lanes {
                for op in CpuScalarOp::ALL {
                    let sample = physics
                        .get_samples(PhysicalService::CpuScalar(op, active_lanes))
                        .unwrap_or_else(|e| {
                            panic!("missing calibrated CPU scalar op {op:?}@{active_lanes}: {e}")
                        });
                    assert!(
                        sample.nominal().is_finite() && sample.nominal() > 0.0,
                        "invalid calibrated CPU scalar rate for {op:?}@{active_lanes}: {sample:?}"
                    );
                    let mut demand = ResourceServiceDemand {
                        launch_count: 1,
                        ..Default::default()
                    };
                    demand.arithmetic.set(op, EventDemand::Exact(64));
                    demand.arithmetic =
                        demand
                            .arithmetic
                            .packetize(active_lanes, u64::from(active_lanes), 1, 0);
                    let (cost, load) =
                        project_resource_services(&demand, physics).unwrap_or_else(|e| {
                            panic!(
                                "project_resource_services failed for {op:?}@{active_lanes}: {e}"
                            )
                        });
                    assert!(
                        !load.missing.contains(MissingServiceRates::SCALAR),
                        "CPU scalar op {op:?}@{active_lanes} produced missing |= Rate::SCALAR: {:?}",
                        load.missing
                    );
                    assert!(
                        load.missing.is_empty(),
                        "CPU scalar op {op:?}@{active_lanes} left missing rates: {:?}",
                        load.missing
                    );
                    let full = evaluate_resource_services(&demand, physics).unwrap_or_else(|e| {
                        panic!("evaluate_resource_services failed for {op:?}@{active_lanes}: {e}")
                    });
                    assert!(
                        cost.total_us.is_finite()
                            && cost.total_us > 0.0
                            && full.total_us == cost.total_us,
                        "CPU scalar op {op:?}@{active_lanes} produced invalid cost: {cost:?} vs {full:?}"
                    );
                }
            }
        }
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn decode_hex(hex: &str) -> Result<Vec<u8>, String> {
    if !hex.len().is_multiple_of(2) {
        return Err(format!("odd hex length {}", hex.len()));
    }
    (0..hex.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&hex[i..i + 2], 16)
                .map_err(|e| format!("invalid hex byte at {i}: {e}"))
        })
        .collect()
}

fn encode_selector_env(selector: &ExecutorSelector) -> String {
    let bytes = postcard::to_allocvec(selector).expect("ExecutorSelector serializes");
    encode_hex(&bytes)
}

fn decode_selector_env(hex: &str) -> ExecutorSelector {
    let bytes = decode_hex(hex).expect("valid selector hex");
    postcard::from_bytes(&bytes).expect("valid postcard ExecutorSelector")
}

/// Deterministically choose a canonical available executor for `backend`
/// (sorted by `selector.to_string()`), or resolve an explicitly pinned
/// `ExecutorSelector` so multi-GPU hosts (e.g. `2x-rtx5090`) always open the
/// exact same physical device across Fresh A, Read-Only Restore A, and Fresh B.
fn resolve_canonical_executor(
    devices: &Devices,
    backend: BackendName,
    pinned_selector: Option<ExecutorSelector>,
) -> (ExecutorId, ExecutorSelector) {
    if let Some(selector) = pinned_selector {
        let id = devices
            .resolve(selector)
            .unwrap_or_else(|e| panic!("pinned executor {selector} missing on reopen: {e}"));
        return (id, selector);
    }
    let topology = devices.topology();
    let mut matching: Vec<(String, ExecutorId, ExecutorSelector)> = topology
        .executors()
        .iter()
        .filter(|e| e.backend() == backend && *e.availability() == Availability::Available)
        .map(|e| (e.selector().to_string(), e.id(), e.selector()))
        .collect();
    matching.sort_by(|a, b| a.0.cmp(&b.0));
    let (_, id, selector) = matching
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("no available {backend:?} executor discovered"));
    (id, selector)
}

/// Open an isolated `DeviceInner` for an exact `ExecutorId` with its own fresh
/// in-memory `ProgramStore` and dedicated unbounded store tallies so cold
/// compilations and counters never collide with other tests.
fn open_isolated_executor(
    devices: &Devices,
    executor_id: ExecutorId,
) -> Result<Arc<DeviceInner>, OpenError> {
    let stores: Vec<Arc<dyn Store>> = devices
        .reached_stores(executor_id)
        .into_iter()
        .map(|store_id| {
            Arc::new(seismic_memory::entry::Tally::unbounded(store_id)) as Arc<dyn Store>
        })
        .collect();
    let options = DeviceOptions {
        artifacts: Some(Arc::new(ProgramStore::new(Arc::new(
            MemoryStore::default(),
        )))),
        graph_cost: None,
    };
    devices.open_own(executor_id, options, stores)
}

fn parse_backend_name(name: &str) -> BackendName {
    match name {
        "cpu" => BackendName::Cpu,
        "metal" => BackendName::Metal,
        "cuda" => BackendName::Cuda,
        "vulkan" => BackendName::Vulkan,
        other => panic!("unknown backend name {other:?}"),
    }
}

fn target_backends_for_hardware_test() -> Vec<BackendName> {
    let requested = registry::requested_test_backend();
    registry::record_test_asked(requested);
    if let Some(backend) = requested {
        return vec![backend];
    }
    let devices = Devices::discover(&[]).expect("discover available host devices");
    let topology = devices.topology();
    let mut seen = BTreeSet::new();
    let mut backends = Vec::new();
    for executor in topology.executors() {
        if *executor.availability() != Availability::Available {
            continue;
        }
        let b = executor.backend();
        if seen.insert(b.as_str()) {
            backends.push(b);
        }
    }
    assert!(
        !backends.is_empty(),
        "no available Seismic executors discovered on this host"
    );
    backends
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CalibrationSnapshot {
    backend: String,
    selector: ExecutorSelector,
    device_id: String,
    tuning_identity: String,
    identity: Identity,
    device_spec: DeviceSpec,
    profile: HardwareProfile,
    record: CalibrationRecord,
    profile_origin: String,
    services_origin: String,
    service_key: String,
    probe_runs: u64,
    probe_misses: u64,
    declared_matrix_atoms: usize,
    legal_matrix_atoms: usize,
    calibrated_matrix_atoms: usize,
    amx_tile_input: Option<String>,
    amx_tile_session_ops_per_ns: Option<f64>,
}

fn run_calibration_child(
    mode: &str,
    backend_str: &str,
    pinned_selector: Option<ExecutorSelector>,
    out_path: &Path,
) {
    let backend = parse_backend_name(backend_str);
    let devices = Devices::discover(&[]).expect("child discover devices");
    let (executor_id, selector) = resolve_canonical_executor(&devices, backend, pinned_selector);
    let (open_res, origin_events) =
        capture_calibration_origins(|| open_isolated_executor(&devices, executor_id));
    let device = open_res.unwrap_or_else(|e| {
        panic!("child ({mode}) failed to open {backend:?} ({selector}): {e}")
    });
    let origin = require_single_calibration_origin(
        &format!("child ({mode}) on {backend:?} ({selector})"),
        origin_events,
    );

    // Touch a 1-element device tensor so live device execution is exercised and
    // `mrig`'s test recorder credits the backend work.
    let charges = Charges::tally(&device);
    let u32_repr = representation("u32").expect("u32 representation");
    let probe_buf = TensorInner::zeros(&charges, u32_repr, &[1])
        .unwrap_or_else(|e| panic!("child ({mode}) failed to allocate 1-u32 tensor: {e}"));
    let readback = probe_buf
        .read_to_host()
        .unwrap_or_else(|e| panic!("child ({mode}) failed to read back 1-u32 tensor: {e}"));
    assert_eq!(readback, [0u8; 4]);

    let physics = device.device_physics();
    let spec = device.device_spec();
    let profile = device.hardware_profile();
    let record = physics.observations();

    // Structural invariants on every live calibration opening.
    assert!(
        !physics.required_services().is_empty(),
        "child ({mode}): required_services must be non-empty"
    );
    assert!(
        physics.memory().curve().observations().len() >= 2,
        "child ({mode}): working-set curve must contain >= 2 knots"
    );
    assert!(
        matches!(
            physics.launch_origin(),
            DispatchEstimatorOrigin::DifferentialSlope | DispatchEstimatorOrigin::AmortizedBatch
        ),
        "child ({mode}): unexpected launch_origin {:?}",
        physics.launch_origin()
    );
    assert!(
        physics.launch().is_finite() && physics.launch() > 0.0,
        "child ({mode}): invalid launch rate {}",
        physics.launch()
    );
    assert!(
        physics.vector_f32().is_finite() && physics.vector_f32() > 0.0,
        "child ({mode}): invalid vector_f32 rate {}",
        physics.vector_f32()
    );
    assert!(
        physics.load_store().is_finite() && physics.load_store() > 0.0,
        "child ({mode}): invalid load_store rate {}",
        physics.load_store()
    );

    // Matrix atom & AMX coverage invariants.
    let declared_matrix_atoms = spec.capabilities().matrix_atoms.len();
    let legal_matrix_atoms = spec.legal_matrix_atoms().len();
    let calibrated_matrix_atoms = physics.matrices().len();
    assert_eq!(
        calibrated_matrix_atoms, legal_matrix_atoms,
        "child ({mode}): calibrated matrix atom count ({calibrated_matrix_atoms}) != legal count ({legal_matrix_atoms})"
    );
    let amx_tile_input = spec.amx_tile_input().map(|elem| format!("{elem:?}"));
    let amx_tile_session_ops_per_ns = match spec.amx_tile_input() {
        Some(_) => {
            let rate = physics
                .get(PhysicalService::CpuTileSession)
                .unwrap_or_else(|e| panic!("child ({mode}): AMX tile input present but CpuTileSession missing: {e}"));
            assert!(
                rate.is_finite() && rate > 0.0,
                "child ({mode}): invalid CpuTileSession rate {rate}"
            );
            Some(rate)
        }
        None => None,
    };

    // Verify zero `missing |= Rate::SCALAR` across all legal scalar ops.
    verify_zero_missing_scalar_rates(physics);

    // Verify lossless CalibrationRecord round-trip into DevicePhysics.
    let roundtrip = spec
        .restore_calibration(record.clone())
        .unwrap_or_else(|e| panic!("child ({mode}) restore_calibration round-trip failed: {e}"));
    assert_eq!(
        &roundtrip,
        physics.as_ref(),
        "child ({mode}) restore_calibration did not reproduce DevicePhysics bit-for-bit"
    );

    let topology = device.topology();
    let identity = topology
        .executor_identity(device.info().id())
        .expect("opened executor has identity in topology");

    let snapshot = CalibrationSnapshot {
        backend: backend.as_str().to_owned(),
        selector,
        device_id: spec.device_id().to_string(),
        tuning_identity: device.tuning_identity(),
        identity,
        device_spec: (**spec).clone(),
        profile: profile.clone(),
        record,
        profile_origin: origin.profile_origin,
        services_origin: origin.services_origin,
        service_key: origin.service_key,
        probe_runs: seismic_runtime::probes::probe_runs(),
        probe_misses: seismic_runtime::probes::probe_misses(),
        declared_matrix_atoms,
        legal_matrix_atoms,
        calibrated_matrix_atoms,
        amx_tile_input,
        amx_tile_session_ops_per_ns,
    };
    let encoded = postcard::to_allocvec(&snapshot).expect("serialize CalibrationSnapshot");
    fs::write(out_path, encoded)
        .unwrap_or_else(|e| panic!("failed to write snapshot {}: {e}", out_path.display()));
}

#[cfg(unix)]
fn spawn_calibration_child(
    mode: &str,
    backend: BackendName,
    pinned_selector: Option<&ExecutorSelector>,
    cache_home: &Path,
    out_path: &Path,
) -> CalibrationSnapshot {
    let exe = std::env::current_exe().expect("locate current test executable");
    let mut cmd = Command::new(&exe);
    cmd.args(["--exact", TEST1_NAME, "--ignored", "--nocapture"])
        .env("XDG_CACHE_HOME", cache_home)
        .env(CHILD_MODE_ENV, mode)
        .env(CHILD_BACKEND_ENV, backend.as_str())
        .env(CHILD_OUT_ENV, out_path);
    if let Some(selector) = pinned_selector {
        cmd.env(CHILD_SELECTOR_ENV, encode_selector_env(selector));
    } else {
        cmd.env_remove(CHILD_SELECTOR_ENV);
    }
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn child ({mode}) for {backend:?}: {e}"));

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "child ({mode}) for {backend:?} failed with {status}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
            status = output.status
        );
    }

    let bytes = fs::read(out_path).unwrap_or_else(|e| {
        panic!(
            "failed to read child ({mode}) snapshot {}: {e}",
            out_path.display()
        )
    });
    postcard::from_bytes(&bytes)
        .unwrap_or_else(|e| panic!("failed to decode child ({mode}) snapshot: {e}"))
}

fn format_optional_rate(rate: Option<SampledRate>) -> String {
    match rate {
        Some(r) => format!(
            "{:.3} (lo={:.3}, hi={:.3}, n={}, incl_disp={})",
            r.nominal(),
            r.lo(),
            r.hi(),
            r.sample_count(),
            r.includes_dispatch()
        ),
        None => "absent (operational curve only)".to_owned(),
    }
}

fn collect_scalar_drifts(
    physics_a: &DevicePhysics,
    physics_b: &DevicePhysics,
) -> Vec<(String, f64, f64, f64, bool)> {
    let mut rows = Vec::new();
    match (physics_a.execution(), physics_b.execution()) {
        (ExecutionPhysics::Gpu(_), ExecutionPhysics::Gpu(_)) => {
            for op in physics_a.spec().gpu_scalar_ops() {
                let sa = physics_a
                    .get_samples(PhysicalService::GpuScalar(op))
                    .unwrap_or_else(|e| panic!("missing A scalar {op:?}: {e}"));
                let sb = physics_b
                    .get_samples(PhysicalService::GpuScalar(op))
                    .unwrap_or_else(|e| panic!("missing B scalar {op:?}: {e}"));
                let a = sa.nominal();
                let b = sb.nominal();
                let drift = relative_drift(a, b)
                    .unwrap_or_else(|e| panic!("invalid scalar drift for {op:?}: {e}"));
                rows.push((
                    format!("{op:?}"),
                    a,
                    b,
                    drift * 100.0,
                    sa.includes_dispatch() == sb.includes_dispatch(),
                ));
            }
        }
        (ExecutionPhysics::Cpu(_), ExecutionPhysics::Cpu(_)) => {
            let lanes = physics_a
                .spec()
                .cpu_simd_lanes()
                .expect("CPU SIMD lanes present");
            for active in 1..=lanes {
                for op in CpuScalarOp::ALL {
                    let sa = physics_a
                        .get_samples(PhysicalService::CpuScalar(op, active))
                        .unwrap_or_else(|e| panic!("missing A CPU scalar {op:?}@{active}: {e}"));
                    let sb = physics_b
                        .get_samples(PhysicalService::CpuScalar(op, active))
                        .unwrap_or_else(|e| panic!("missing B CPU scalar {op:?}@{active}: {e}"));
                    let a = sa.nominal();
                    let b = sb.nominal();
                    let drift = relative_drift(a, b).unwrap_or_else(|e| {
                        panic!("invalid scalar drift for {op:?}@{active}: {e}")
                    });
                    rows.push((
                        format!("{op:?}@{active}"),
                        a,
                        b,
                        drift * 100.0,
                        sa.includes_dispatch() == sb.includes_dispatch(),
                    ));
                }
            }
        }
        (a, b) => panic!("execution physics domain mismatch between A and B: {a:?} vs {b:?}"),
    }
    rows
}

fn collect_matrix_drifts(
    physics_a: &DevicePhysics,
    physics_b: &DevicePhysics,
) -> Vec<(String, f64, f64, f64, bool)> {
    let mats_a = physics_a.matrices();
    let mats_b = physics_b.matrices();
    assert_eq!(
        mats_a.len(),
        mats_b.len(),
        "matrix atom count drifted between independent openings A and B"
    );
    mats_a
        .iter()
        .zip(mats_b.iter())
        .map(|(ma, mb)| {
            assert_eq!(ma.capability_index, mb.capability_index);
            assert_eq!(ma.chosen_width, mb.chosen_width);
            assert_eq!(ma.atom, mb.atom);
            let a = ma.ops_per_ns.nominal();
            let b = mb.ops_per_ns.nominal();
            let drift = relative_drift(a, b).unwrap_or_else(|e| {
                panic!(
                    "invalid matrix drift for cap_idx={}: {e}",
                    ma.capability_index
                )
            });
            let label = format!(
                "cap={}({}x{}x{}:{:?}*{:?}->{:?},w={})",
                ma.capability_index,
                ma.atom.m,
                ma.atom.n,
                ma.atom.k,
                ma.atom.a,
                ma.atom.b,
                ma.atom.acc,
                ma.chosen_width
            );
            (
                label,
                a,
                b,
                drift * 100.0,
                ma.ops_per_ns.includes_dispatch() == mb.ops_per_ns.includes_dispatch(),
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Hardware Test 1: Fresh A -> Read-Only Restore A -> Independent Fresh B Drift
// ---------------------------------------------------------------------------

#[test]
#[ignore = "opens real device; run via mrig"]
fn calibration_fresh_a_readonly_restore_a_and_independent_fresh_b_drift() {
    #[cfg(not(unix))]
    {
        panic!(
            "XDG_CACHE_HOME cache isolation is Unix-only (see artifacts.rs:cache_directory); \
             refusing to run 3-process fresh/restore/drift test without isolated cache directories"
        );
    }

    #[cfg(unix)]
    {
        if let Ok(mode) = std::env::var(CHILD_MODE_ENV) {
            let backend = std::env::var(CHILD_BACKEND_ENV).expect("child backend env");
            let pinned = std::env::var(CHILD_SELECTOR_ENV)
                .ok()
                .map(|hex| decode_selector_env(&hex));
            let out_path = PathBuf::from(std::env::var_os(CHILD_OUT_ENV).expect("child out env"));
            run_calibration_child(&mode, &backend, pinned, &out_path);
            return;
        }

        if registry::test_setup_only() {
            registry::test_device_reached("opens real device for calibration fresh/restore/drift");
        }

        let backends = target_backends_for_hardware_test();
        for backend in backends {
            let scratch =
                TempDirGuard::create(&format!("seismic_cal_drift_{}", backend.as_str()));
            let dir_a = scratch.path().join("cache_a");
            let dir_primary_only = scratch.path().join("cache_primary_only");
            let dir_b = scratch.path().join("cache_b");
            fs::create_dir_all(&dir_a).expect("create cache_a");
            fs::create_dir_all(&dir_b).expect("create cache_b");
            let out_a = scratch.path().join("snap_a.postcard");
            let out_restore_a = scratch.path().join("snap_restore_a.postcard");
            let out_service_absent = scratch.path().join("snap_service_absent.postcard");
            let out_b = scratch.path().join("snap_b.postcard");

            // 1. Fresh A: calibrate from scratch into isolated empty `dir_a`,
            //    establishing the canonical pinned physical executor selector.
            let snap_a = spawn_calibration_child("fresh_a", backend, None, &dir_a, &out_a);
            let physics_a = snap_a
                .device_spec
                .restore_calibration(snap_a.record.clone())
                .expect("reconstruct physics_a");
            assert_eq!(
                snap_a.profile_origin, "Measured",
                "Fresh A on {backend:?} must measure primary HardwareProfile (got {})",
                snap_a.profile_origin
            );
            assert_eq!(
                snap_a.services_origin, "Measured",
                "Fresh A on {backend:?} must measure DevicePhysics services (got {})",
                snap_a.services_origin
            );
            assert!(
                snap_a.probe_runs >= 1,
                "Fresh A on {backend:?} must execute live probes (got probe_runs={})",
                snap_a.probe_runs
            );
            assert_eq!(
                snap_a.probe_misses, 0,
                "Fresh A on {backend:?} must have zero probe misses"
            );

            let probes_rel_dir = PathBuf::from("seismic")
                .join("programs")
                .join("artifacts")
                .join(seismic_runtime::probes::NAMESPACE);
            let probes_dir_a = dir_a.join(&probes_rel_dir);
            let probes_snapshot_a = snapshot_tree_digests(&probes_dir_a).unwrap_or_else(|e| {
                panic!(
                    "Fresh A on {backend:?} did not persist probe artifacts under {}: {e}",
                    probes_dir_a.display()
                )
            });
            assert!(
                probes_snapshot_a.len() >= 2,
                "Fresh A on {backend:?} must persist >= 2 probe artifacts (HardwareProfile + DevicePhysics), found {}",
                probes_snapshot_a.len()
            );

            let primary_key = hardware_profile_key(&snap_a.identity, HARDWARE_PROBE_REV);
            let primary_key_str = primary_key.as_str().to_owned();
            assert_ne!(
                primary_key_str, snap_a.service_key,
                "primary HardwareProfile key and service DevicePhysics key must be distinct"
            );
            let primary_rel_path = probes_rel_dir.join(&primary_key_str);
            let service_rel_path = probes_rel_dir.join(&snap_a.service_key);
            assert!(
                dir_a.join(&primary_rel_path).is_file(),
                "Fresh A must persist primary HardwareProfile artifact at {}",
                dir_a.join(&primary_rel_path).display()
            );
            assert!(
                dir_a.join(&service_rel_path).is_file(),
                "Fresh A must persist service DevicePhysics artifact at {}",
                dir_a.join(&service_rel_path).display()
            );

            // Verify read-only `stored_hardware_profile` lookup against `dir_a`.
            let dir_store_a = DirectoryStore::open(
                dir_a.join("seismic").join("programs"),
                DEFAULT_CAPACITY,
                |_, _| Eviction::Kept,
            )
            .expect("open DirectoryStore on dir_a");
            let stored_profile_a = stored_hardware_profile(&dir_store_a, &snap_a.identity)
                .expect("stored_hardware_profile must find persisted Fresh A profile");
            assert_eq!(
                stored_profile_a, snap_a.profile,
                "stored_hardware_profile disagrees with Fresh A profile"
            );
            drop(dir_store_a);

            // Snapshot full `dir_a` tree (path, len, sha256, dev, ino) before
            // locking read-only. (`io/store.rs:443` `used()` may update mtime as
            // an LRU hint on owner-mutable files, so immutability is proven by
            // OS read-only permissions + digest/inode equality + zero probe runs.)
            let full_tree_before_restore =
                snapshot_tree_digests(&dir_a).expect("snapshot dir_a before read-only lock");

            // 2. Read-Only Restore A: lock `dir_a` read-only, restore the exact
            //    same pinned physical executor in a fresh process, assert zero
            //    live probes, unchanged artifact payloads/inodes, BOTH origins
            //    `Restored`, and bit-exact `DevicePhysics` / `SampledRate`
            //    equality. Note: `hardware_profile/services.rs:123-126`
            //    (`lookup_cached_physics`) discards raw scalar timing traces on
            //    persistence (`(entries, _)`) and restores persisted
            //    `CalibrationRecord` `SampledRate`s bit-for-bit, whereas
            //    primary `HardwareProfile` observations (`working_set_reads`,
            //    `vector_samples`, `launch_trials`) and `matrix::Observation`
            //    paired trials (`batch_reps`, `timer_unit_ns`) are restored and
            //    re-validated from raw trial observations.
            set_tree_readonly(&dir_a).expect("lock dir_a read-only");
            let snap_restore_a = spawn_calibration_child(
                "restore_a",
                backend,
                Some(&snap_a.selector),
                &dir_a,
                &out_restore_a,
            );
            verify_tree_unchanged(&dir_a, &full_tree_before_restore).expect(
                "Read-Only Restore A must leave all artifact files, payloads, and inodes unchanged",
            );
            set_tree_writable(&dir_a).expect("restore dir_a writable permissions");

            assert_eq!(
                snap_restore_a.profile_origin, "Restored",
                "Read-Only Restore A on {backend:?} must restore primary HardwareProfile (got {})",
                snap_restore_a.profile_origin
            );
            assert_eq!(
                snap_restore_a.services_origin, "Restored",
                "Read-Only Restore A on {backend:?} must restore DevicePhysics services (got {})",
                snap_restore_a.services_origin
            );
            assert_eq!(
                snap_restore_a.service_key, snap_a.service_key,
                "Read-Only Restore A service_key differs from Fresh A"
            );
            assert_eq!(
                snap_restore_a.probe_runs, 0,
                "Read-Only Restore A on {backend:?} invoked {} live probes (expected 0)",
                snap_restore_a.probe_runs
            );
            assert_eq!(
                snap_restore_a.probe_misses, 0,
                "Read-Only Restore A on {backend:?} recorded {} probe misses (expected 0)",
                snap_restore_a.probe_misses
            );

            // Assert exact physical executor identity and legality equality across A == Restore A.
            assert_eq!(snap_restore_a.selector, snap_a.selector);
            assert_eq!(snap_restore_a.identity, snap_a.identity);
            assert_eq!(
                snap_restore_a.device_spec.device_id(),
                snap_a.device_spec.device_id()
            );
            assert_eq!(
                snap_restore_a.device_spec.legality_key(),
                snap_a.device_spec.legality_key()
            );
            assert_eq!(
                snap_restore_a.device_spec.legality_digest_bytes(),
                snap_a.device_spec.legality_digest_bytes()
            );

            let physics_restore_a = snap_restore_a
                .device_spec
                .restore_calibration(snap_restore_a.record.clone())
                .expect("reconstruct physics_restore_a");
            assert_eq!(
                physics_restore_a, physics_a,
                "Read-Only Restore A DevicePhysics is not bit-exact equal to Fresh A"
            );
            assert_eq!(
                physics_restore_a.launch_origin(),
                physics_a.launch_origin(),
                "Read-Only Restore A launch_origin differs from Fresh A"
            );
            assert_eq!(
                snap_restore_a.record, snap_a.record,
                "Read-Only Restore A CalibrationRecord is not bit-exact equal to Fresh A"
            );
            assert_eq!(
                snap_restore_a.profile, snap_a.profile,
                "Read-Only Restore A HardwareProfile is not bit-exact equal to Fresh A"
            );

            // 2b. Primary-Hit / Service-Absent Negative Control: clone `dir_a`
            //     into `dir_primary_only` while omitting ONLY the service
            //     artifact entry (keeping the primary `HardwareProfile` intact).
            //     Re-opening must hit primary (`profile_origin == Restored`,
            //     `probe_runs == 0`) while cleanly re-measuring services
            //     (`services_origin == Measured`) and re-persisting the service
            //     artifact.
            let omitted = copy_tree_omitting_relative(&dir_a, &dir_primary_only, &service_rel_path)
                .expect("clone dir_a omitting service artifact");
            assert_eq!(
                omitted, 1,
                "expected to omit exactly 1 service artifact ({}), omitted {omitted}",
                service_rel_path.display()
            );
            assert!(
                dir_primary_only.join(&primary_rel_path).is_file(),
                "primary HardwareProfile artifact must remain present in primary-only store"
            );
            assert!(
                !dir_primary_only.join(&service_rel_path).exists(),
                "service artifact must be absent in primary-only store before re-open"
            );
            let snap_service_absent = spawn_calibration_child(
                "service_absent",
                backend,
                Some(&snap_a.selector),
                &dir_primary_only,
                &out_service_absent,
            );
            let physics_service_absent = snap_service_absent
                .device_spec
                .restore_calibration(snap_service_absent.record.clone())
                .expect("reconstruct physics_service_absent");
            assert_eq!(
                snap_service_absent.selector, snap_a.selector,
                "service-absent control selector drifted from Fresh A"
            );
            assert_eq!(
                snap_service_absent.identity, snap_a.identity,
                "service-absent control executor Identity drifted from Fresh A"
            );
            assert_eq!(
                snap_service_absent.device_spec.device_id(),
                snap_a.device_spec.device_id(),
                "service-absent control PhysicalIdentity drifted from Fresh A"
            );
            assert_eq!(
                snap_service_absent.device_spec.legality_key(),
                snap_a.device_spec.legality_key(),
                "service-absent control legality_key drifted from Fresh A"
            );
            assert_eq!(
                snap_service_absent.profile_origin, "Restored",
                "primary-hit / service-absent control must restore primary HardwareProfile (got {})",
                snap_service_absent.profile_origin
            );
            assert_eq!(
                snap_service_absent.services_origin, "Measured",
                "primary-hit / service-absent control must re-measure services cleanly (got {})",
                snap_service_absent.services_origin
            );
            assert_eq!(
                snap_service_absent.probe_runs, 1,
                "primary-hit / service-absent control must run only the absent service pass (got probe_runs={}, fresh_a={})",
                snap_service_absent.probe_runs,
                snap_a.probe_runs
            );
            assert!(
                snap_service_absent.probe_runs < snap_a.probe_runs,
                "primary-hit / service-absent control must execute fewer probe passes than Fresh A ({} vs {})",
                snap_service_absent.probe_runs,
                snap_a.probe_runs
            );
            assert_eq!(
                snap_service_absent.probe_misses, 0,
                "primary-hit / service-absent control must have zero probe misses"
            );
            assert_eq!(
                snap_service_absent.service_key, snap_a.service_key,
                "primary-hit / service-absent control must derive identical service_key for the reused primary profile"
            );
            assert_eq!(
                snap_service_absent.profile, snap_a.profile,
                "primary-hit / service-absent control must reuse Fresh A HardwareProfile bit-for-bit"
            );
            assert_eq!(
                physics_service_absent.launch_origin(),
                physics_a.launch_origin(),
                "primary-hit / service-absent control must preserve reused primary launch_origin"
            );
            assert_eq!(
                physics_service_absent.launch(),
                physics_a.launch(),
                "primary-hit / service-absent control must preserve reused primary launch rate"
            );
            assert!(
                dir_primary_only.join(&service_rel_path).is_file(),
                "primary-hit / service-absent control must re-persist the measured service artifact at {}",
                dir_primary_only.join(&service_rel_path).display()
            );
            let service_absent_fma_drift =
                relative_drift(physics_a.vector_f32(), physics_service_absent.vector_f32())
                    .expect("finite positive VectorF32 rates on Fresh A and service-absent control");

            // 3. Independent Fresh B: completely independent calibration in empty
            //    `dir_b`, pinned to the EXACT same physical executor as Fresh A.
            let snap_b = spawn_calibration_child(
                "fresh_b",
                backend,
                Some(&snap_a.selector),
                &dir_b,
                &out_b,
            );
            let physics_b = snap_b
                .device_spec
                .restore_calibration(snap_b.record.clone())
                .expect("reconstruct physics_b");
            assert_eq!(
                snap_b.profile_origin, "Measured",
                "Independent Fresh B on {backend:?} must measure primary HardwareProfile (got {})",
                snap_b.profile_origin
            );
            assert_eq!(
                snap_b.services_origin, "Measured",
                "Independent Fresh B on {backend:?} must measure DevicePhysics services (got {})",
                snap_b.services_origin
            );
            assert!(
                snap_b.probe_runs >= 1,
                "Independent Fresh B on {backend:?} must execute live probes (got probe_runs={})",
                snap_b.probe_runs
            );
            assert_eq!(
                snap_b.probe_misses, 0,
                "Independent Fresh B on {backend:?} must have zero probe misses"
            );

            // Assert exact physical executor identity and legality equality across A == B.
            assert_eq!(
                snap_b.selector, snap_a.selector,
                "Fresh B selector drifted from Fresh A"
            );
            assert_eq!(
                snap_b.identity, snap_a.identity,
                "Fresh B executor Identity drifted from Fresh A"
            );
            assert_eq!(
                snap_b.device_spec.device_id(),
                snap_a.device_spec.device_id(),
                "Fresh B PhysicalIdentity drifted from Fresh A"
            );
            assert_eq!(
                snap_b.device_spec.legality_key(),
                snap_a.device_spec.legality_key(),
                "Fresh B legality_key drifted from Fresh A"
            );
            assert_eq!(
                snap_b.device_spec.legality_digest_bytes(),
                snap_a.device_spec.legality_digest_bytes(),
                "Fresh B legality_digest_bytes drifted from Fresh A"
            );

            // Verify valid non-zero DRAM/L2/Launch/Vector/Curve rates on both A and B.
            assert_eq!(
                physics_a.memory().dram_read().is_some(),
                physics_b.memory().dram_read().is_some(),
                "DRAM attribution presence must match between Fresh A and Fresh B"
            );
            assert_eq!(
                physics_a.memory().l2_read().is_some(),
                physics_b.memory().l2_read().is_some(),
                "L2 attribution presence must match between Fresh A and Fresh B"
            );
            if let (Some(da), Some(db)) =
                (physics_a.memory().dram_read(), physics_b.memory().dram_read())
            {
                assert!(da.nominal().is_finite() && da.nominal() > 0.0);
                assert!(db.nominal().is_finite() && db.nominal() > 0.0);
            }
            if let (Some(la), Some(lb)) =
                (physics_a.memory().l2_read(), physics_b.memory().l2_read())
            {
                assert!(la.nominal().is_finite() && la.nominal() > 0.0);
                assert!(lb.nominal().is_finite() && lb.nominal() > 0.0);
            }
            for obs in physics_a
                .memory()
                .curve()
                .observations()
                .iter()
                .chain(physics_b.memory().curve().observations().iter())
            {
                assert!(
                    obs.samples_bytes_per_ns()
                        .iter()
                        .all(|&v| v.is_finite() && v > 0.0),
                    "invalid working-set read sample in {obs:?}"
                );
            }

            let fma_drift = relative_drift(physics_a.vector_f32(), physics_b.vector_f32())
                .expect("finite positive VectorF32 rates on A and B");
            let launch_drift = relative_drift(physics_a.launch(), physics_b.launch())
                .expect("finite positive Launch rates on A and B");
            let load_store_drift = relative_drift(physics_a.load_store(), physics_b.load_store())
                .expect("finite positive LoadStore rates on A and B");
            let matrix_drifts = collect_matrix_drifts(&physics_a, &physics_b);
            let scalar_drifts = collect_scalar_drifts(&physics_a, &physics_b);

            let max_scalar_drift_pct = scalar_drifts
                .iter()
                .map(|(_, _, _, pct, _)| *pct)
                .fold(0.0_f64, f64::max);
            let mut scalar_pct_sorted: Vec<f64> =
                scalar_drifts.iter().map(|(_, _, _, pct, _)| *pct).collect();
            let median_scalar_drift_pct = if scalar_pct_sorted.is_empty() {
                0.0
            } else {
                median_f64(&mut scalar_pct_sorted)
            };
            let scalar_dispatch_mismatches = scalar_drifts
                .iter()
                .filter(|(_, _, _, _, parity)| !parity)
                .count();
            let max_matrix_drift_pct = matrix_drifts
                .iter()
                .map(|(_, _, _, pct, _)| *pct)
                .fold(0.0_f64, f64::max);
            let mut matrix_pct_sorted: Vec<f64> =
                matrix_drifts.iter().map(|(_, _, _, pct, _)| *pct).collect();
            let median_matrix_drift_pct = if matrix_pct_sorted.is_empty() {
                0.0
            } else {
                median_f64(&mut matrix_pct_sorted)
            };
            let matrix_dispatch_mismatches = matrix_drifts
                .iter()
                .filter(|(_, _, _, _, parity)| !parity)
                .count();
            let dram_drift_pct = match (
                physics_a.memory().dram_read(),
                physics_b.memory().dram_read(),
            ) {
                (Some(da), Some(db)) => Some(
                    relative_drift(da.nominal(), db.nominal())
                        .expect("valid DRAM drift")
                        * 100.0,
                ),
                _ => None,
            };
            let l2_drift_pct = match (physics_a.memory().l2_read(), physics_b.memory().l2_read()) {
                (Some(la), Some(lb)) => Some(
                    relative_drift(la.nominal(), lb.nominal())
                        .expect("valid L2 drift")
                        * 100.0,
                ),
                _ => None,
            };
            let (curve_common_n, curve_ab_median_drift, curve_ab_max_drift) =
                evaluate_ab_curve_consistency(
                    physics_a.memory().curve(),
                    physics_b.memory().curve(),
                )
                .expect("A/B ReadCurve common-footprint consistency");
            let unresolved_a = snap_a.profile.unresolved_cliffs();
            let unresolved_b = snap_b.profile.unresolved_cliffs();
            assert_eq!(
                unresolved_a,
                unresolved_cliffs(physics_a.memory().curve().observations()),
                "HardwareProfile::unresolved_cliffs must match OperationalReads observations on Fresh A"
            );
            assert_eq!(
                snap_restore_a.profile.unresolved_cliffs(),
                unresolved_a,
                "restored HardwareProfile must preserve unresolved_cliffs bit-for-bit"
            );
            assert_eq!(
                unresolved_b,
                unresolved_cliffs(physics_b.memory().curve().observations()),
                "HardwareProfile::unresolved_cliffs must match OperationalReads observations on Fresh B"
            );

            // Check evaluated Fresh A/B working-set footprints (cross-opening
            // knots + selected hold-out midpoints — not planner winner/contender
            // footprints, which are checked separately on ranked paths) against
            // `unresolved_cliff_at` on both A and B, failing closed on both
            // midpoint-selection errors and unresolved-cliff hits.
            let mut evaluated_footprints_in_unresolved_cliff = Vec::new();
            let mut check_footprint = |bytes: u64| {
                assert_eq!(
                    snap_restore_a.profile.unresolved_cliff_at(bytes),
                    snap_a.profile.unresolved_cliff_at(bytes),
                    "restored unresolved_cliff_at({bytes}) must match Fresh A"
                );
                if let Some(cliff) = snap_a.profile.unresolved_cliff_at(bytes) {
                    evaluated_footprints_in_unresolved_cliff.push((bytes, cliff));
                } else if let Some(cliff) = snap_b.profile.unresolved_cliff_at(bytes) {
                    evaluated_footprints_in_unresolved_cliff.push((bytes, cliff));
                }
            };
            for obs in physics_a.memory().curve().observations() {
                check_footprint(obs.key().bytes());
            }
            for obs in physics_b.memory().curve().observations() {
                check_footprint(obs.key().bytes());
            }
            let obs_a = physics_a.memory().curve().observations();
            let holdout_midpoint_selection_error = if obs_a.len() < 3 {
                Some(format!(
                    "expected >= 3 calibrated knots for hold-out midpoint selection, found {}",
                    obs_a.len()
                ))
            } else {
                let align_a = match obs_a[0].key() {
                    ReadTraversal::Grid(_) => 16u64,
                    ReadTraversal::WorkerPool { workers, .. } => 16 * u64::from(workers).max(1),
                };
                let knots_a_desc: Vec<(u64, f64)> = obs_a
                    .iter()
                    .map(|o| (o.key().bytes(), o.samples_bytes_per_ns()[2]))
                    .collect();
                match select_holdout_midpoints(&knots_a_desc, align_a) {
                    Ok(cands) => {
                        for cand in cands {
                            check_footprint(cand.mid_bytes);
                        }
                        None
                    }
                    Err(e) => Some(e),
                }
            };

            // Compare repeated-read marginals across shared calibrated knots
            // without silently dropping invalid drift values.
            let mut marginal_drifts = Vec::new();
            let mut marginal_unresolved_a = 0usize;
            let mut marginal_unresolved_b = 0usize;
            let mut marginal_invalid_drifts = 0usize;
            let common_knot_bytes: BTreeSet<u64> = physics_a
                .memory()
                .curve()
                .observations()
                .iter()
                .map(|o| o.key().bytes())
                .filter(|b| {
                    physics_b
                        .memory()
                        .curve()
                        .observations()
                        .iter()
                        .any(|ob| ob.key().bytes() == *b)
                })
                .collect();
            for bytes in &common_knot_bytes {
                match (
                    physics_a.memory().curve().marginal(*bytes),
                    physics_b.memory().curve().marginal(*bytes),
                ) {
                    (RepeatMarginal::Resolved(ma), RepeatMarginal::Resolved(mb)) => {
                        match relative_drift(ma[1], mb[1]) {
                            Ok(d) => marginal_drifts.push(d * 100.0),
                            Err(_) => marginal_invalid_drifts += 1,
                        }
                    }
                    (RepeatMarginal::Unresolved, RepeatMarginal::Unresolved) => {
                        marginal_unresolved_a += 1;
                        marginal_unresolved_b += 1;
                    }
                    (RepeatMarginal::Unresolved, _) => marginal_unresolved_a += 1,
                    (_, RepeatMarginal::Unresolved) => marginal_unresolved_b += 1,
                }
            }
            let max_marginal_drift_pct = marginal_drifts.iter().copied().fold(0.0_f64, f64::max);
            let median_marginal_drift_pct = if marginal_drifts.is_empty() {
                0.0
            } else {
                median_f64(&mut marginal_drifts)
            };

            let is_gpu = physics_a.spec().cpu_simd_lanes().is_none();
            let mut gpu_issue_checks = Vec::new();
            let mut missing_services = Vec::new();
            if is_gpu {
                for (name, svc) in [
                    ("GpuGroup", PhysicalService::GpuGroup),
                    ("GpuFmaStep", PhysicalService::GpuFmaStep),
                    ("GpuFmaWave", PhysicalService::GpuFmaWave),
                ] {
                    match (physics_a.get_samples(svc), physics_b.get_samples(svc)) {
                        (Ok(sa), Ok(sb)) => {
                            let d = relative_drift(sa.nominal(), sb.nominal())
                                .expect("valid GPU issue drift")
                                * 100.0;
                            gpu_issue_checks.push(ServiceDriftCheck {
                                name,
                                drift_pct: d,
                                dispatch_parity: sa.includes_dispatch() == sb.includes_dispatch(),
                            });
                        }
                        _ => missing_services.push(name),
                    }
                }
            }

            let format_gpu_issue_rates = |physics: &DevicePhysics| -> String {
                let fmt_one = |svc: PhysicalService| match physics.get_samples(svc) {
                    Ok(s) => format!("{:.6}(disp={})", s.nominal(), s.includes_dispatch()),
                    Err(_) => "n/a".to_owned(),
                };
                format!(
                    "group={} step={} wave={}",
                    fmt_one(PhysicalService::GpuGroup),
                    fmt_one(PhysicalService::GpuFmaStep),
                    fmt_one(PhysicalService::GpuFmaWave),
                )
            };
            let gpu_issue_a = format_gpu_issue_rates(&physics_a);
            let gpu_issue_service_absent = format_gpu_issue_rates(&physics_service_absent);
            let gpu_issue_b = format_gpu_issue_rates(&physics_b);
            let launch_origin_eq = physics_a.launch_origin() == physics_b.launch_origin();

            let gate_report = DriftGateReport {
                is_gpu,
                fma_drift_pct: fma_drift * 100.0,
                launch_origin_eq,
                launch_drift_pct: launch_drift * 100.0,
                load_store_drift_pct: load_store_drift * 100.0,
                curve_ab_median_drift_pct: curve_ab_median_drift * 100.0,
                curve_ab_max_drift_pct: curve_ab_max_drift * 100.0,
                unresolved_cliffs_a: unresolved_a.clone(),
                unresolved_cliffs_b: unresolved_b.clone(),
                evaluated_footprints_in_unresolved_cliff,
                holdout_midpoint_selection_error,
                marginal_common: common_knot_bytes.len(),
                marginal_resolved: marginal_drifts.len(),
                marginal_unresolved_a,
                marginal_unresolved_b,
                marginal_invalid_drifts,
                marginal_median_drift_pct: median_marginal_drift_pct,
                marginal_max_drift_pct: max_marginal_drift_pct,
                gpu_issue: gpu_issue_checks,
                missing_services,
                scalar_count: scalar_drifts.len(),
                scalar_median_drift_pct: median_scalar_drift_pct,
                scalar_max_drift_pct: max_scalar_drift_pct,
                scalar_dispatch_mismatches,
                matrix_count: matrix_drifts.len(),
                matrix_median_drift_pct: median_matrix_drift_pct,
                matrix_max_drift_pct: max_matrix_drift_pct,
                matrix_dispatch_mismatches,
            };

            // Structured diagnostics for mrig logs.
            eprintln!(
                "=== CALIBRATION_FRESH_RESTORE_DRIFT (rev={HARDWARE_PROBE_REV}) ===\n\
                 device={} selector={} backend={} tuning_identity={}\n\
                 identity_pinned=true legality_eq=true\n\
                 amx_tile_input={:?} amx_tile_session_ops_per_ns={:?}\n\
                 matrix_atom_coverage: declared={} legal={} calibrated={}\n\
                 fresh_a:        profile_origin={} services_origin={} probe_runs={} probe_misses={} service_key={} launch_origin={:?} launch_ns={:.3}\n\
                 restore_a:      profile_origin={} services_origin={} probe_runs={} probe_misses={} service_key={} bit_exact_rates=true scalar_raw_traces_revalidated=false payload_and_inode_unchanged=true\n\
                 service_absent: profile_origin={} services_origin={} probe_runs={} probe_misses={} service_key={} repersisted=true fma_drift_pct={:.3}%\n\
                 fresh_b:        profile_origin={} services_origin={} probe_runs={} probe_misses={} service_key={} launch_origin={:?} launch_ns={:.3}\n\
                 gpu_issue:      A=[{}] service_absent=[{}] B=[{}] checks={:?} missing={:?}\n\
                 dram_read: A=[{}] B=[{}] dram_drift_pct={:?}\n\
                 l2_read:   A=[{}] B=[{}] l2_drift_pct={:?}\n\
                 vector_f32 (GFLOP/s): A={:.3} B={:.3} fma_drift_pct={:.3}%\n\
                 launch_origin_eq={} launch_drift_pct={:.3}% load_store_drift_pct={:.3}%\n\
                 curve_knots: A={} B={} common_footprints={} curve_ab_median_drift_pct={:.3}% curve_ab_max_drift_pct={:.3}%\n\
                 unresolved_cliffs: A={:?} B={:?}\n\
                 repeat_marginals (common={}, resolved={}, unres_a={}, unres_b={}, median={:.3}%, max={:.3}%)\n\
                 scalar_drifts (n={}, median={:.3}%, max={:.3}%): {:?}\n\
                 matrix_drifts (n={}, median={:.3}%, max={:.3}%): {:?}",
                snap_a.device_id,
                snap_a.selector,
                snap_a.backend,
                snap_a.tuning_identity,
                snap_a.amx_tile_input,
                snap_a.amx_tile_session_ops_per_ns,
                snap_a.declared_matrix_atoms,
                snap_a.legal_matrix_atoms,
                snap_a.calibrated_matrix_atoms,
                snap_a.profile_origin,
                snap_a.services_origin,
                snap_a.probe_runs,
                snap_a.probe_misses,
                snap_a.service_key,
                physics_a.launch_origin(),
                physics_a.launch(),
                snap_restore_a.profile_origin,
                snap_restore_a.services_origin,
                snap_restore_a.probe_runs,
                snap_restore_a.probe_misses,
                snap_restore_a.service_key,
                snap_service_absent.profile_origin,
                snap_service_absent.services_origin,
                snap_service_absent.probe_runs,
                snap_service_absent.probe_misses,
                snap_service_absent.service_key,
                service_absent_fma_drift * 100.0,
                snap_b.profile_origin,
                snap_b.services_origin,
                snap_b.probe_runs,
                snap_b.probe_misses,
                snap_b.service_key,
                physics_b.launch_origin(),
                physics_b.launch(),
                gpu_issue_a,
                gpu_issue_service_absent,
                gpu_issue_b,
                gate_report.gpu_issue,
                gate_report.missing_services,
                format_optional_rate(physics_a.memory().dram_read()),
                format_optional_rate(physics_b.memory().dram_read()),
                dram_drift_pct,
                format_optional_rate(physics_a.memory().l2_read()),
                format_optional_rate(physics_b.memory().l2_read()),
                l2_drift_pct,
                physics_a.vector_f32(),
                physics_b.vector_f32(),
                gate_report.fma_drift_pct,
                gate_report.launch_origin_eq,
                gate_report.launch_drift_pct,
                gate_report.load_store_drift_pct,
                physics_a.memory().curve().observations().len(),
                physics_b.memory().curve().observations().len(),
                curve_common_n,
                gate_report.curve_ab_median_drift_pct,
                gate_report.curve_ab_max_drift_pct,
                unresolved_a,
                unresolved_b,
                gate_report.marginal_common,
                gate_report.marginal_resolved,
                gate_report.marginal_unresolved_a,
                gate_report.marginal_unresolved_b,
                gate_report.marginal_median_drift_pct,
                gate_report.marginal_max_drift_pct,
                gate_report.scalar_count,
                gate_report.scalar_median_drift_pct,
                gate_report.scalar_max_drift_pct,
                scalar_drifts,
                gate_report.matrix_count,
                gate_report.matrix_median_drift_pct,
                gate_report.matrix_max_drift_pct,
                matrix_drifts,
            );

            if let Err(failures) = gate_report.check() {
                panic!(
                    "cross-opening calibration stability gate failed on {backend:?} ({}):\n  {}",
                    snap_a.device_id,
                    failures.join("\n  ")
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Production-Equivalent Stream Probe Runner (Shared `emit_stream_bw` / CPU Pool)
// ---------------------------------------------------------------------------

/// Exact closed-form per-lane checksum oracle for `emit_stream_bw`
/// (independent from `hardware_profile/traversal.rs`).
fn production_stream_read_output(bytes: u64, lanes: u64, threads: u32, passes: u64) -> Vec<u8> {
    let count = bytes / 16;
    let mut rotations: Vec<_> = (0..passes)
        .map(|i| i * (u64::from(threads) + 1) % count)
        .collect();
    let shifts: u64 = rotations.iter().sum();
    let whole: u64 = rotations.iter().map(|r| r / lanes).sum();
    for r in &mut rotations {
        *r %= lanes;
    }
    rotations.sort_unstable();
    let mut output = vec![0u8; lanes as usize * 4];
    for lane in 0..lanes.min(count) {
        let n = 1 + (count - 1 - lane) / lanes;
        let tail = (count - 1 - lane) % lanes;
        let wraps = whole + passes - rotations.partition_point(|r| *r <= tail) as u64;
        let indices = passes * (lane * n + lanes * (n * (n - 1) / 2)) + n * shifts - wraps * count;
        let base = (n * passes) as u32;
        let checksum = base
            .wrapping_mul(STREAM_SEED.wrapping_mul(4).wrapping_add(2))
            .wrapping_add(
                (indices as u32)
                    .wrapping_mul(16)
                    .wrapping_add(base.wrapping_mul(6))
                    .wrapping_mul(0x9E37_79B9),
            );
        let i = lane as usize * 4;
        output[i..i + 4].copy_from_slice(&checksum.to_le_bytes());
    }
    output
}

fn stream_word(seed: u32, index: u32) -> u32 {
    seed.wrapping_add(index.wrapping_mul(0x9E37_79B9)) | 1
}

/// Closed-form wrapping prefix sum of `stream_word(STREAM_SEED, 0..count)`
/// matching `hardware_profile/cpu.rs`.
fn stream_prefix_checksum(count: u64) -> u32 {
    // Each word `w_i = (STREAM_SEED + i * STEP) | 1`. Since `STREAM_SEED` is odd
    // and `STEP` is odd, even `i` has odd sum (bit 0 already 1), odd `i` has
    // even sum (OR-ing 1 adds 1).
    let odd_indices = count / 2;
    let linear_sum = (count as u32)
        .wrapping_mul(STREAM_SEED)
        .wrapping_add(
            ((count.wrapping_mul(count.wrapping_sub(1)) / 2) as u32).wrapping_mul(0x9E37_79B9),
        );
    linear_sum.wrapping_add(odd_indices as u32)
}

fn pack_u64_words(words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Production-equivalent direct stream probe session matching the exact
/// kernel, grid geometry, priming, 5-sample median timing, and per-lane
/// checksum verification used to calibrate `OperationalReads`.
///
/// Compiles BOTH `streaming = true` and `streaming = false` pipelines on the
/// exact same device context and buffer allocation so controlled A/B anchor
/// diagnostics can alternate load modes with zero allocation/context confounds.
enum ProductionStreamProbe {
    Cuda {
        service: seismic_cuda::Device,
        stream_module: seismic_cuda::direct::DirectModule,
        cached_module: seismic_cuda::direct::DirectModule,
        src: seismic_cuda::Buffer,
        sinks: Vec<seismic_cuda::Buffer>,
        grid: PrimedGridRead,
    },
    #[cfg(target_os = "macos")]
    Metal {
        service: seismic_metal::MetalDevice,
        stream_pipeline: seismic_metal::DirectPipeline,
        cached_pipeline: seismic_metal::DirectPipeline,
        src: seismic_metal::WritableMetalBuffer,
        sinks: Vec<seismic_metal::WritableMetalBuffer>,
        grid: PrimedGridRead,
        storage_kind: &'static str,
    },
    Vulkan {
        service: seismic_vulkan::Device,
        stream_module: seismic_vulkan::direct_module::DirectModule,
        cached_module: seismic_vulkan::direct_module::DirectModule,
        src: seismic_vulkan::Buffer,
        sinks: Vec<seismic_vulkan::Buffer>,
        grid: PrimedGridRead,
    },
    Cpu {
        executor: seismic_cpu::Executor,
        words: Vec<u32>,
        workers: u32,
    },
}

impl ProductionStreamProbe {
    fn open(device: &Arc<DeviceInner>, max_bytes: u64, traversal: ReadTraversal) -> Self {
        let spec = device.device_spec();
        let probe = match (device.info().selector(), traversal) {
            (ExecutorSelector::Cuda { uuid }, ReadTraversal::Grid(grid)) => {
                use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
                let count = seismic_cuda::device_count().expect("query CUDA device count");
                let ordinal = (0..count)
                    .find(|&idx| seismic_cuda::describe(idx).expect("describe CUDA").uuid == uuid)
                    .expect("pinned CUDA UUID not found");
                let dev_tally: Arc<dyn Store> = Arc::new(
                    seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam),
                );
                let host_tally: Arc<dyn Store> = Arc::new(
                    seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam),
                );
                let opened = seismic_cuda::open(
                    ordinal,
                    seismic_cuda::CudaStores {
                        device: Arc::clone(&dev_tally),
                        host: host_tally,
                    },
                )
                .expect("open direct CUDA device for holdout stream probe");
                let cap = opened.info.compute_capability;
                let arch = u32::from(cap.major) * 10 + u32::from(cap.minor);
                let toolchain =
                    seismic_cuda::toolchain::CudaPtxToolchain::new(opened.service.clone(), arch);
                let compile_cuda = |streaming: bool| {
                    let ptx_target =
                        PtxTarget::from_device_spec(spec).expect("CUDA PtxTarget from DeviceSpec");
                    let emitter = PtxEmitter::new(
                        ptx_target,
                        "seismic_probe_stream_bw",
                        DirectLaunchAbi::new(2, 3),
                    );
                    emit_stream_bw(&emitter, grid.block_threads, grid.subgroup_width, streaming)
                        .expect("emit production CUDA stream probe");
                    let ptx = emitter
                        .try_finish_module()
                        .expect("finish CUDA stream probe PTX")
                        .ptx;
                    let entry = ProgramEntry {
                        symbol: "seismic_probe_stream_bw".to_owned(),
                        group_size: Some([grid.block_threads, 1, 1]),
                        constants: Vec::new(),
                    };
                    let source = ProgramSource {
                        text: ptx,
                        entries: vec![entry],
                    };
                    toolchain
                        .compile(&source)
                        .expect("compile production CUDA stream probe PTX")
                        .1
                };
                let stream_module = compile_cuda(true);
                let cached_module = compile_cuda(false);

                let entry_charge = dev_tally.own();
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let src = opened
                    .service
                    .allocate_device(max_bytes, 256, &entry_charge)
                    .expect("allocate CUDA stream probe source");
                let sinks: Vec<_> = (0..5)
                    .map(|_| {
                        opened
                            .service
                            .allocate_device(lanes * 4, 256, &entry_charge)
                            .expect("allocate CUDA stream probe sink")
                    })
                    .collect();
                let mut host_words = vec![0u32; (max_bytes / 4) as usize];
                fill_non_cancelling_stream_words(&mut host_words, STREAM_SEED);
                let host_bytes: Vec<u8> = host_words
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                opened
                    .service
                    .write(&src, 0, &host_bytes)
                    .expect("upload CUDA stream probe source");
                Self::Cuda {
                    service: opened.service,
                    stream_module,
                    cached_module,
                    src,
                    sinks,
                    grid,
                }
            }
            #[cfg(target_os = "macos")]
            (ExecutorSelector::Metal { registry_id }, ReadTraversal::Grid(grid)) => {
                use seismic_codegen::msl::MslEmitter;
                let handle = seismic_metal::DeviceHandle::discover()
                    .expect("discover Metal handles")
                    .into_iter()
                    .find(|h| h.try_registry_id().ok() == Some(registry_id))
                    .expect("pinned Metal registry_id not found");
                let unified = handle.has_unified_memory();
                let device_kind = seismic_metal::topology::own_kind(unified);
                let storage_kind = if device_kind == seismic_metal::topology::PRIVATE_KIND {
                    "private"
                } else {
                    "shared_unified"
                };
                let tally: Arc<dyn Store> = Arc::new(
                    seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam),
                );
                let service = seismic_metal::MetalDevice::open(handle, Arc::clone(&tally))
                    .expect("open direct Metal device for holdout stream probe");
                let user_store = ProgramStore::user();
                let info = seismic_metal::profile::open_device(&service, &*user_store)
                    .expect("open MetalDeviceInfo");
                let toolchain = seismic_metal::toolchain::MetalToolchain::new(service.clone(), &info);
                let compile_metal = |streaming: bool| {
                    let emitter = MslEmitter::from_device_spec(
                        spec,
                        "seismic_probe_stream_bw",
                        DirectLaunchAbi::new(2, 3),
                    )
                    .expect("Metal MslEmitter from DeviceSpec");
                    emit_stream_bw(&emitter, grid.block_threads, grid.subgroup_width, streaming)
                        .expect("emit production Metal stream probe");
                    let msl = emitter
                        .try_finish()
                        .expect("finish Metal stream probe MSL");
                    let entry = ProgramEntry {
                        symbol: "seismic_probe_stream_bw".to_owned(),
                        group_size: Some([grid.block_threads, 1, 1]),
                        constants: Vec::new(),
                    };
                    let source = ProgramSource {
                        text: msl,
                        entries: vec![entry],
                    };
                    let (_archive, mut pipelines) = toolchain
                        .compile(&source)
                        .expect("compile production Metal stream probe MSL");
                    pipelines.remove(0)
                };
                let stream_pipeline = compile_metal(true);
                let cached_pipeline = compile_metal(false);

                // Match production `Contract::DeviceOnly` storage kind
                // (`PRIVATE_KIND` on discrete Metal via staging blit,
                // `SHARED_KIND` on unified Apple Silicon where `PRIVATE_KIND`
                // is absent from `kinds(true)`). Upload runs strictly here,
                // excluded from all timed GPU windows.
                let entry_charge = tally.own();
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let src = service
                    .allocate(device_kind, max_bytes, 256, &entry_charge)
                    .expect("allocate Metal stream probe source");
                let sinks: Vec<_> = (0..5)
                    .map(|_| {
                        service
                            .allocate(device_kind, lanes * 4, 256, &entry_charge)
                            .expect("allocate Metal stream probe sink")
                    })
                    .collect();
                let mut host_words = vec![0u32; (max_bytes / 4) as usize];
                fill_non_cancelling_stream_words(&mut host_words, STREAM_SEED);
                let host_bytes: Vec<u8> = host_words
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                service
                    .write(&src, 0, &host_bytes)
                    .expect("upload Metal stream probe source");
                Self::Metal {
                    service,
                    stream_pipeline,
                    cached_pipeline,
                    src,
                    sinks,
                    grid,
                    storage_kind,
                }
            }
            (ExecutorSelector::Vulkan { uuid }, ReadTraversal::Grid(grid)) => {
                use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
                use seismic_vulkan::direct_module::{DirectModule, DirectSpirvEntry};
                let description = seismic_vulkan::discover()
                    .expect("discover Vulkan devices")
                    .into_iter()
                    .find(|d| d.info.uuid == uuid)
                    .expect("pinned Vulkan UUID not found");
                let tally: Arc<dyn Store> = Arc::new(
                    seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam),
                );
                let kinds = (0..description.info.memory.types.len() as u32)
                    .map(|kind| (kind, Arc::clone(&tally)))
                    .collect();
                let stores = seismic_vulkan::MemoryStores {
                    kinds,
                    host: Arc::clone(&tally),
                };
                let service = seismic_vulkan::Device::open(uuid, stores, &Default::default())
                    .expect("open direct Vulkan device for holdout stream probe");
                let compile_vulkan = |streaming: bool| {
                    let spirv_target = SpirvTarget::from_device_spec(spec)
                        .expect("Vulkan SpirvTarget from DeviceSpec");
                    let emitter =
                        SpirvEmitter::new(spirv_target, "main", DirectLaunchAbi::new(2, 3));
                    emit_stream_bw(&emitter, grid.block_threads, grid.subgroup_width, streaming)
                        .expect("emit production Vulkan stream probe");
                    let module_ir = emitter
                        .try_finish()
                        .expect("finish Vulkan stream probe SPIR-V");
                    let entry = ProgramEntry {
                        symbol: "main".to_owned(),
                        group_size: Some([grid.block_threads, 1, 1]),
                        constants: Vec::new(),
                    };
                    DirectModule::compile_entries(
                        &service,
                        &[DirectSpirvEntry {
                            words: &module_ir.words,
                            entry: &entry,
                            reads_subgroups: false,
                            subgroup_mode: module_ir.subgroup_mode,
                        }],
                    )
                    .expect("compile production Vulkan stream probe SPIR-V")
                    .0
                };
                let stream_module = compile_vulkan(true);
                let cached_module = compile_vulkan(false);

                let entry_charge = tally.own();
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let src = service
                    .allocate(max_bytes, 256, &entry_charge)
                    .expect("allocate Vulkan stream probe source");
                let sinks: Vec<_> = (0..5)
                    .map(|_| {
                        service
                            .allocate(lanes * 4, 256, &entry_charge)
                            .expect("allocate Vulkan stream probe sink")
                    })
                    .collect();
                let mut host_words = vec![0u32; (max_bytes / 4) as usize];
                fill_non_cancelling_stream_words(&mut host_words, STREAM_SEED);
                let host_bytes: Vec<u8> = host_words
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                service
                    .write(&src, 0, &host_bytes)
                    .expect("upload Vulkan stream probe source");
                Self::Vulkan {
                    service,
                    stream_module,
                    cached_module,
                    src,
                    sinks,
                    grid,
                }
            }
            (ExecutorSelector::HostCpu, ReadTraversal::WorkerPool { workers, .. }) => {
                let tally: Arc<dyn Store> = Arc::new(
                    seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam),
                );
                let opened = seismic_cpu::open_reported(
                    &seismic_discovery::unplaced_processors(),
                    Some(*device.properties()),
                    tally,
                )
                .expect("open direct CPU worker pool for holdout stream probe");
                assert_eq!(
                    opened.executor.workers() as u32,
                    workers,
                    "direct CPU worker count must match calibrated ReadTraversal::WorkerPool"
                );
                let word_count = (max_bytes / 4) as usize;
                // Allocate un-faulted pages (`Vec::with_capacity`) so each
                // worker first-touches its own disjoint slice on its local
                // NUMA node / CCD, matching `hardware_profile/cpu.rs`'s
                // `page_block` + `parallel_first_touch_stream_words` (whereas
                // `vec![0u32; word_count]` would fault every page on core 0).
                let mut words = Vec::<u32>::with_capacity(word_count);
                let w = workers as usize;
                let width = word_count / w;
                let base_addr = words.as_mut_ptr() as usize;
                run_cpu_workers(&opened.executor, move |worker| {
                    let start = worker * width;
                    // SAFETY: `w` distinct ordinals `0..w` initialize strictly
                    // disjoint ranges `[start..start + width]` within `capacity`.
                    let ptr = (base_addr as *mut u32).wrapping_add(start);
                    for i in 0..width {
                        unsafe {
                            ptr.add(i).write(stream_word(STREAM_SEED, (start + i) as u32));
                        }
                    }
                });
                for i in (width * w)..word_count {
                    unsafe {
                        words
                            .as_mut_ptr()
                            .add(i)
                            .write(stream_word(STREAM_SEED, i as u32));
                    }
                }
                // SAFETY: Every element in `0..word_count` was written above.
                unsafe {
                    words.set_len(word_count);
                }
                // Brief active multi-worker P-state warmup (~50 ms) matching
                // `hardware_profile/cpu.rs::warmup_cpu_workers`.
                let warm_deadline =
                    std::time::Instant::now() + std::time::Duration::from_millis(50);
                run_cpu_workers(&opened.executor, move |worker| {
                    let mut acc = 1.0f64 + (worker as f64) * 1e-3;
                    while std::time::Instant::now() < warm_deadline {
                        for _ in 0..4096 {
                            acc = acc.mul_add(1.0000001, 0.0000003);
                        }
                    }
                    black_box(acc);
                });
                Self::Cpu {
                    executor: opened.executor,
                    words,
                    workers,
                }
            }
            (sel, trav) => panic!("unsupported selector/traversal pair ({sel}, {trav:?})"),
        };
        // Warm GPU clocks after upload so holdout starts at steady-state boost
        // clocks (matching `probe_gpu`'s post-upload `warmup_gpu`).
        probe.warmup_clocks(max_bytes);
        probe
    }

    fn storage_kind_label(&self) -> &'static str {
        match self {
            Self::Cuda { .. } => "cuda_device",
            #[cfg(target_os = "macos")]
            Self::Metal { storage_kind, .. } => storage_kind,
            Self::Vulkan { .. } => "vulkan_device",
            Self::Cpu { .. } => "host_ram",
        }
    }

    fn is_gpu(&self) -> bool {
        !matches!(self, Self::Cpu { .. })
    }

    fn dispatch_gpu_batch_unverified(
        &self,
        bytes: u64,
        passes: u64,
        reps: usize,
        streaming: bool,
    ) -> f64 {
        match self {
            Self::Cuda {
                service,
                stream_module,
                cached_module,
                src,
                sinks,
                grid,
            } => {
                let module = if streaming { stream_module } else { cached_module };
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let word_bytes = pack_u64_words(&[bytes / 16, passes, lanes]);
                let launch = seismic_cuda::direct::DirectLaunch {
                    module,
                    function: 0,
                    buffers: &[(src, 0), (&sinks[0], 0)],
                    words: &word_bytes,
                    scalar_results: None,
                    grid: [grid.grid_ctas, 1, 1],
                    block: [u64::from(grid.block_threads), 1, 1],
                    shared_bytes: 0,
                };
                let mut batch = seismic_cuda::direct::DirectBatch::new(
                    service,
                    seismic_cuda::NativeStream::Compute,
                )
                .expect("start CUDA warmup DirectBatch");
                for _ in 0..reps {
                    batch.launch(&launch).expect("enqueue CUDA warmup stream");
                }
                let sub = batch.commit().expect("commit CUDA warmup stream");
                sub.finish().expect("wait CUDA warmup stream");
                sub.device_seconds().expect("CUDA warmup device_seconds")
            }
            #[cfg(target_os = "macos")]
            Self::Metal {
                service,
                stream_pipeline,
                cached_pipeline,
                src,
                sinks,
                grid,
                ..
            } => {
                let pipeline = if streaming {
                    stream_pipeline
                } else {
                    cached_pipeline
                };
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let word_bytes = pack_u64_words(&[bytes / 16, passes, lanes]);
                let launch = seismic_metal::DirectLaunch {
                    pipeline,
                    buffers: &[(&**src, 0), (&*sinks[0], 0)],
                    words: &word_bytes,
                    scalar_results: None,
                    threadgroups: [grid.grid_ctas, 1, 1],
                    grid: None,
                    threads_per_threadgroup: [u64::from(grid.block_threads), 1, 1],
                    threadgroup_bytes: 0,
                };
                let mut batch = seismic_metal::DirectBatch::observed(service)
                    .expect("start Metal warmup DirectBatch");
                for _ in 0..reps {
                    batch.encode(&launch).expect("encode Metal warmup stream");
                }
                let sub = batch.commit();
                sub.finish().expect("wait Metal warmup stream");
                sub.device_seconds().expect("Metal warmup device_seconds")
            }
            Self::Vulkan {
                service,
                stream_module,
                cached_module,
                src,
                sinks,
                grid,
            } => {
                let module = if streaming { stream_module } else { cached_module };
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let word_bytes = pack_u64_words(&[bytes / 16, passes, lanes]);
                let launch = seismic_vulkan::direct::DirectLaunch {
                    module,
                    function: 0,
                    buffers: &[(src, 0), (&sinks[0], 0)],
                    words: &word_bytes,
                    scalar_results: None,
                    groups: [grid.grid_ctas, 1, 1],
                    grid: None,
                };
                let mut batch = seismic_vulkan::direct::DirectBatch::new(service)
                    .expect("start Vulkan warmup DirectBatch");
                for _ in 0..reps {
                    batch.launch(&launch).expect("enqueue Vulkan warmup stream");
                }
                let sub = batch.commit().expect("commit Vulkan warmup stream");
                sub.finish().expect("wait Vulkan warmup stream");
                sub.device_seconds().expect("Vulkan warmup device_seconds")
            }
            Self::Cpu { .. } => 0.0,
        }
    }

    /// Device-time GPU DVFS pre-conditioning burst (>= 50 ms device time, >= 4
    /// dispatches, capped at 500 ms host wall time), matching `warmup_gpu` and
    /// failing closed on invalid durations or wall-clock shortfall.
    fn warmup_clocks(&self, bytes: u64) {
        if !self.is_gpu() {
            return;
        }
        let host_start = std::time::Instant::now();
        let mut dispatches = 0usize;
        let mut device_seconds = 0.0_f64;
        let mut batch_reps = 1usize;
        while dispatches < 4 || device_seconds < 0.050 {
            assert!(
                host_start.elapsed() < std::time::Duration::from_millis(500),
                "GPU warmup_clocks expired 500 ms wall deadline with shortfall (dispatches={dispatches}, device_seconds={device_seconds:.6})"
            );
            let secs = self.dispatch_gpu_batch_unverified(bytes, 1, batch_reps, false);
            assert!(
                secs.is_finite() && secs > 0.0,
                "invalid non-positive GPU warmup device duration {secs} at batch_reps={batch_reps}"
            );
            dispatches += batch_reps;
            device_seconds += secs;
            if secs < 0.005 {
                batch_reps = (batch_reps * 2).min(1024);
            }
        }
    }

    /// Single-authority fail-closed device-time working-set prime burst
    /// (`>= 2` dispatches and `>= 10 ms` device time under `250 ms` wall safety
    /// deadline), delegating directly to `hardware_profile::prime_gpu_working_set_with`.
    fn prime_working_set_mode(&self, bytes: u64, streaming: bool) {
        if !self.is_gpu() {
            return;
        }
        let host_start = std::time::Instant::now();
        prime_gpu_working_set_with(
            |batch_reps| Ok(self.dispatch_gpu_batch_unverified(bytes, 1, batch_reps, streaming)),
            || host_start.elapsed(),
        )
        .unwrap_or_else(|e| {
            panic!("GPU holdout prime_working_set_mode failed at {bytes} bytes (streaming={streaming}): {e}")
        });
    }

    /// Execute 5 independently observed single-pass reads back-to-back into 5
    /// disjoint sinks (matching `hardware_profile.rs::sample_five_reads` with
    /// zero host sync/verify idle gap between timed passes).
    fn run_five_passes_checked(
        &self,
        bytes: u64,
        expected: &[u8],
        poisoned: &[u8],
        streaming: bool,
    ) -> [f64; 5] {
        match self {
            Self::Cuda {
                service,
                stream_module,
                cached_module,
                src,
                sinks,
                grid,
            } => {
                let module = if streaming { stream_module } else { cached_module };
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let word_bytes = pack_u64_words(&[bytes / 16, 1, lanes]);
                for sink in sinks {
                    service
                        .write(sink, 0, poisoned)
                        .expect("poison CUDA stream sink");
                }
                let mut subs = Vec::with_capacity(5);
                for sink in sinks {
                    let launch = seismic_cuda::direct::DirectLaunch {
                        module,
                        function: 0,
                        buffers: &[(src, 0), (sink, 0)],
                        words: &word_bytes,
                        scalar_results: None,
                        grid: [grid.grid_ctas, 1, 1],
                        block: [u64::from(grid.block_threads), 1, 1],
                        shared_bytes: 0,
                    };
                    let mut batch = seismic_cuda::direct::DirectBatch::new(
                        service,
                        seismic_cuda::NativeStream::Compute,
                    )
                    .expect("start CUDA DirectBatch");
                    batch.launch(&launch).expect("enqueue CUDA stream probe");
                    subs.push(batch.commit().expect("commit CUDA stream probe"));
                }
                let mut secs = [0.0f64; 5];
                for (slot, sub) in secs.iter_mut().zip(subs) {
                    sub.finish().expect("wait CUDA stream probe");
                    *slot = sub.device_seconds().expect("CUDA stream device_seconds");
                }
                let mut got = vec![0u8; expected.len()];
                for sink in sinks {
                    service.read(sink, 0, &mut got).expect("read CUDA sink");
                    assert_eq!(
                        got, expected,
                        "CUDA production stream probe checksum mismatch at {bytes} bytes"
                    );
                }
                secs
            }
            #[cfg(target_os = "macos")]
            Self::Metal {
                service,
                stream_pipeline,
                cached_pipeline,
                src,
                sinks,
                grid,
                ..
            } => {
                let pipeline = if streaming {
                    stream_pipeline
                } else {
                    cached_pipeline
                };
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let word_bytes = pack_u64_words(&[bytes / 16, 1, lanes]);
                for sink in sinks {
                    service
                        .write(sink, 0, poisoned)
                        .expect("poison Metal stream sink");
                }
                let mut subs = Vec::with_capacity(5);
                for sink in sinks {
                    let launch = seismic_metal::DirectLaunch {
                        pipeline,
                        buffers: &[(&**src, 0), (&**sink, 0)],
                        words: &word_bytes,
                        scalar_results: None,
                        threadgroups: [grid.grid_ctas, 1, 1],
                        grid: None,
                        threads_per_threadgroup: [u64::from(grid.block_threads), 1, 1],
                        threadgroup_bytes: 0,
                    };
                    let mut batch = seismic_metal::DirectBatch::observed(service)
                        .expect("start Metal observed DirectBatch");
                    batch.encode(&launch).expect("encode Metal stream probe");
                    subs.push(batch.commit());
                }
                let mut secs = [0.0f64; 5];
                for (slot, sub) in secs.iter_mut().zip(subs) {
                    sub.finish().expect("wait Metal stream probe");
                    *slot = sub.device_seconds().expect("Metal stream device_seconds");
                }
                let mut got = vec![0u8; expected.len()];
                for sink in sinks {
                    service.read(sink, 0, &mut got).expect("read Metal sink");
                    assert_eq!(
                        got, expected,
                        "Metal production stream probe checksum mismatch at {bytes} bytes"
                    );
                }
                secs
            }
            Self::Vulkan {
                service,
                stream_module,
                cached_module,
                src,
                sinks,
                grid,
            } => {
                let module = if streaming { stream_module } else { cached_module };
                let lanes = grid.grid_ctas * u64::from(grid.block_threads);
                let word_bytes = pack_u64_words(&[bytes / 16, 1, lanes]);
                for sink in sinks {
                    service
                        .write(sink, 0, poisoned)
                        .expect("poison Vulkan stream sink");
                }
                let mut subs = Vec::with_capacity(5);
                for sink in sinks {
                    let launch = seismic_vulkan::direct::DirectLaunch {
                        module,
                        function: 0,
                        buffers: &[(src, 0), (sink, 0)],
                        words: &word_bytes,
                        scalar_results: None,
                        groups: [grid.grid_ctas, 1, 1],
                        grid: None,
                    };
                    let mut batch = seismic_vulkan::direct::DirectBatch::new(service)
                        .expect("start Vulkan DirectBatch");
                    batch.launch(&launch).expect("enqueue Vulkan stream probe");
                    subs.push(batch.commit().expect("commit Vulkan stream probe"));
                }
                let mut secs = [0.0f64; 5];
                for (slot, sub) in secs.iter_mut().zip(subs) {
                    sub.finish().expect("wait Vulkan stream probe");
                    *slot = sub.device_seconds().expect("Vulkan stream device_seconds");
                }
                let mut got = vec![0u8; expected.len()];
                for sink in sinks {
                    service.read(sink, 0, &mut got).expect("read Vulkan sink");
                    assert_eq!(
                        got, expected,
                        "Vulkan production stream probe checksum mismatch at {bytes} bytes"
                    );
                }
                secs
            }
            Self::Cpu {
                executor,
                words,
                workers,
            } => {
                let run_one = || {
                    let w = *workers as usize;
                    let width = (bytes / 4) as usize / w;
                    let expected = |worker: usize| {
                        let start = width * worker;
                        stream_prefix_checksum((start + width) as u64)
                            .wrapping_sub(stream_prefix_checksum(start as u64))
                    };
                    let sinks: Vec<AtomicU32> = (0..w)
                        .map(|worker| AtomicU32::new(!expected(worker)))
                        .collect();
                    let cohort = std::sync::Barrier::new(w);
                    let longest = AtomicU64::new(0);
                    let mut passes = 1u32;
                    loop {
                        longest.store(0, Ordering::Relaxed);
                        run_cpu_workers(executor, |worker| {
                            let start = width * worker;
                            let slice = &words[start..start + width];
                            cohort.wait();
                            let t0 = std::time::Instant::now();
                            let mut last_sum = 0u32;
                            for _ in 0..passes {
                                last_sum = sum_stream_words(black_box(slice));
                            }
                            let ns = t0.elapsed().as_nanos() as u64;
                            sinks[worker].store(last_sum, Ordering::Relaxed);
                            longest.fetch_max(ns, Ordering::Relaxed);
                            cohort.wait();
                        });
                        for (worker, sink) in sinks.iter().enumerate() {
                            assert_eq!(
                                sink.load(Ordering::Relaxed),
                                expected(worker),
                                "CPU production stream probe worker {worker} checksum mismatch at {bytes} bytes"
                            );
                        }
                        let ns = longest.load(Ordering::Relaxed);
                        if ns > 0 {
                            break (ns as f64) / f64::from(passes) / 1e9;
                        }
                        passes = passes
                            .checked_mul(2)
                            .expect("CPU body duration below clock resolution");
                    }
                };
                let _ = run_one(); // CPU prime pass
                [run_one(), run_one(), run_one(), run_one(), run_one()]
            }
        }
    }

    fn grid_info(&self) -> Option<PrimedGridRead> {
        match self {
            Self::Cuda { grid, .. } => Some(*grid),
            #[cfg(target_os = "macos")]
            Self::Metal { grid, .. } => Some(*grid),
            Self::Vulkan { grid, .. } => Some(*grid),
            Self::Cpu { .. } => None,
        }
    }

    /// Production protocol (`hardware_profile.rs::sample_five_reads`): normal
    /// cached global loads (`streaming = false`), device-time priming burst
    /// after CPU oracle computation, followed by 5 back-to-back independently
    /// timed single-pass reads into disjoint sinks, returning
    /// `(median_gbs, sorted_5_samples_gbs)`.
    fn measure_working_set_gbs(&self, bytes: u64) -> (f64, [f64; 5]) {
        self.measure_working_set_gbs_mode(bytes, false)
    }

    fn measure_working_set_gbs_mode(&self, bytes: u64, streaming: bool) -> (f64, [f64; 5]) {
        let (expected, poisoned) = if let Some(grid) = self.grid_info() {
            let lanes = grid.grid_ctas * u64::from(grid.block_threads);
            let exp = production_stream_read_output(bytes, lanes, grid.block_threads, 1);
            let pois: Vec<u8> = exp.iter().map(|&b| !b).collect();
            (exp, pois)
        } else {
            (Vec::new(), Vec::new())
        };
        self.prime_working_set_mode(bytes, streaming);
        let times = self.run_five_passes_checked(bytes, &expected, &poisoned, streaming);
        let mut rates = [0.0_f64; 5];
        for (slot, secs) in rates.iter_mut().zip(times) {
            assert!(
                secs.is_finite() && secs > 0.0,
                "invalid timed pass seconds {secs} at {bytes} bytes"
            );
            *slot = (bytes as f64) / secs / 1e9;
        }
        rates.sort_by(f64::total_cmp);
        (rates[2], rates)
    }
}

struct CpuWorkersStep<F> {
    workers: usize,
    work: F,
}

impl<F: Fn(usize) + Sync> seismic_cpu::NativeSteps for CpuWorkersStep<F> {
    fn count(&self) -> usize {
        1
    }

    fn step(&self, _index: usize) -> seismic_cpu::NativeStep {
        seismic_cpu::NativeStep {
            items: self.workers as u64,
            shared_bytes: 0,
            workers: self.workers,
        }
    }

    fn run(&self, _index: usize, item: u64, _shared: &mut [u8]) {
        (self.work)(item as usize);
    }
}

fn run_cpu_workers(executor: &seismic_cpu::Executor, work: impl Fn(usize) + Sync) {
    let step = CpuWorkersStep {
        workers: executor.workers(),
        work,
    };
    let (res, _) = executor.run_native(&step, seismic_runtime::native::trace::host_seconds);
    res.expect("CPU worker step execution");
}

// ---------------------------------------------------------------------------
// Hardware Test 2: Hold-Out Working-Set Midpoints Strictly Between Knots
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn run_holdout_child(backend_str: &str, isolated_cache_home: &Path) {
    let backend = parse_backend_name(backend_str);
    let devices = Devices::discover(&[]).expect("holdout child discover devices");
    let (executor_id, selector) = resolve_canonical_executor(&devices, backend, None);
    let (open_res, origin_events) =
        capture_calibration_origins(|| open_isolated_executor(&devices, executor_id));
    let device = open_res
        .unwrap_or_else(|e| panic!("holdout child failed to open {backend:?} ({selector}): {e}"));
    let origin = require_single_calibration_origin(
        &format!("holdout child on {backend:?} ({selector})"),
        origin_events,
    );

    // Confirm this child ran a fresh calibration (at current HARDWARE_PROBE_REV)
    // inside its isolated temp cache directory (never silently reusing an
    // unrelated user cache).
    assert_eq!(
        origin.profile_origin, "Measured",
        "isolated holdout calibration on {backend:?} ({selector}) must measure primary HardwareProfile (got {})",
        origin.profile_origin
    );
    assert_eq!(
        origin.services_origin, "Measured",
        "isolated holdout calibration on {backend:?} ({selector}) must measure DevicePhysics services (got {})",
        origin.services_origin
    );
    let probe_runs = seismic_runtime::probes::probe_runs();
    let probe_misses = seismic_runtime::probes::probe_misses();
    assert!(
        probe_runs >= 1,
        "isolated holdout calibration on {backend:?} ({selector}) must execute fresh probes (probe_runs={probe_runs})"
    );
    assert_eq!(
        probe_misses, 0,
        "isolated holdout calibration on {backend:?} ({selector}) must have zero probe misses"
    );

    let topology = device.topology();
    let identity = topology
        .executor_identity(device.info().id())
        .expect("opened executor has identity in topology");
    let isolated_store = DirectoryStore::open(
        isolated_cache_home.join("seismic").join("programs"),
        DEFAULT_CAPACITY,
        |_, _| Eviction::Kept,
    )
    .expect("open isolated DirectoryStore for holdout provenance verification");
    let stored_profile = stored_hardware_profile(&isolated_store, &identity)
        .unwrap_or_else(|| {
            panic!(
                "isolated temp cache must contain freshly persisted HardwareProfile (rev={HARDWARE_PROBE_REV})"
            )
        });
    assert_eq!(
        &stored_profile,
        device.hardware_profile(),
        "isolated stored_hardware_profile (rev={HARDWARE_PROBE_REV}) disagrees with opened device profile"
    );
    drop(isolated_store);

    // Credit live backend work on `mrig`'s test recorder.
    let charges = Charges::tally(&device);
    let _touch = TensorInner::zeros(&charges, representation("u32").expect("u32 repr"), &[1])
        .expect("allocate 1-u32 tensor");

    let physics = device.device_physics();
    let spec = device.device_spec();
    let curve = physics.memory().curve();
    let obs = curve.observations();
    assert!(
        obs.len() >= 3,
        "{backend:?} ({}) requires >= 3 calibrated working-set knots, found {}",
        spec.device_id(),
        obs.len()
    );

    eprintln!(
        "=== CALIBRATION_HOLDOUT_KNOTS (rev={HARDWARE_PROBE_REV}) device={} selector={} backend={} profile_origin={} services_origin={} probe_runs={probe_runs} probe_misses={probe_misses} provenance_verified=true knots={} ===",
        spec.device_id(),
        selector,
        backend.as_str(),
        origin.profile_origin,
        origin.services_origin,
        obs.len()
    );
    let mut knots_desc = Vec::with_capacity(obs.len());
    for (idx, item) in obs.iter().enumerate() {
        let bytes = item.key().bytes();
        let s = item.samples_bytes_per_ns();
        knots_desc.push((bytes, s[2]));
        eprintln!(
            "  knot[{idx:02}] bytes={bytes:>10} ({:>7.2} MiB) lo={:>7.2} nom={:>7.2} hi={:>7.2} GB/s marginal={:?}",
            bytes as f64 / (1024.0 * 1024.0),
            s[0],
            s[2],
            s[4],
            item.repeat_marginal()
        );
    }

    // Part A: Leave-one-out hold-out diagnostic table on the calibrated
    // OperationalReads curve itself.
    eprintln!(
        "--- Leave-One-Out Calibrated Curve Holdout Diagnostic (device={}) ---",
        spec.device_id()
    );
    for hold_idx in 1..(obs.len() - 1) {
        let held = &obs[hold_idx];
        let held_bytes = held.key().bytes();
        let actual_gbs = held.samples_bytes_per_ns()[2];
        let reduced_obs: Vec<ReadObservation> = obs
            .iter()
            .enumerate()
            .filter_map(|(i, o)| (i != hold_idx).then_some(*o))
            .collect();
        let reduced_physics = spec
            .calibrate_with_launch(
                physics.memory().dram_read().is_some(),
                physics.memory().l2_read().is_some(),
                reduced_obs,
                Ok(physics.launch_rate()),
                |service| physics.get_samples(service).map_err(|e| e.to_string()),
            )
            .expect("reconstruct reduced-knot DevicePhysics for leave-one-out");
        let reduced_curve = reduced_physics.memory().curve();
        let pred_interp = reduced_curve.interpolated_samples(held_bytes);
        let pred_env = reduced_curve.rate(held_bytes);
        let rel_err = relative_prediction_error(pred_interp.nominal(), actual_gbs)
            .expect("valid leave-one-out rate comparison");
        let in_env = actual_gbs >= pred_env.lo() && actual_gbs <= pred_env.hi();
        eprintln!(
            "  loo[{hold_idx:02}] bytes={held_bytes:>10} ({:>7.2} MiB) actual={actual_gbs:>7.2} pred={:>7.2} err={:>6.2}% env=[{:.2}, {:.2}] in_env={in_env}",
            held_bytes as f64 / (1024.0 * 1024.0),
            pred_interp.nominal(),
            rel_err * 100.0,
            pred_env.lo(),
            pred_env.hi(),
        );
    }

    // Part B: Direct production-equivalent live stream probe at held-out
    // midpoints STRICTLY between adjacent calibrated knots, gating the
    // ACTUAL calibrated `OperationalReads` prediction (`curve.interpolated_samples`)
    // against the live measured rate at `< 5%`.
    let first_key = obs[0].key();
    let align = match first_key {
        ReadTraversal::Grid(_) => 16u64,
        ReadTraversal::WorkerPool { workers, .. } => 16 * u64::from(workers),
    };
    let selected = select_holdout_midpoints(&knots_desc, align)
        .unwrap_or_else(|e| panic!("failed to select holdout midpoints on {backend:?}: {e}"));
    for cand in &selected {
        assert!(
            cand.mid_bytes > cand.lo_bytes && cand.mid_bytes < cand.hi_bytes,
            "midpoint must lie strictly between adjacent knots"
        );
        assert!(
            curve.at(first_key.with_bytes(cand.mid_bytes)).is_err(),
            "held-out midpoint {} must not already be a calibrated knot",
            cand.mid_bytes
        );
        assert!(
            !curve.extrapolates(cand.mid_bytes),
            "held-out midpoint {} must lie strictly inside calibrated domain",
            cand.mid_bytes
        );
    }

    let max_bytes = selected
        .iter()
        .map(|c| c.hi_bytes)
        .max()
        .expect("non-empty selected midpoint intervals");
    let probe = ProductionStreamProbe::open(&device, max_bytes, first_key);

    // Measure EVERY unique anchor and hold-out midpoint in ONE clean global
    // strictly descending sweep (matching `stream::measure_observed`'s
    // descending working-set physics without overlapping-anchor order inversions).
    let mut unique_footprints: BTreeSet<u64> = BTreeSet::new();
    for cand in &selected {
        unique_footprints.insert(cand.hi_bytes);
        unique_footprints.insert(cand.mid_bytes);
        unique_footprints.insert(cand.lo_bytes);
    }
    let mut live_cache: BTreeMap<u64, (f64, [f64; 5])> = BTreeMap::new();
    for &bytes in unique_footprints.iter().rev() {
        live_cache.insert(bytes, probe.measure_working_set_gbs(bytes));
    }

    let unresolved_curve_cliffs = device.hardware_profile().unresolved_cliffs();
    assert_eq!(
        unresolved_curve_cliffs,
        unresolved_cliffs(obs),
        "HardwareProfile::unresolved_cliffs must match OperationalReads observations"
    );
    eprintln!(
        "--- Production-Equivalent Stream Hold-Out vs Calibrated ReadCurve (device={}, selector={}, storage_kind={}, max_bytes={}, global_desc_points={}, unresolved_cliffs={:?}) ---",
        spec.device_id(),
        selector,
        probe.storage_kind_label(),
        max_bytes,
        unique_footprints.len(),
        unresolved_curve_cliffs,
    );
    let mut failures = Vec::new();
    for cand in &selected {
        let (live_hi, _) = live_cache[&cand.hi_bytes];
        let (live_mid, live_mid_samples) = live_cache[&cand.mid_bytes];
        let (live_lo, _) = live_cache[&cand.lo_bytes];

        let curve_pred = curve.interpolated_samples(cand.mid_bytes);
        let curve_env = curve.rate(cand.mid_bytes);
        let unresolved_cliff = device.hardware_profile().unresolved_cliff_at(cand.mid_bytes);
        assert_eq!(
            unresolved_cliff,
            unresolved_cliff_at(obs, cand.mid_bytes),
            "HardwareProfile::unresolved_cliff_at must match stream::unresolved_cliff_at"
        );
        let marginal_lo = curve.marginal(cand.lo_bytes);
        let marginal_hi = curve.marginal(cand.hi_bytes);
        let curve_vs_live_err = relative_prediction_error(curve_pred.nominal(), live_mid)
            .expect("valid calibrated ReadCurve vs live holdout comparison");
        let anchor_lo_err = relative_prediction_error(cand.lo_rate, live_lo)
            .expect("valid lo anchor comparison");
        let anchor_hi_err = relative_prediction_error(cand.hi_rate, live_hi)
            .expect("valid hi anchor comparison");
        let live_interp = harmonic_time_interp_rate(
            cand.lo_bytes,
            live_lo,
            cand.hi_bytes,
            live_hi,
            cand.mid_bytes,
        )
        .expect("valid live endpoint interpolation");
        let live_interp_err = relative_prediction_error(live_interp, live_mid)
            .expect("valid live interpolation error");
        let in_curve_env = live_mid >= curve_env.lo() && live_mid <= curve_env.hi();

        eprintln!(
            "  holdout[{}] [{:.2} < {:.2} < {:.2} MiB] jump={:.1}% | curve_pred={:.2} (env=[{:.2},{:.2}]) | live_mid={:.2} [s={:.2}..{:.2}] | GATE curve_vs_live_err={:.2}% | unresolved_cliff={:?} | marginals=(lo={:?}, hi={:?}) | anchors(lo={:.2}/{:.2} err={:.2}%, hi={:.2}/{:.2} err={:.2}%) | diag_live_interp_err={:.2}% in_env={in_curve_env}",
            cand.role,
            cand.lo_bytes as f64 / (1024.0 * 1024.0),
            cand.mid_bytes as f64 / (1024.0 * 1024.0),
            cand.hi_bytes as f64 / (1024.0 * 1024.0),
            cand.step_jump_ratio * 100.0,
            curve_pred.nominal(),
            curve_env.lo(),
            curve_env.hi(),
            live_mid,
            live_mid_samples[0],
            live_mid_samples[4],
            curve_vs_live_err * 100.0,
            unresolved_cliff,
            marginal_lo,
            marginal_hi,
            cand.lo_rate,
            live_lo,
            anchor_lo_err * 100.0,
            cand.hi_rate,
            live_hi,
            anchor_hi_err * 100.0,
            live_interp_err * 100.0,
        );

        // Any hold-out footprint landing inside an unresolved cliff interval
        // MUST fail qualification rather than being silently treated as a
        // certified smooth interpolation.
        if let Some(cliff) = unresolved_cliff {
            failures.push(format!(
                "{} ({:.2} MiB): footprint lies inside unresolved cliff [{:.2}, {:.2}] MiB (max_pred_err={:.1}%, noise={:.1}%, marginals=({:?}, {:?}))",
                cand.role,
                cand.mid_bytes as f64 / (1024.0 * 1024.0),
                cliff.lo_bytes as f64 / (1024.0 * 1024.0),
                cliff.hi_bytes as f64 / (1024.0 * 1024.0),
                cliff.max_pred_err * 100.0,
                cliff.replicate_noise * 100.0,
                marginal_lo,
                marginal_hi,
            ));
        }

        // Gate on the ACTUAL calibrated ReadCurve prediction vs the
        // production-equivalent live stream probe measurement!
        if curve_vs_live_err >= 0.05 {
            failures.push(format!(
                "{} ({:.2} MiB in [{:.2}, {:.2}] MiB): calibrated ReadCurve prediction error={:.2}% >= 5.0% (curve_pred={:.2} vs live_mid={:.2} GB/s)",
                cand.role,
                cand.mid_bytes as f64 / (1024.0 * 1024.0),
                cand.lo_bytes as f64 / (1024.0 * 1024.0),
                cand.hi_bytes as f64 / (1024.0 * 1024.0),
                curve_vs_live_err * 100.0,
                curve_pred.nominal(),
                live_mid
            ));
        }
    }

    // Controlled A/B diagnostic on GPU (strictly AFTER gated holdouts have been
    // measured so it never perturbs their cache state): alternates
    // `streaming=true` vs `streaming=false` on the EXACT SAME allocation and
    // device context, covering BOTH the post-refinement `knee_primary` anchor
    // AND the pre-refinement half-L2 anchor (e.g. 48 MiB on 96 MiB L2 GPUs).
    if probe.is_gpu() {
        let mut diag_anchors: Vec<(&'static str, u64, u64, f64)> = Vec::new();
        if let Some(largest) = selected.iter().find(|c| c.role == "largest_tier") {
            diag_anchors.push(("largest_tier_hi", largest.hi_bytes, largest.hi_bytes, largest.hi_rate));
        }
        if let Some(primary) = selected.iter().find(|c| c.role == "knee_primary") {
            diag_anchors.push(("knee_primary_lo", primary.lo_bytes, primary.hi_bytes, primary.lo_rate));
        }
        if let Some(l2_bytes) = device
            .device_physics()
            .memory()
            .l2_capacity_bytes()
            .map(std::num::NonZeroU64::get)
        {
            let target_half_l2 = l2_bytes / 2;
            if let Some(&(anchor, cal_rate)) = knots_desc
                .iter()
                .filter(|&&(b, _)| b <= max_bytes)
                .min_by_key(|&&(b, _)| b.abs_diff(target_half_l2))
            {
                if diag_anchors.iter().all(|&(_, a, _, _)| a != anchor) {
                    let hi = knots_desc
                        .iter()
                        .rev()
                        .find(|&&(b, _)| b > anchor && b <= max_bytes)
                        .map(|&(b, _)| b)
                        .unwrap_or(max_bytes);
                    diag_anchors.push(("half_l2_anchor", anchor, hi, cal_rate));
                }
            }
        }
        eprintln!(
            "--- Controlled Same-Allocation A/B Anchor Diagnostic (device={}, selector={}, storage={}, grid={:?}, max_bytes={}) ---",
            spec.device_id(),
            selector,
            probe.storage_kind_label(),
            probe.grid_info(),
            max_bytes,
        );
        for (label, anchor, hi, cal_rate) in diag_anchors {
            // Interleaved alternating A/B on the exact same allocation & context.
            let _ = probe.measure_working_set_gbs_mode(hi, true);
            let (stream_desc, _) = probe.measure_working_set_gbs_mode(anchor, true);
            let _ = probe.measure_working_set_gbs_mode(hi, false);
            let (cached_desc, _) = probe.measure_working_set_gbs_mode(anchor, false);
            let _ = probe.measure_working_set_gbs_mode((anchor / 2).max(align), true);
            let (stream_asc, _) = probe.measure_working_set_gbs_mode(anchor, true);
            let _ = probe.measure_working_set_gbs_mode((anchor / 2).max(align), false);
            let (cached_asc, _) = probe.measure_working_set_gbs_mode(anchor, false);
            let _ = probe.dispatch_gpu_batch_unverified(anchor, 4, 4, true);
            let (stream_multipass, _) = probe.measure_working_set_gbs_mode(anchor, true);
            let _ = probe.dispatch_gpu_batch_unverified(anchor, 4, 4, false);
            let (cached_multipass, _) = probe.measure_working_set_gbs_mode(anchor, false);
            eprintln!(
                "  ab[{label}] anchor={:.2} MiB (hi={:.2} MiB, calibrated={:.2} GB/s): stream_desc={:.2} cached_desc={:.2} | stream_asc={:.2} cached_asc={:.2} | stream_multipass={:.2} cached_multipass={:.2} GB/s",
                anchor as f64 / (1024.0 * 1024.0),
                hi as f64 / (1024.0 * 1024.0),
                cal_rate,
                stream_desc,
                cached_desc,
                stream_asc,
                cached_asc,
                stream_multipass,
                cached_multipass,
            );
        }
    }

    assert!(
        failures.is_empty(),
        "calibrated ReadCurve prediction vs production-equivalent live holdout exceeded 5% on {backend:?} ({}):\n  {}",
        spec.device_id(),
        failures.join("\n  ")
    );
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn calibration_holdout_working_set_points_between_knots() {
    #[cfg(not(unix))]
    {
        panic!(
            "XDG_CACHE_HOME cache isolation is Unix-only (see artifacts.rs:cache_directory); \
             refusing to run working-set holdout test against an unisolated user cache"
        );
    }

    #[cfg(unix)]
    {
        if let Ok(backend_str) = std::env::var(HOLDOUT_CHILD_BACKEND_ENV) {
            let cache_home =
                PathBuf::from(std::env::var_os(HOLDOUT_CHILD_CACHE_ENV).expect("holdout cache env"));
            run_holdout_child(&backend_str, &cache_home);
            return;
        }

        if registry::test_setup_only() {
            registry::test_device_reached("opens real device for working-set holdout verification");
        }

        let backends = target_backends_for_hardware_test();
        let exe = std::env::current_exe().expect("locate current test executable");
        for backend in backends {
            let isolated_cache =
                TempDirGuard::create(&format!("seismic_cal_holdout_{}", backend.as_str()));
            let output = Command::new(&exe)
                .args(["--exact", TEST2_NAME, "--ignored", "--nocapture"])
                .env("XDG_CACHE_HOME", isolated_cache.path())
                .env(HOLDOUT_CHILD_BACKEND_ENV, backend.as_str())
                .env(HOLDOUT_CHILD_CACHE_ENV, isolated_cache.path())
                .output()
                .unwrap_or_else(|e| {
                    panic!("failed to spawn isolated holdout child for {backend:?}: {e}")
                });

            let stderr = String::from_utf8_lossy(&output.stderr);
            if !stderr.is_empty() {
                eprint!("{stderr}");
            }
            if !output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                panic!(
                    "isolated holdout child for {backend:?} failed with {status}\n--- stdout ---\n{stdout}",
                    status = output.status
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware Test 3: RTX 5090 / GPU Split-K Mechanism Accounting & Pruning
// ---------------------------------------------------------------------------

/// Enumerate the exact ordered provider alternative domain (`0..N`) for a
/// singleton entry using the identical composition, `PlanGraph`, writable
/// output map, and `prepare_bound_plan_graph_families` call as
/// `build_formed_regions_for_device`, returning each ordinal's split-K
/// partition count (`S >= 1`).
fn enumerate_singleton_split_k_ordinals(
    source: &str,
    entry_name: &str,
    bindings: &StagedBindings,
    precision: &PrecisionContract,
    batch_m: u32,
    device_spec: &DeviceSpec,
) -> Vec<u32> {
    let ast = parse_module(source).expect("parse entry source");
    let checked = check_module(source, &ast).expect("check entry source");
    let mono = monomorphize_entry(&checked, entry_name, bindings.clone(), precision.clone())
        .expect("monomorphize entry");
    let lifted = lift_monomorphized_entry(&mono).expect("lift monomorphized entry");

    let ports: Vec<EntryPortBinding> = lifted
        .program
        .views
        .iter()
        .filter_map(|view| match view {
            ViewDecl::Physical { id, role, .. } if *role != TensorRole::Scratch => {
                let name = format!("arg_{}", id.0);
                Some(EntryPortBinding {
                    local_tensor: *id,
                    port_name: name.clone(),
                    target: RegionPortTarget::External {
                        name,
                        is_mut: *role != TensorRole::Input,
                    },
                })
            }
            _ => None,
        })
        .collect();

    let mut program = lifted.program;
    program.precision = program.precision.intersect(precision);
    let input = RegionEntryInput {
        entry_name: entry_name.to_owned(),
        bindings_signature: encode_hex(&bindings.stable_digest()),
        program,
        port_bindings: ports,
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };

    let composed = compose_region_for_device_spec(
        &[input],
        RegionDispatchRegime::Decode { batch_m },
        device_spec,
    )
    .expect("compose singleton region");

    let options = ScheduleProgramOptions::for_device(device_spec)
        .with_precision(composed.program.precision.clone())
        .with_row_range(1..u64::from(batch_m) + 1);

    let pg = build_plan_graph_from_composed_for_device_spec(
        &composed,
        device_spec,
        Some(batch_m),
        Some(&options),
        None,
        None,
    )
    .expect("build PlanGraph for singleton region");

    let mut outputs = BTreeMap::<TensorId, Vec<String>>::new();
    for port in &composed.cache_key.external_slot_incidence {
        if port.is_mut {
            let (name, _) = &composed.cache_key.external_port_order[port.external_slot_idx];
            outputs
                .entry(composed.external_tensors[name])
                .or_default()
                .push(port.port_name.clone());
        }
    }

    let prepared = prepare_bound_plan_graph_families(
        &pg,
        &composed.program,
        false,
        device_spec,
        options.admit_quantized_act_i8,
        None,
        Some(&outputs),
        None,
    )
    .expect("prepare_bound_plan_graph_families for singleton entry");
    let mut ordinal_splits = Vec::new();
    for group in &prepared.groups {
        for fam in &group.families {
            match fam {
                RealizationFamily::Singleton(coupled) => {
                    let s = match &coupled.merged.alternative.payload {
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractMultiRowWarp { realization, .. },
                        ) => realization.split.as_ref().map_or(1, |sp| sp.partitions),
                        _ => 1,
                    };
                    ordinal_splits.push(s);
                }
                RealizationFamily::Parametric(pf) => {
                    for s in pf.domain.iter() {
                        match &pf.kind {
                            ParametricSplitKind::ContractSplit(_) => ordinal_splits.push(s),
                            ParametricSplitKind::DecodeSplitKv(_) => ordinal_splits.push(1),
                        }
                    }
                }
            }
        }
    }
    ordinal_splits
}

struct SplitKRunReport {
    accounting: SplitKMechanismAccounting,
    formation_exclusions: Option<FormationExclusions>,
    compiled_programs: u64,
}

fn run_cuda_dense_output_split_k_search(
    test_name: &str,
    n_dim: u32,
    k_dim: u32,
) -> Option<SplitKRunReport> {
    if registry::test_setup_only() {
        registry::test_device_reached("opens real GPU for split-K pruning verification");
    }

    let requested = registry::requested_test_backend();
    registry::record_test_asked(requested);

    // Reported-residency CUBIN/PTX split-K branch-and-bound pruning applies
    // strictly to CUDA GPUs. Record an explicit `none` skip when `mrig` targets
    // a non-CUDA backend (never a misleading pass), and fail closed if invoked
    // unconstrained without an available CUDA GPU.
    let backend = match requested {
        Some(BackendName::Cuda) => BackendName::Cuda,
        Some(other) => {
            registry::record_test_selected_none(other);
            return None;
        }
        None => {
            let devices = Devices::discover(&[]).expect("discover devices");
            let has_cuda = devices.topology().executors().iter().any(|e| {
                e.backend() == BackendName::Cuda && *e.availability() == Availability::Available
            });
            assert!(
                has_cuda,
                "{test_name} requires an available CUDA GPU (refusing to silently skip or pass on non-CUDA)"
            );
            BackendName::Cuda
        }
    };

    let devices = Devices::discover(&[]).expect("discover devices");
    let (executor_id, selector) = resolve_canonical_executor(&devices, backend, None);
    let device = open_isolated_executor(&devices, executor_id)
        .unwrap_or_else(|e| panic!("failed to open GPU backend {backend:?} ({selector}): {e}"));

    let mut bindings = StagedBindings::default();
    bindings
        .reprs
        .insert("A".into(), representation("f16").expect("f16 repr"));
    bindings
        .reprs
        .insert("DW".into(), representation("q8g32s").expect("q8g32s repr"));
    bindings.optional_ports.insert("inject".into(), false);
    bindings.optional_ports.insert("down_scale".into(), false);
    bindings.optional_ports.insert("down_bound".into(), false);
    bindings.known_dims.insert("M".into(), 1);
    bindings.known_dims.insert("O".into(), 1);
    bindings.known_dims.insert("H".into(), n_dim);
    bindings.known_dims.insert("F".into(), k_dim);
    bindings.known_dims.insert("SN".into(), 1);
    bindings.known_dims.insert("IN".into(), 0);

    let precision = PrecisionContract::default();

    // 1. Enumerate the exact provider ordinal domain (0..N) and extract each
    //    candidate's split-K partition count S so we can account 1:1 for
    //    generated vs BnB-excluded vs unexcluded vs compiled split IDs.
    let ordinal_splits = enumerate_singleton_split_k_ordinals(
        FEED_FORWARD_SOURCE,
        "dense_output",
        &bindings,
        &precision,
        1,
        device.device_spec(),
    );

    let entry_spec = RegionEntrySourceSpec {
        source: FEED_FORWARD_SOURCE,
        entry_name: "dense_output".to_owned(),
        bindings,
        precision: precision.clone(),
        port_wires: Vec::new(),
        barrier_flags: OpBarrierFlags::default(),
        shared_input_key: None,
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };

    let mut cache = FormedRegionCompileCache::new();
    let formed_before = device.programs_formed();
    let trace_scope = device
        .trace_formation()
        .expect("start exclusive formation trace scope");

    let plan = build_formed_regions_for_device(
        &device,
        &[entry_spec],
        RowRegime::Decode,
        1,
        &precision,
        &mut cache,
    )
    .unwrap_or_else(|e| panic!("build_formed_regions_for_device failed on {backend:?}: {e}"));

    let trace_records = trace_scope.collect();
    let formed_after = device.programs_formed();

    // Credit live device work on the opened GPU.
    let charges = Charges::tally(&device);
    let _probe = TensorInner::zeros(&charges, representation("u32").expect("u32 repr"), &[1])
        .expect("allocate 1-u32 tensor on GPU");

    let search = &plan.search_result;
    let stats = &search.stats;
    let accounting =
        account_split_k_mechanism(&ordinal_splits, search.formation_exclusions.as_ref())
            .expect("FormationExclusions ordinals must map 1:1 into generated domain");
    let winning_split_k = alternative_split_k_partitions(search.winning_region_alternative(0));
    let compiled_programs = formed_after.compiles - formed_before.compiles;
    let formed_programs = formed_after.programs - formed_before.programs;
    let load_misses = formed_after.load_misses - formed_before.load_misses;
    let compile_seconds = formed_after.seconds - formed_before.seconds;
    let winning_predicted_us = search
        .winning_cost
        .predicted_us()
        .expect("calibrated GPU search must yield a complete winning latency prediction");
    let missing_rates = search.winning_cost.service_load.missing;
    let has_reported_residency = device.device_spec().limits().residency.reported().is_some();

    eprintln!(
        "=== SPLIT_K_MECHANISM_ACCOUNTING ({test_name}) ===\n\
         device={} selector={} backend={} reported_residency={has_reported_residency}\n\
         shape=dense_output(M=1,N={n_dim},K={k_dim},A=f16,DW=q8g32s) objective=Optimize\n\
         generated_domain: total={} split_k(S>=2)={} by_S={:?}\n\
         bnb_excluded:     spans={} total={} split_k(S>=2)={} by_S={:?} ceiling_us={:?} min_excluded_lower_us={:?}\n\
         unexcluded:       total={} split_k(S>=2)={} by_S={:?}\n\
         search_stats:     region_proposals_evaluated={} states_generated={} states_dominance_pruned={} infeasible_rejected={} complete_plans={}\n\
         driver_formation: compiled_programs={} formed_programs={} load_misses={} compile_seconds={:.3}s trace_records={}\n\
         winner:           split_k_S={winning_split_k} launches={} predicted_us={:.3} missing_rates={:?}",
        device.device_spec().device_id(),
        selector,
        backend.as_str(),
        accounting.generated_total,
        accounting.generated_split_k_count,
        accounting.generated_by_s,
        accounting.bnb_excluded_spans,
        accounting.bnb_excluded_total,
        accounting.bnb_excluded_split_k_count,
        accounting.bnb_excluded_by_s,
        accounting.ceiling_us,
        accounting.min_excluded_lower_us,
        accounting.unexcluded_total,
        accounting.unexcluded_split_k_count,
        accounting.unexcluded_by_s,
        stats.region_proposals_evaluated,
        stats.states_generated,
        stats.states_dominance_pruned,
        stats.infeasible_candidates_rejected,
        stats.complete_plans_evaluated,
        compiled_programs,
        formed_programs,
        load_misses,
        compile_seconds,
        trace_records.len(),
        plan.kernel_launch_count(),
        winning_predicted_us,
        missing_rates,
    );

    assert!(
        !search.is_qualification() && !search.is_experiment(),
        "split-K test must execute under full SearchObjective::Optimize"
    );
    assert!(
        missing_rates.is_empty(),
        "calibrated GPU search left missing service rates: {missing_rates:?}"
    );
    assert!(
        winning_predicted_us.is_finite() && winning_predicted_us > 0.0,
        "invalid winning predicted_us: {winning_predicted_us}"
    );
    assert!(
        accounting.generated_split_k_count > 0,
        "split-K candidate domain (S >= 2) must actually be present in dense_output proposals (by_S={:?})",
        accounting.generated_by_s
    );
    assert!(
        compiled_programs > 0,
        "expected cold compilation on fresh MemoryStore (got compiled_programs=0)"
    );
    assert!(
        has_reported_residency,
        "CUDA GPU {} must report residency limits for formation_floor.rs BnB pruning",
        device.device_spec().device_id()
    );
    assert_eq!(
        accounting.bnb_excluded_total + accounting.unexcluded_total,
        accounting.generated_total,
        "split-K exclusion accounting must partition generated domain exactly"
    );
    if let Some(ex) = search.formation_exclusions.as_ref() {
        assert!(
            ex.ceiling_us.is_finite() && ex.ceiling_us > 0.0,
            "invalid formation exclusion ceiling: {}",
            ex.ceiling_us
        );
        for span in &ex.spans {
            assert!(
                span.lower_us > ex.ceiling_us,
                "pruned span lower_us ({}) must strictly exceed ceiling_us ({})",
                span.lower_us,
                ex.ceiling_us
            );
        }
    }

    Some(SplitKRunReport {
        accounting,
        formation_exclusions: search.formation_exclusions.clone(),
        compiled_programs,
    })
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn calibration_5090_split_k_cold_candidates_prunes_and_jits() {
    // Representative Qwen 3.5 4B `dense_output` low-M decode contraction shape:
    // M = O = 1, N = H = 2560, K = F = 4096, SN = 1, IN = 0.
    // On a 170-SM RTX 5090, N=2560 only yields ~160 CTAs at S=1 and S<=4, so
    // split-K candidates may legitimately have `lower_us <= ceiling_us` and
    // survive to formation without BnB exclusion. This test honestly accounts
    // for generated vs excluded vs compiled candidates, missing_rates == {},
    // valid winner, and sound `FormationExclusions` if emitted.
    let Some(report) = run_cuda_dense_output_split_k_search(
        "calibration_5090_split_k_cold_candidates_prunes_and_jits",
        2560,
        4096,
    ) else {
        return;
    };
    if report.accounting.bnb_excluded_total > 0 {
        assert!(
            report.compiled_programs < report.accounting.generated_total as u64,
            "compiled programs ({}) must be strictly less than generated domain ({}) when BnB excludes {} candidates",
            report.compiled_programs,
            report.accounting.generated_total,
            report.accounting.bnb_excluded_total
        );
    }
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn calibration_5090_split_k_prunable_high_s_proves_bnb_exclusion() {
    // Large `dense_output` decode contraction shape:
    // M = O = 1, N = H = 8192, K = F = 16384, SN = 1, IN = 0.
    // At N=8192, S=1 already saturates 170 SMs while K=16384 exposes a deep
    // S=2..=16 split-K tail whose mandatory sequential merge launch and partial
    // buffer traffic strictly exceed the S=1 ceiling under `FormationBounds`.
    let Some(report) = run_cuda_dense_output_split_k_search(
        "calibration_5090_split_k_prunable_high_s_proves_bnb_exclusion",
        8192,
        16384,
    ) else {
        return;
    };
    let ex = report.formation_exclusions.as_ref().expect(
        "prunable high-S CUDA split-K search must emit FormationExclusions proving BnB pruning",
    );
    assert!(
        !ex.spans.is_empty(),
        "FormationExclusions must contain at least one pruned span"
    );
    assert!(
        report.accounting.bnb_excluded_total > 0,
        "FormationExclusions must exclude at least one candidate"
    );
    assert!(
        report.accounting.bnb_excluded_split_k_count > 0,
        "formation_floor.rs BnB must exclude S >= 2 split-K candidates (generated_by_S={:?}, excluded_by_S={:?})",
        report.accounting.generated_by_s,
        report.accounting.bnb_excluded_by_s
    );
    assert!(
        report.accounting.unexcluded_split_k_count < report.accounting.generated_split_k_count,
        "unexcluded split-K count ({}) must be strictly less than generated split-K count ({})",
        report.accounting.unexcluded_split_k_count,
        report.accounting.generated_split_k_count
    );
    assert!(
        report.compiled_programs < report.accounting.generated_total as u64,
        "compiled programs ({}) must be strictly less than generated domain ({}) when BnB excludes {} candidates",
        report.compiled_programs,
        report.accounting.generated_total,
        report.accounting.bnb_excluded_total
    );
}

// ---------------------------------------------------------------------------
// Pure-Host Unit Tests (Un-Ignored): Drift, Holdout Math, Guards, Accounting
// ---------------------------------------------------------------------------

#[test]
fn host_relative_drift_and_prediction_error_math_fail_closed() {
    assert_eq!(relative_drift(100.0, 100.0).unwrap(), 0.0);
    assert!((relative_drift(100.0, 91.0).unwrap() - 0.09).abs() < 1e-12);
    assert!((relative_drift(91.0, 100.0).unwrap() - 0.09).abs() < 1e-12);
    assert!(relative_drift(100.0, 91.0).unwrap() < 0.10);
    assert!(relative_drift(100.0, 90.0).unwrap() >= 0.10);

    assert_eq!(relative_prediction_error(400.0, 400.0).unwrap(), 0.0);
    assert!((relative_prediction_error(420.0, 400.0).unwrap() - 0.05).abs() < 1e-12);
    assert!((relative_prediction_error(380.0, 400.0).unwrap() - 0.05).abs() < 1e-12);
    // A 2x biased calibration must be rejected at 100% error (>= 5%).
    assert!((relative_prediction_error(800.0, 400.0).unwrap() - 1.0).abs() < 1e-12);

    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(relative_drift(bad, 100.0).is_err());
        assert!(relative_drift(100.0, bad).is_err());
        assert!(relative_prediction_error(bad, 100.0).is_err());
        assert!(relative_prediction_error(100.0, bad).is_err());
    }
}

#[test]
fn host_harmonic_time_interpolation_is_exact_on_affine_traversal_and_detects_knee() {
    const MIB: u64 = 1 << 20;

    // On any affine traversal-time model `t(B) = t_launch + B / bw`,
    // `harmonic_time_interp_rate` must reproduce the midpoint rate with 0.0 error.
    let t_launch_ns = 8_000.0;
    let bw_bytes_per_ns = 400.0;
    let rate_at = |b: u64| (b as f64) / (t_launch_ns + (b as f64) / bw_bytes_per_ns);
    let lo = 64 * MIB;
    let hi = 96 * MIB;
    let mid = 80 * MIB;
    let pred = harmonic_time_interp_rate(lo, rate_at(lo), hi, rate_at(hi), mid).unwrap();
    let exact = rate_at(mid);
    assert!(
        relative_prediction_error(pred, exact).unwrap() < 1e-12,
        "affine traversal time must interpolate exactly: pred={pred}, exact={exact}"
    );

    // Out-of-order or non-interior queries fail closed.
    assert!(harmonic_time_interp_rate(lo, 400.0, hi, 400.0, lo).is_err());
    assert!(harmonic_time_interp_rate(lo, 400.0, hi, 400.0, hi).is_err());
    assert!(harmonic_time_interp_rate(hi, 400.0, lo, 400.0, mid).is_err());

    // Synthetic RDNA3-like 64 MiB Infinity Cache half-octave curve (192 MiB top):
    // steepest drop sits between 48 MiB (in-cache 1400 GB/s) and 72 MiB (spilling 700 GB/s).
    let rdna3_knots = [
        (192 * MIB, 420.0),
        (144 * MIB, 425.0),
        (96 * MIB, 440.0),
        (72 * MIB, 700.0),
        (48 * MIB, 1400.0),
        (36 * MIB, 1450.0),
        (24 * MIB, 1460.0),
    ];
    let selected = select_holdout_midpoints(&rdna3_knots, 16).unwrap();
    let primary = selected
        .iter()
        .find(|c| c.role == "knee_primary")
        .expect("knee_primary selected");
    assert_eq!(primary.lo_bytes, 48 * MIB);
    assert_eq!(primary.hi_bytes, 72 * MIB);
    assert_eq!(primary.mid_bytes, 60 * MIB);
    assert!((primary.step_jump_ratio - 0.50).abs() < 1e-12);
    assert!(selected
        .iter()
        .any(|c| c.role == "cliff_hot_side" && c.mid_bytes == 42 * MIB));
    assert!(selected
        .iter()
        .any(|c| c.role == "largest_tier" && c.mid_bytes == 168 * MIB));
    assert!(selected
        .iter()
        .any(|c| c.role == "hot_tier" && c.mid_bytes == 30 * MIB));
    for cand in &selected {
        assert!(cand.mid_bytes.is_multiple_of(16));
        assert!(cand.lo_bytes < cand.mid_bytes && cand.mid_bytes < cand.hi_bytes);
    }

    // Post-refinement cliff curve: after adaptive bisection inserts 66, 63, 60 MiB,
    // `select_holdout_midpoints` picks fresh unseen midpoints strictly between
    // post-refinement knots including BOTH flanking sides (`cliff_cold_side` and
    // `cliff_hot_side`), never colliding with any refined knot.
    let refined_knots = [
        (192 * MIB, 377.0),
        (144 * MIB, 377.0),
        (96 * MIB, 377.0),
        (72 * MIB, 377.0),
        (66 * MIB, 377.0),
        (63 * MIB, 1338.0),
        (60 * MIB, 1338.0),
        (48 * MIB, 1338.0),
        (36 * MIB, 1338.0),
    ];
    let refined_sel = select_holdout_midpoints(&refined_knots, 16).unwrap();
    let knot_set: BTreeSet<u64> = refined_knots.iter().map(|&(b, _)| b).collect();
    assert!(refined_sel
        .iter()
        .any(|c| c.role == "cliff_cold_side" && c.lo_bytes == 66 * MIB && c.hi_bytes == 72 * MIB));
    assert!(refined_sel
        .iter()
        .any(|c| c.role == "cliff_hot_side" && c.lo_bytes == 60 * MIB && c.hi_bytes == 63 * MIB));
    for cand in &refined_sel {
        assert!(
            !knot_set.contains(&cand.mid_bytes),
            "holdout midpoint {} must not equal any refined knot",
            cand.mid_bytes
        );
    }

    // Mixed curve with both a falling cache cliff (`48 -> 72 MiB`) and a
    // non-cliff rising region (`1 -> 4 -> 16 MiB`): `knee_primary` selects the
    // falling cliff while `rising_ramp` still retains a rising-region holdout!
    let mixed_knots = [
        (192 * MIB, 377.0),
        (144 * MIB, 377.0),
        (96 * MIB, 377.0),
        (72 * MIB, 377.0),
        (48 * MIB, 1338.0),
        (16 * MIB, 1300.0),
        (4 * MIB, 900.0),
        (1 * MIB, 300.0),
    ];
    let mixed_sel = select_holdout_midpoints(&mixed_knots, 16).unwrap();
    assert!(
        mixed_sel
            .iter()
            .any(|c| c.role == "knee_primary" && c.lo_bytes == 48 * MIB && c.hi_bytes == 72 * MIB),
        "knee_primary must select the falling cache cliff, got {mixed_sel:?}"
    );
    assert!(
        mixed_sel
            .iter()
            .any(|c| c.role == "rising_ramp" && c.hi_rate > c.lo_rate),
        "mixed curve must retain a non-cliff rising_ramp holdout check, got {mixed_sel:?}"
    );
}

#[test]
fn host_ab_curve_consistency_handles_differing_adaptive_knot_lists() {
    const MIB: u64 = 1 << 20;
    let spec = seismic_runtime::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
    let width = spec.capabilities().subgroup.fixed_width_or_scalar();
    let make_physics = |knots: &[(u64, f64)]| {
        let obs: Vec<ReadObservation> = knots
            .iter()
            .map(|&(bytes, rate)| {
                ReadObservation::new(
                    PrimedGridRead {
                        bytes,
                        grid_ctas: 1,
                        block_threads: width,
                        subgroup_width: width,
                    },
                    [rate; 5],
                )
                .unwrap()
            })
            .collect();
        spec.calibrate_with_launch(
            false,
            false,
            obs,
            Ok(seismic_operand::LaunchRate::differential(
                SampledRate::single(1000.0).unwrap(),
            )
            .unwrap()),
            |_| SampledRate::single(100.0),
        )
        .unwrap()
    };
    // Opening A inserted `60 MiB`, opening B inserted `60 MiB` + `63 MiB` on
    // the same underlying flat/smooth response -> common-footprint drift is ~0%.
    let phys_a = make_physics(&[
        (96 * MIB, 400.0),
        (72 * MIB, 400.0),
        (60 * MIB, 400.0),
        (48 * MIB, 400.0),
    ]);
    let phys_b = make_physics(&[
        (96 * MIB, 402.0),
        (72 * MIB, 402.0),
        (63 * MIB, 402.0),
        (60 * MIB, 402.0),
        (48 * MIB, 402.0),
    ]);
    assert_ne!(
        phys_a.memory().curve().observations().len(),
        phys_b.memory().curve().observations().len()
    );
    let (n, med, max) =
        evaluate_ab_curve_consistency(phys_a.memory().curve(), phys_b.memory().curve()).unwrap();
    assert!(n >= 5);
    assert!(med < 0.01 && max < 0.01, "med={med}, max={max}");
}

#[test]
fn host_drift_gate_report_fails_closed_on_every_independent_gate() {
    let mib = 1024 * 1024u64;
    let cliff_at = |lo_mib: u64, hi_mib: u64| UnresolvedCliff {
        lo_bytes: lo_mib * mib,
        hi_bytes: hi_mib * mib,
        lo_rate_gb_s: 1338.0,
        hi_rate_gb_s: 377.0,
        max_pred_err: 0.45,
        replicate_noise: 0.01,
    };
    let baseline = || DriftGateReport {
        is_gpu: true,
        fma_drift_pct: 1.5,
        launch_origin_eq: true,
        launch_drift_pct: 4.0,
        load_store_drift_pct: 2.0,
        curve_ab_median_drift_pct: 1.5,
        curve_ab_max_drift_pct: 3.0,
        unresolved_cliffs_a: Vec::new(),
        unresolved_cliffs_b: Vec::new(),
        evaluated_footprints_in_unresolved_cliff: Vec::new(),
        holdout_midpoint_selection_error: None,
        marginal_common: 10,
        marginal_resolved: 9,
        marginal_unresolved_a: 1,
        marginal_unresolved_b: 1,
        marginal_invalid_drifts: 0,
        marginal_median_drift_pct: 3.0,
        marginal_max_drift_pct: 8.0,
        gpu_issue: vec![
            ServiceDriftCheck {
                name: "GpuGroup",
                drift_pct: 1.0,
                dispatch_parity: true,
            },
            ServiceDriftCheck {
                name: "GpuFmaStep",
                drift_pct: 1.0,
                dispatch_parity: true,
            },
            ServiceDriftCheck {
                name: "GpuFmaWave",
                drift_pct: 1.0,
                dispatch_parity: true,
            },
        ],
        missing_services: Vec::new(),
        scalar_count: 19,
        scalar_median_drift_pct: 2.0,
        scalar_max_drift_pct: 6.0,
        scalar_dispatch_mismatches: 0,
        matrix_count: 12,
        matrix_median_drift_pct: 2.0,
        matrix_max_drift_pct: 5.0,
        matrix_dispatch_mismatches: 0,
    };
    assert!(baseline().check().is_ok());

    // Positive control: same count with matching overlapping byte intervals
    // (and zero evaluated footprints inside the cliff) passes interval parity.
    let mut matched_cliff = baseline();
    matched_cliff.unresolved_cliffs_a.push(cliff_at(48, 72));
    matched_cliff.unresolved_cliffs_b.push(cliff_at(56, 68));
    assert!(
        matched_cliff.check().is_ok(),
        "overlapping unresolved cliff intervals with no evaluated footprint inside must pass parity"
    );

    // Derive a real `unresolved_cliff_at` hit from synthetic descending observations.
    let cliff_obs = vec![
        ReadObservation::cpu(72 * mib, 1, [377.0; 5]).unwrap(),
        ReadObservation::cpu(48 * mib, 1, [1338.0; 5]).unwrap(),
    ];
    let hit_cliff = unresolved_cliff_at(&cliff_obs, 60 * mib)
        .expect("60 MiB must fall strictly inside the unresolved [48, 72] MiB cliff");
    assert_eq!(unresolved_cliff_at(&cliff_obs, 48 * mib), None);
    assert_eq!(unresolved_cliff_at(&cliff_obs, 72 * mib), None);

    let cases: Vec<(&str, Box<dyn FnOnce(&mut DriftGateReport)>)> = vec![
        ("fma_drift", Box::new(|r| r.fma_drift_pct = 10.5)),
        ("launch_origin_eq", Box::new(|r| r.launch_origin_eq = false)),
        ("launch_drift", Box::new(|r| r.launch_drift_pct = 40.0)),
        ("load_store_drift", Box::new(|r| r.load_store_drift_pct = 25.0)),
        ("missing_service", Box::new(|r| r.missing_services.push("GpuGroup"))),
        (
            "missing_gpu_issue_entry",
            Box::new(|r| r.gpu_issue.retain(|s| s.name != "GpuFmaStep")),
        ),
        (
            "high_gpu_group_drift",
            Box::new(|r| r.gpu_issue[0].drift_pct = 25.0),
        ),
        (
            "high_gpu_fma_step_drift",
            Box::new(|r| r.gpu_issue[1].drift_pct = 25.0),
        ),
        (
            "high_gpu_fma_wave_drift",
            Box::new(|r| r.gpu_issue[2].drift_pct = 25.0),
        ),
        (
            "gpu_issue_dispatch_mismatch",
            Box::new(|r| r.gpu_issue[1].dispatch_parity = false),
        ),
        (
            "curve_ab_median_drift",
            Box::new(|r| r.curve_ab_median_drift_pct = 12.0),
        ),
        (
            "unresolved_cliffs_count_mismatch",
            Box::new(move |r| r.unresolved_cliffs_b.push(cliff_at(48, 72))),
        ),
        (
            "unresolved_cliffs_same_count_disjoint_intervals",
            Box::new(move |r| {
                r.unresolved_cliffs_a.push(cliff_at(16, 24));
                r.unresolved_cliffs_b.push(cliff_at(48, 72));
            }),
        ),
        (
            "unresolved_cliffs_excess",
            Box::new(move |r| {
                let three = vec![cliff_at(8, 12), cliff_at(24, 36), cliff_at(48, 72)];
                r.unresolved_cliffs_a = three.clone();
                r.unresolved_cliffs_b = three;
            }),
        ),
        (
            "evaluated_footprint_in_unresolved_cliff",
            Box::new(move |r| {
                r.evaluated_footprints_in_unresolved_cliff
                    .push((60 * mib, hit_cliff));
            }),
        ),
        (
            "holdout_midpoint_selection_error",
            Box::new(|r| {
                r.holdout_midpoint_selection_error =
                    Some("no aligned interior midpoint between calibrated knots".into());
            }),
        ),
        (
            "scalar_median_drift",
            Box::new(|r| r.scalar_median_drift_pct = 16.0),
        ),
        (
            "scalar_max_drift",
            Box::new(|r| r.scalar_max_drift_pct = 40.0),
        ),
        (
            "scalar_dispatch_mismatch",
            Box::new(|r| r.scalar_dispatch_mismatches = 1),
        ),
        (
            "matrix_median_drift",
            Box::new(|r| r.matrix_median_drift_pct = 16.0),
        ),
        (
            "matrix_max_drift",
            Box::new(|r| r.matrix_max_drift_pct = 30.0),
        ),
        (
            "matrix_dispatch_mismatch",
            Box::new(|r| r.matrix_dispatch_mismatches = 1),
        ),
        (
            "marginal_median_drift",
            Box::new(|r| r.marginal_median_drift_pct = 30.0),
        ),
        (
            "marginal_invalid_drift",
            Box::new(|r| r.marginal_invalid_drifts = 1),
        ),
        (
            "marginal_common_zero_on_gpu",
            Box::new(|r| {
                r.marginal_common = 0;
                r.marginal_resolved = 0;
            }),
        ),
        (
            "marginal_resolved_ratio_too_low_on_gpu",
            Box::new(|r| {
                r.marginal_common = 10;
                r.marginal_resolved = 1;
            }),
        ),
        (
            "all_marginals_unresolved_on_gpu",
            Box::new(|r| r.marginal_resolved = 0),
        ),
    ];
    for (label, mutate) in cases {
        let mut mutated = baseline();
        mutate(&mut mutated);
        let errs = mutated
            .check()
            .expect_err(&format!("gate `{label}` must fail closed"));
        assert!(!errs.is_empty(), "gate `{label}` produced empty errors");
    }
}

#[test]
fn host_production_stream_checksum_oracles_match_direct_reference() {
    for (vectors, lanes, threads) in [(64usize, 32u64, 8u32), (823, 123, 41)] {
        let mut words = vec![0u32; vectors * 4];
        fill_non_cancelling_stream_words(&mut words, STREAM_SEED);
        let mut expected = vec![0u32; lanes as usize];
        for i in 0..vectors {
            let start = 4 * i;
            for word in &words[start..start + 4] {
                expected[i % lanes as usize] = expected[i % lanes as usize].wrapping_add(*word);
            }
        }
        let oracle = production_stream_read_output((vectors * 16) as u64, lanes, threads, 1);
        let ref_bytes: Vec<u8> = expected.into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(oracle, ref_bytes);

        let direct_sum: u32 = words.iter().copied().fold(0u32, u32::wrapping_add);
        assert_eq!(stream_prefix_checksum((vectors * 4) as u64), direct_sum);
    }
}

#[test]
fn host_readonly_restore_guard_detects_mutations_and_blocks_writes() {
    let tmp = TempDirGuard::create("seismic_readonly_guard_unit");
    let nested = tmp
        .path()
        .join("seismic")
        .join("programs")
        .join("artifacts")
        .join("probes");
    fs::create_dir_all(&nested).unwrap();
    let artifact = nested.join("deadbeef");
    fs::write(&artifact, b"calibration-bytes-v27").unwrap();

    let before = snapshot_tree_digests(tmp.path()).unwrap();
    assert_eq!(before.len(), 1);

    // Lock read-only, read bytes cleanly, and verify payload + inode unchanged.
    set_tree_readonly(tmp.path()).unwrap();
    assert_eq!(fs::read(&artifact).unwrap(), b"calibration-bytes-v27");
    verify_tree_unchanged(tmp.path(), &before).unwrap();

    // On non-root Unix, creating a new file in the read-only directory must fail.
    #[cfg(unix)]
    if unsafe { libc::geteuid() } != 0 {
        let write_attempt = fs::write(nested.join("intruder"), b"nope");
        assert!(
            write_attempt.is_err(),
            "write into read-only probe directory must be rejected by OS"
        );
    }

    // Unlock and prove `verify_tree_unchanged` catches content mutation and file creation.
    set_tree_writable(tmp.path()).unwrap();
    fs::write(&artifact, b"mutated-bytes-v27").unwrap();
    assert!(verify_tree_unchanged(tmp.path(), &before).is_err());

    fs::write(&artifact, b"calibration-bytes-v27").unwrap();
    fs::write(nested.join("extra"), b"new-file").unwrap();
    assert!(verify_tree_unchanged(tmp.path(), &before).is_err());
}

#[test]
fn host_selector_env_roundtrip_preserves_physical_identity() {
    for selector in [
        ExecutorSelector::HostCpu,
        ExecutorSelector::Metal {
            registry_id: 0x1000_0000_ABCD_EF01,
        },
        ExecutorSelector::Cuda {
            uuid: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01],
        },
        ExecutorSelector::Vulkan {
            uuid: [0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF],
        },
    ] {
        let encoded = encode_selector_env(&selector);
        let decoded = decode_selector_env(&encoded);
        assert_eq!(decoded, selector);
    }
}

#[test]
fn host_split_k_mechanism_accounting_tracks_generated_excluded_and_unexcluded() {
    // 6 ordinals: S=1, S=2, S=4, S=8, S=16, S=32
    let splits = [1u32, 2, 4, 8, 16, 32];
    let exclusions = FormationExclusions {
        ceiling_us: 10.0,
        spans: vec![SpanExclusion {
            domain: FormationDomain {
                nodes: vec![0],
                elided: Vec::new(),
                alternatives: vec![3..6], // S=8, S=16, S=32 excluded by BnB
            },
            lower_us: 12.5,
        }],
    };
    let acc = account_split_k_mechanism(&splits, Some(&exclusions)).unwrap();
    assert_eq!(acc.generated_total, 6);
    assert_eq!(acc.generated_split_k_count, 5);
    assert_eq!(acc.bnb_excluded_spans, 1);
    assert_eq!(acc.bnb_excluded_total, 3);
    assert_eq!(acc.bnb_excluded_split_k_count, 3);
    assert_eq!(acc.unexcluded_total, 3);
    assert_eq!(acc.unexcluded_split_k_count, 2);
    assert_eq!(acc.ceiling_us, Some(10.0));
    assert_eq!(acc.min_excluded_lower_us, Some(12.5));
    assert_eq!(
        acc.bnb_excluded_by_s,
        BTreeMap::from([(8, 1), (16, 1), (32, 1)])
    );
    assert_eq!(acc.unexcluded_by_s, BTreeMap::from([(1, 1), (2, 1), (4, 1)]));

    // Out-of-bounds exclusion ordinal range fails closed.
    let bad = FormationExclusions {
        ceiling_us: 10.0,
        spans: vec![SpanExclusion {
            domain: FormationDomain {
                nodes: vec![0],
                elided: Vec::new(),
                alternatives: vec![4..9],
            },
            lower_us: 15.0,
        }],
    };
    assert!(account_split_k_mechanism(&splits, Some(&bad)).is_err());
}

#[test]
fn host_dense_output_kernel_parses_and_checks() {
    let ff_mod =
        parse_module(FEED_FORWARD_SOURCE).expect("parse feed_forward.seismic");
    let ff_checked =
        check_module(FEED_FORWARD_SOURCE, &ff_mod).expect("typecheck feed_forward.seismic");
    assert!(
        ff_checked.entries().contains_key("dense_output"),
        "dense_output entry must exist"
    );
}

#[test]
fn host_calibration_origin_capture_records_profile_and_services_origins() {
    #[derive(Debug)]
    enum SyntheticOrigin {
        Measured,
        Restored,
    }

    let ((), events) = capture_calibration_origins(|| {
        tracing::debug!("unrelated debug event");
        tracing::debug!(
            profile = ?SyntheticOrigin::Measured,
            services = ?SyntheticOrigin::Measured,
            profile_id = "svc_key_fresh",
            "device calibration"
        );
        tracing::debug!(
            profile = ?SyntheticOrigin::Restored,
            services = ?SyntheticOrigin::Measured,
            profile_id = "svc_key_deadbeef",
            "device calibration"
        );
    });
    assert_eq!(events.len(), 2);
    let fresh = require_single_calibration_origin("host fresh synthetic", vec![events[0].clone()]);
    assert_eq!(fresh.profile_origin, "Measured");
    assert_eq!(fresh.services_origin, "Measured");
    assert_eq!(fresh.service_key, "svc_key_fresh");
    let receipt =
        require_single_calibration_origin("host service-absent synthetic", vec![events[1].clone()]);
    assert_eq!(receipt.profile_origin, "Restored");
    assert_eq!(receipt.services_origin, "Measured");
    assert_eq!(receipt.service_key, "svc_key_deadbeef");
}

#[test]
fn host_copy_tree_omitting_relative_omits_only_service_artifact() {
    let guard = TempDirGuard::create("seismic_omit_service_unit");
    let src = guard.path().join("src");
    let dst = guard.path().join("dst");
    let probes_rel = PathBuf::from("seismic")
        .join("programs")
        .join("artifacts")
        .join("probes");
    let primary_rel = probes_rel.join("primary_key_aaa");
    let service_rel = probes_rel.join("service_key_bbb");
    fs::create_dir_all(src.join(&probes_rel)).unwrap();
    fs::write(src.join(&primary_rel), b"primary-profile-bytes").unwrap();
    fs::write(src.join(&service_rel), b"service-physics-bytes").unwrap();

    let omitted = copy_tree_omitting_relative(&src, &dst, &service_rel).unwrap();
    assert_eq!(omitted, 1);
    assert_eq!(fs::read(dst.join(&primary_rel)).unwrap(), b"primary-profile-bytes");
    assert!(!dst.join(&service_rel).exists());

    // Omitting a non-existent path returns 0 so callers fail closed.
    let dst2 = guard.path().join("dst2");
    let omitted_missing =
        copy_tree_omitting_relative(&src, &dst2, &probes_rel.join("missing")).unwrap();
    assert_eq!(omitted_missing, 0);
}
