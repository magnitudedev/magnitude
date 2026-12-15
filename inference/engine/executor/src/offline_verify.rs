//! Cold-profile verification and replay for the production target step.
//!
//! The serving constructor owns graph formation, precision, code identity and
//! compilation. Verification binds CPU-backed storage to that same plan and
//! inspects cold and rebound arguments, resource limits and emitted instructions
//! without opening the target driver.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use magnitude_artifacts::{
    ArtifactIdentity, ComponentFile, ComponentManifest, PackageHeaders, PackageIdentity,
    PackageManifest,
};
use magnitude_batching::Demand;
use magnitude_family_contracts::{
    Decoder, ModelDefinition, ProgressivePlane, SublayerIndex, WeightKind, WeightRole, WeightScope,
};
use magnitude_family_registry::FAMILIES;
use magnitude_state::{BankCapacity, KvCodec, StateStore};
use seismic::kernel::{BindingGenerations, FormedRegionCompileCache, StepNodeAction};
use seismic::replay::{
    build_composed_replay_bundle, sha256_hex, EmittedShaderPayload, ReplayBundleV1,
    ReplayWeightMetaV1 as WeightTensorRefMeta,
};
#[cfg(test)]
use seismic::replay::{
    build_replay_buffers_from_verified, BufferRole, ReplayBackend,
    ReplayCpuReferenceV1, ReplayLaunchV1, ReplayWarmRebindOffsetV1,
    REPLAY_BUNDLE_SCHEMA_VERSION_V1,
};
use seismic::{BackendName, Charges, Device, Devices, Element, PrecisionContract, Tensor};
use seismic::device;
use seismic::{DeviceId, DeviceSpec};
use seismic::kernel::{ComposedStepGraph, StepNodeId};
use seismic::inspection::Launch;
use seismic::step::ComposedSearchContext;
use seismic::step::assessment::{
    InspectionTarget, backend_of_device_spec, estimated_weight_floor, DeviceFloorReport,
    verify_bind_and_launch_limits_offline,
};
#[cfg(test)]
use seismic::step::assessment::VerifiedOfflineBufferSlot;
use serde::{Deserialize, Serialize};

use crate::programs::decoder::bind::{
    BoundStepTemplate, DomainTablePack, HistoryDomainsView, RecurrentBankStep, RecurrentUploadView,
    RowDispatchMode, StepOutputBuffers, StepPlanKey, StepScratchBuffers, StepUploadView,
    TokenInputView,
};
use crate::programs::decoder::builder::{supports_target_plan, IDENTITY_SHAPING};
use crate::programs::decoder::state::{
    BlockWeightIndex, EmbeddingTable, KvPlaneIndex, OutputWeights, RotaryBuffers,
    StateBackingIdentity, StateBindings, TargetWeights, WeightBinding, WEIGHT_ALLOC_ID_BASE,
};
use crate::programs::decoder::{
    CompiledPlanKey, FormedTargetStep, FusedStepPlan, RowClass, StepSource, StepStateSource,
    TargetStepSource,
};
use crate::{
    resident_layout, ComponentSelection, ExecutionPath, ModelLoadPlan, PlannedMethod, ReadoutHead,
    ResourceCapacity, ResourceLimits, ResourcePlanner, TargetProgramPlan, TensorOperations,
};

/// Standard service limits used to derive real catalog `ModelLoadPlan`s.
const OFFLINE_LIMITS: ResourceLimits = ResourceLimits {
    max_launch_rows: 512,
    max_prefill_rows: 512,
    max_launch_slots: 8,
    max_selected_rows: 8,
    max_drafting_slots: 8,
    exported_logits_rows: 0,
    max_images_per_request: 1,
    max_image_cells: 0,
    lookahead: true,
    chain_capacity: std::num::NonZeroUsize::MIN,
    conversations: std::num::NonZeroUsize::MIN,
};

/// Pinned real catalog models covering all major architecture classes.
const PINNED_MODELS: &[(&str, &str)] = &[
    ("lfm3-1.7b:gguf:q8", "short-conv"),
    ("gemma-4-12b-it-qat:gguf:q4", "dense"),
    ("qwen3.5-4b:gguf:q8", "gated-delta"),
    ("qwen3.6-35b-a3b:gguf:q4", "moe"),
    ("nemotron-3.5-lightning-30b-a3b:gguf:q4", "state-space"),
];

/// Cold backend target specification for offline verification.
#[derive(Clone, Debug)]
pub struct OfflineBackendTarget {
    pub name: String,
    pub backend: BackendName,
    pub device_spec: DeviceSpec,
    /// Optional restored [`seismic::DevicePhysics`] from a calibrated profile.
    pub device_physics: Option<Arc<seismic::DevicePhysics>>,
}

impl OfflineBackendTarget {
    /// Deterministic SHA-256 hex digest of target legality properties and any
    /// attached calibration observations, allowing `--diff` to separate input
    /// profile changes from compiler decision changes.
    pub fn profile_digest(&self) -> String {
        let mut bytes = self.device_spec.legality_digest_bytes();
        match &self.device_physics {
            Some(physics) => {
                bytes.push(1);
                let obs = serde_json::to_vec(&physics.observations())
                    .expect("CalibrationRecord serializes deterministically");
                bytes.extend_from_slice(&obs);
            }
            None => bytes.push(0),
        }
        sha256_hex(&bytes)
    }
}

/// Real catalog model loaded from embedded headers.
pub struct OfflineModelSpec {
    pub name: String,
    pub family: String,
    pub definition: ModelDefinition,
    pub manifest: PackageManifest,
}

/// Configuration for [`run`].
pub struct OfflineVerifyConfig {
    pub targets: Vec<OfflineBackendTarget>,
    pub model_filters: Vec<String>,
    pub write_failure_case_dir: Option<PathBuf>,
    /// Optional empirical timing for a single model on a single target.
    pub measured_step_ms: Option<(f64, f64)>,
    /// When true, fail if the local backend compiler/validator for any target
    /// is unavailable; when false, validate every target whose toolchain is
    /// available locally.
    pub require_toolchain: bool,
}

/// Stage-level wall-clock timings in milliseconds.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OfflineStageTimingsMs {
    pub plan_ms: u64,
    pub composed_partition_form_ms: u64,
    pub composed_bind_isa_ms: u64,
    pub total_ms: u64,
}

/// One recorded planning, binding or emission failure.
#[derive(Clone, Debug, Serialize)]
pub struct OfflineFailure {
    pub consumer: String,
    pub model: String,
    pub backend: String,
    pub origin: String,
    pub range: String,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub case_path: Option<String>,
}

/// Semantic summary of one composed scenario within a `(model, backend)` cell.
/// Keyed by scenario name and semantic entry families (never transient launch
/// ordinals, which shift whenever fusion changes launch cardinality).
#[derive(Clone, Debug, Default, Serialize)]
pub struct ScenarioSummary {
    pub scenario: String,
    pub passed: bool,
    pub regions: usize,
    pub launches: usize,
    pub mma_emitted_gemm: usize,
    pub mma_emitted_fa2: usize,
    /// Hex digest of the semantic step graph (`GraphCompatDigest`), invariant
    /// to buffer addresses and transient launch numbering.
    pub plan_digest: String,
    /// Launch counts grouped by semantic kernel entry family name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub entry_families: BTreeMap<String, usize>,
}

/// M3 whole-step semantic floor summary derived from a calibrated step's
/// compulsory external weights and scheduled step FLOPs against the target's
/// observed hardware peak envelope.
#[derive(Clone, Debug, Serialize)]
pub struct OfflineStepFloorSummary {
    pub scenario: String,
    pub step_floor_ms: f64,
    pub dominant_axis: String,
    pub scope: String,
    pub compulsory_external_read_bytes: u64,
    pub compulsory_matrix_flops: u64,
    pub compulsory_vector_flops: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_step_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_floor_fraction: Option<f64>,
    pub step_floor_falsified: bool,
}

/// One `(model × backend)` summary row in the fleet verification matrix.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ModelBackendCell {
    pub model: String,
    pub family: String,
    pub backend: String,
    /// Digest of `DeviceSpec` legality bytes + optional calibrated `DevicePhysics`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub profile_digest: String,
    pub calibrated: bool,
    pub composed_supported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub composed_unsupported_reason: Option<String>,
    pub readout_head: String,
    pub decode_select_mode: String,
    pub composed_scenarios: usize,
    pub composed_regions: usize,
    pub composed_launches: usize,
    pub composed_passed: usize,
    pub composed_failed: usize,
    pub mma_checked: usize,
    pub mma_failed: usize,
    pub mma_origins_checked: usize,
    pub mma_origins_failed: usize,
    pub mma_candidate_gemm: usize,
    pub mma_emitted_gemm: usize,
    pub mma_exact_gemm: usize,
    pub mma_candidate_fa2: usize,
    pub mma_emitted_fa2: usize,
    /// Semantic per-scenario summaries (for ordinal-free whole-model diffing).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenarios: Vec<ScenarioSummary>,
    /// Empirical traffic estimate for this model and target.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub floor: Option<DeviceFloorReport>,
    /// M3 whole-step semantic floor alongside the weight-only estimate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_floor: Option<OfflineStepFloorSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_failure: Option<String>,
}

/// Host RSS / physical footprint breakdown across offline verification stages.
/// Separates CPU test-fixture bindings from planner/compiler increment and
/// lifetime process peak so regressions are attributed honestly.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct OfflineRssReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bindings_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_after_form_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub process_peak_bytes: Option<u64>,
}

impl OfflineRssReport {
    fn is_empty(&self) -> bool {
        self.baseline_bytes.is_none()
            && self.bindings_bytes.is_none()
            && self.peak_after_form_bytes.is_none()
            && self.process_peak_bytes.is_none()
    }

    fn format_line(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let mb = |b: Option<u64>| match b {
            Some(bytes) => format!("{:.1}", bytes as f64 / (1024.0 * 1024.0)),
            None => "-".to_owned(),
        };
        let delta = match (self.peak_after_form_bytes, self.bindings_bytes) {
            (Some(peak), Some(bind)) => {
                format!("{:.1}", (peak as f64 - bind as f64) / (1024.0 * 1024.0))
            }
            _ => "-".to_owned(),
        };
        Some(format!(
            "RSS (MB): baseline={} bindings={} peak_after_form={} planner_delta={} process_peak={}\n",
            mb(self.baseline_bytes),
            mb(self.bindings_bytes),
            mb(self.peak_after_form_bytes),
            delta,
            mb(self.process_peak_bytes),
        ))
    }
}

/// Complete structured report produced by [`run`].
#[derive(Clone, Debug, Serialize)]
pub struct OfflineVerifyReport {
    pub timings: OfflineStageTimingsMs,
    #[serde(skip_serializing_if = "OfflineRssReport::is_empty")]
    pub rss: OfflineRssReport,
    pub total_composed_regions: usize,
    pub total_composed_nodes_expected: usize,
    pub total_composed_nodes_checked: usize,
    pub cells: Vec<ModelBackendCell>,
    pub failures: Vec<OfflineFailure>,
}

impl ModelBackendCell {
    fn has_zero_mma_winners(&self) -> bool {
        (self.mma_candidate_gemm > 0 && self.mma_emitted_gemm == 0)
            || (self.mma_candidate_fa2 > 0 && self.mma_emitted_fa2 == 0)
    }
}

impl OfflineVerifyReport {
    pub fn is_ok(&self) -> bool {
        self.failures.is_empty()
            && self.total_composed_nodes_expected == self.total_composed_nodes_checked
            && self
                .cells
                .iter()
                .all(|c| c.composed_supported && !c.has_zero_mma_winners())
    }

    /// Render a concise per-model × per-backend pass/fail matrix and failure list.
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Offline Production Fleet Verify ({} ms: plan {} ms, composed_form {} ms, composed_bind_isa {} ms)\n",
            self.timings.total_ms,
            self.timings.plan_ms,
            self.timings.composed_partition_form_ms,
            self.timings.composed_bind_isa_ms,
        ));
        if let Some(rss_line) = self.rss.format_line() {
            out.push_str(&rss_line);
        }
        let unsupported_count = self.cells.iter().filter(|c| !c.composed_supported).count();
        let full_passed_count = self
            .cells
            .iter()
            .filter(|c| {
                c.composed_supported
                    && c.composed_failed == 0
                    && c.mma_failed == 0
                    && c.mma_origins_failed == 0
            })
            .count();
        out.push_str(&format!(
            "Composed: {} regions, {}/{} nodes checked (diff={}, cold+warm rebind + overlay); full PASS: {}/{}, unsupported: {}\n\n",
            self.total_composed_regions,
            self.total_composed_nodes_checked,
            self.total_composed_nodes_expected,
            self.total_composed_nodes_expected.abs_diff(self.total_composed_nodes_checked),
            full_passed_count,
            self.cells.len(),
            unsupported_count,
        ));
        out.push_str(&format!(
            "{:<30} {:<18} {:<12} {:<24} {:<10} {:<26} {:<30} {}\n",
            "MODEL",
            "BACKEND",
            "COMPOSED",
            "READOUT/M1_MODE",
            "MMA",
            "MMA_CAND (G|F)",
            "FLOOR (L | U/L)",
            "STATUS"
        ));
        out.push_str(&"-".repeat(180));
        out.push('\n');
        for cell in &self.cells {
            let composed_col = if !cell.composed_supported {
                "unsupported".to_owned()
            } else {
                format!("{}/{}", cell.composed_passed, cell.composed_scenarios)
            };
            let readout_col = format!("{}/{}", cell.readout_head, cell.decode_select_mode);
            let has_candidates = cell.mma_candidate_gemm > 0 || cell.mma_candidate_fa2 > 0;
            let mma_col = if cell.mma_checked == 0 && cell.mma_origins_failed == 0 {
                if has_candidates {
                    "0/0!".to_owned()
                } else {
                    "-".to_owned()
                }
            } else if cell.mma_origins_failed == 0 {
                format!(
                    "{}/{}",
                    cell.mma_checked - cell.mma_failed,
                    cell.mma_checked
                )
            } else {
                format!(
                    "{}/{} ({}orig!)",
                    cell.mma_checked - cell.mma_failed,
                    cell.mma_checked,
                    cell.mma_origins_failed
                )
            };
            let mma_cand_col = if !has_candidates && cell.mma_exact_gemm == 0 {
                "-".to_owned()
            } else {
                let g_bang = if cell.mma_candidate_gemm > 0 && cell.mma_emitted_gemm == 0 {
                    "!"
                } else {
                    ""
                };
                let f_bang = if cell.mma_candidate_fa2 > 0 && cell.mma_emitted_fa2 == 0 {
                    "!"
                } else {
                    ""
                };
                if cell.mma_exact_gemm > 0 {
                    format!(
                        "G:{}/{}{g_bang} F:{}/{}{f_bang} E:{}",
                        cell.mma_emitted_gemm,
                        cell.mma_candidate_gemm,
                        cell.mma_emitted_fa2,
                        cell.mma_candidate_fa2,
                        cell.mma_exact_gemm,
                    )
                } else {
                    format!(
                        "G:{}/{}{g_bang} F:{}/{}{f_bang}",
                        cell.mma_emitted_gemm,
                        cell.mma_candidate_gemm,
                        cell.mma_emitted_fa2,
                        cell.mma_candidate_fa2,
                    )
                }
            };
            let status = if cell.composed_failed == 0
                && cell.mma_failed == 0
                && cell.mma_origins_failed == 0
                && !cell.has_zero_mma_winners()
            {
                if !cell.composed_supported {
                    format!(
                        "UNSUPPORTED ({})",
                        cell.composed_unsupported_reason
                            .as_deref()
                            .unwrap_or("unknown")
                    )
                } else {
                    "PASS".to_owned()
                }
            } else {
                format!(
                    "FAIL ({})",
                    cell.first_failure.as_deref().unwrap_or("unknown")
                )
            };
            let mut floor_col = cell
                .floor
                .as_ref()
                .map(DeviceFloorReport::format_compact)
                .unwrap_or_else(|| "-".to_owned());
            if let Some(sf) = &cell.step_floor {
                if let Some(frac) = sf.step_floor_fraction {
                    let tag = if sf.step_floor_falsified { "!" } else { "" };
                    floor_col.push_str(&format!(
                        " [L_step={:.3}ms/{} L/U={:.2}x{tag}]",
                        sf.step_floor_ms, sf.dominant_axis, frac
                    ));
                } else {
                    floor_col.push_str(&format!(
                        " [L_step={:.3}ms/{}]",
                        sf.step_floor_ms, sf.dominant_axis
                    ));
                }
            }
            out.push_str(&format!(
                "{:<30} {:<18} {:<12} {:<24} {:<10} {:<26} {:<30} {}\n",
                cell.model,
                cell.backend,
                composed_col,
                readout_col,
                mma_col,
                mma_cand_col,
                floor_col,
                status
            ));
        }
        let empty_mma_winners: Vec<&ModelBackendCell> = self
            .cells
            .iter()
            .filter(|c| {
                (c.mma_candidate_gemm > 0 && c.mma_emitted_gemm == 0)
                    || (c.mma_candidate_fa2 > 0 && c.mma_emitted_fa2 == 0)
            })
            .collect();
        if !empty_mma_winners.is_empty() {
            out.push_str(&format!(
                "\nZero MMA winners on prefill MMA candidates ({} cells):\n",
                empty_mma_winners.len()
            ));
            for (idx, cell) in empty_mma_winners.iter().enumerate() {
                out.push_str(&format!(
                    "  [{}] [{} | {}] GEMM MMA {}/{} (exact={}), FA2 MMA {}/{}\n",
                    idx + 1,
                    cell.model,
                    cell.backend,
                    cell.mma_emitted_gemm,
                    cell.mma_candidate_gemm,
                    cell.mma_exact_gemm,
                    cell.mma_emitted_fa2,
                    cell.mma_candidate_fa2,
                ));
            }
        }
        let unsupported: Vec<&ModelBackendCell> = self
            .cells
            .iter()
            .filter(|c| !c.composed_supported)
            .collect();
        if !unsupported.is_empty() {
            out.push_str(&format!(
                "\nExcluded from full served verification (UNSUPPORTED, {} cells):\n",
                unsupported.len()
            ));
            for (idx, cell) in unsupported.iter().enumerate() {
                out.push_str(&format!(
                    "  [{}] [{} | {}] excluded: {}\n",
                    idx + 1,
                    cell.model,
                    cell.backend,
                    cell.composed_unsupported_reason
                        .as_deref()
                        .unwrap_or("unknown"),
                ));
            }
        }
        if !self.failures.is_empty() {
            out.push_str(&format!("\nFailures ({}):\n", self.failures.len()));
            for (idx, f) in self.failures.iter().enumerate() {
                out.push_str(&format!(
                    "  [{}] [{} | {} | {}] origin={} range={}\n      reason: {}\n",
                    idx + 1,
                    f.consumer,
                    f.model,
                    f.backend,
                    f.origin,
                    f.range,
                    f.reason,
                ));
                if let Some(ref blocker) = f.blocked_by {
                    out.push_str(&format!("      blocked_by: {blocker}\n"));
                }
                if let Some(ref path) = f.case_path {
                    out.push_str(&format!(
                        "      replay: cargo run -p magnitude-executor --bin magnitude-inspect -- replay {path}\n"
                    ));
                }
            }
        }
        out
    }
}

/// Semantic per-scenario delta within one `(model, backend)` cell.
#[derive(Clone, Debug, Serialize)]
pub struct ScenarioDiff {
    pub scenario: String,
    pub status: String,
    pub passed_before: Option<bool>,
    pub passed_after: Option<bool>,
    pub launches_before: Option<usize>,
    pub launches_after: Option<usize>,
    pub mma_emitted_gemm_before: Option<usize>,
    pub mma_emitted_gemm_after: Option<usize>,
    pub mma_emitted_fa2_before: Option<usize>,
    pub mma_emitted_fa2_after: Option<usize>,
    pub plan_digest_changed: bool,
    /// Semantic entry-family launch count deltas (`entry_name -> (before, after)`).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub entry_family_deltas: BTreeMap<String, (usize, usize)>,
}

/// Per-`(model, backend)` diff between a baseline (`before`) and current (`after`)
/// [`OfflineVerifyReport`] JSON.
#[derive(Clone, Debug, Serialize)]
pub struct CellDiff {
    pub model: String,
    pub backend: String,
    pub status: String,
    pub input_profile_changed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_digest_before: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_digest_after: Option<String>,
    pub composed_passed_before: Option<usize>,
    pub composed_passed_after: Option<usize>,
    pub composed_failed_before: Option<usize>,
    pub composed_failed_after: Option<usize>,
    pub composed_launches_before: Option<usize>,
    pub composed_launches_after: Option<usize>,
    pub mma_emitted_gemm_before: Option<usize>,
    pub mma_emitted_gemm_after: Option<usize>,
    pub mma_emitted_fa2_before: Option<usize>,
    pub mma_emitted_fa2_after: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub floor_ms_before: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub floor_ms_after: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scenarios: Vec<ScenarioDiff>,
    pub failures_added: Vec<String>,
    pub failures_resolved: Vec<String>,
}

/// Whole-model verification diff computed directly from two [`OfflineVerifyReport`]
/// JSON payloads (reusing the exact report schema with zero parallel formats).
#[derive(Clone, Debug, Serialize)]
pub struct OfflineVerifyDiff {
    pub cells: Vec<CellDiff>,
    pub failures_added: Vec<OfflineFailure>,
    pub failures_resolved: Vec<String>,
}

fn extract_floor_ms(floor: Option<&serde_json::Value>) -> Option<f64> {
    let denom = floor?.get("denominator")?;
    if let Some(bound) = denom.get("ConditionalDram") {
        let ns = bound.get("lower_bound_ns").and_then(|v| v.as_f64())?;
        return Some(ns / 1e6);
    }
    if let Some(emp) = denom.get("Empirical") {
        return emp
            .get("launch_strengthened_ms")
            .and_then(|v| v.as_f64())
            .or_else(|| emp.get("unpadded_max_ms").and_then(|v| v.as_f64()));
    }
    None
}

fn hex32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn index_scenarios<'a>(
    cell: Option<&'a serde_json::Value>,
) -> BTreeMap<String, &'a serde_json::Value> {
    let mut map = BTreeMap::new();
    if let Some(arr) = cell.and_then(|c| c.get("scenarios")).and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(name) = item.get("scenario").and_then(|v| v.as_str()) {
                map.insert(name.to_owned(), item);
            }
        }
    }
    map
}

fn diff_scenarios(
    before_cell: Option<&&serde_json::Value>,
    after_cell: Option<&&serde_json::Value>,
) -> Vec<ScenarioDiff> {
    let before_map = index_scenarios(before_cell.copied());
    let after_map = index_scenarios(after_cell.copied());
    let keys: BTreeSet<String> = before_map
        .keys()
        .chain(after_map.keys())
        .cloned()
        .collect();
    let u = |v: Option<&&serde_json::Value>, field: &str| {
        v.and_then(|x| x.get(field)).and_then(|n| n.as_u64()).map(|n| n as usize)
    };
    let families = |v: Option<&&serde_json::Value>| -> BTreeMap<String, usize> {
        let mut map = BTreeMap::new();
        if let Some(obj) = v.and_then(|x| x.get("entry_families")).and_then(|f| f.as_object()) {
            for (k, count) in obj {
                if let Some(n) = count.as_u64() {
                    map.insert(k.clone(), n as usize);
                }
            }
        }
        map
    };
    let mut diffs = Vec::new();
    for scenario in keys {
        let b = before_map.get(&scenario);
        let a = after_map.get(&scenario);
        let passed_before = b.and_then(|x| x.get("passed")).and_then(|v| v.as_bool());
        let passed_after = a.and_then(|x| x.get("passed")).and_then(|v| v.as_bool());
        let launches_before = u(b, "launches");
        let launches_after = u(a, "launches");
        let mma_emitted_gemm_before = u(b, "mma_emitted_gemm");
        let mma_emitted_gemm_after = u(a, "mma_emitted_gemm");
        let mma_emitted_fa2_before = u(b, "mma_emitted_fa2");
        let mma_emitted_fa2_after = u(a, "mma_emitted_fa2");
        let digest_before = b.and_then(|x| x.get("plan_digest")).and_then(|v| v.as_str());
        let digest_after = a.and_then(|x| x.get("plan_digest")).and_then(|v| v.as_str());
        let plan_digest_changed = match (digest_before, digest_after) {
            (Some(db), Some(da)) => db != da,
            _ => false,
        };
        let bf = families(b);
        let af = families(a);
        let mut entry_family_deltas = BTreeMap::new();
        for name in bf.keys().chain(af.keys()).collect::<BTreeSet<_>>() {
            let bc = bf.get(name).copied().unwrap_or(0);
            let ac = af.get(name).copied().unwrap_or(0);
            if bc != ac {
                entry_family_deltas.insert(name.clone(), (bc, ac));
            }
        }
        let status = match (b, a) {
            (None, Some(_)) => "added",
            (Some(_), None) => "removed",
            (Some(_), Some(_)) => {
                let regressed = (passed_before == Some(true) && passed_after == Some(false))
                    || mma_emitted_gemm_after < mma_emitted_gemm_before
                    || mma_emitted_fa2_after < mma_emitted_fa2_before;
                let improved = (passed_before == Some(false) && passed_after == Some(true))
                    || mma_emitted_gemm_after > mma_emitted_gemm_before
                    || mma_emitted_fa2_after > mma_emitted_fa2_before;
                let changed = launches_before != launches_after
                    || plan_digest_changed
                    || !entry_family_deltas.is_empty();
                if regressed {
                    "regressed"
                } else if improved {
                    "improved"
                } else if changed {
                    "changed"
                } else {
                    continue;
                }
            }
            (None, None) => unreachable!(),
        };
        diffs.push(ScenarioDiff {
            scenario,
            status: status.to_owned(),
            passed_before,
            passed_after,
            launches_before,
            launches_after,
            mma_emitted_gemm_before,
            mma_emitted_gemm_after,
            mma_emitted_fa2_before,
            mma_emitted_fa2_after,
            plan_digest_changed,
            entry_family_deltas,
        });
    }
    diffs
}

fn failure_key_json(v: &serde_json::Value) -> Option<(String, String, String, String, String)> {
    Some((
        v.get("model")?.as_str()?.to_owned(),
        v.get("backend")?.as_str()?.to_owned(),
        v.get("consumer")?.as_str()?.to_owned(),
        v.get("origin")?.as_str()?.to_owned(),
        v.get("range")?.as_str()?.to_owned(),
    ))
}

fn failure_key(f: &OfflineFailure) -> (String, String, String, String, String) {
    (
        f.model.clone(),
        f.backend.clone(),
        f.consumer.clone(),
        f.origin.clone(),
        f.range.clone(),
    )
}

/// Compare a previously saved [`OfflineVerifyReport`] JSON (`before`) against
/// the current [`OfflineVerifyReport`] (`after`).
pub fn diff_reports(
    before: &serde_json::Value,
    after: &OfflineVerifyReport,
) -> Result<OfflineVerifyDiff, String> {
    let before_cells = before
        .get("cells")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "baseline JSON missing `cells` array (expected OfflineVerifyReport)".to_owned())?;
    let before_failures = before
        .get("failures")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "baseline JSON missing `failures` array (expected OfflineVerifyReport)".to_owned())?;

    let after_json = serde_json::to_value(after).map_err(|e| e.to_string())?;
    let after_cells = after_json
        .get("cells")
        .and_then(|v| v.as_array())
        .expect("OfflineVerifyReport serializes cells");

    let mut before_by_key: std::collections::BTreeMap<(String, String), &serde_json::Value> =
        std::collections::BTreeMap::new();
    for cell in before_cells {
        if let (Some(m), Some(b)) = (
            cell.get("model").and_then(|v| v.as_str()),
            cell.get("backend").and_then(|v| v.as_str()),
        ) {
            before_by_key.insert((m.to_owned(), b.to_owned()), cell);
        }
    }
    let mut after_by_key: std::collections::BTreeMap<(String, String), &serde_json::Value> =
        std::collections::BTreeMap::new();
    for cell in after_cells {
        if let (Some(m), Some(b)) = (
            cell.get("model").and_then(|v| v.as_str()),
            cell.get("backend").and_then(|v| v.as_str()),
        ) {
            after_by_key.insert((m.to_owned(), b.to_owned()), cell);
        }
    }

    let before_fail_keys: HashSet<_> = before_failures
        .iter()
        .filter_map(failure_key_json)
        .collect();
    let after_fail_keys: HashSet<_> = after.failures.iter().map(failure_key).collect();

    let failures_added: Vec<OfflineFailure> = after
        .failures
        .iter()
        .filter(|f| !before_fail_keys.contains(&failure_key(f)))
        .cloned()
        .collect();
    let failures_resolved: Vec<String> = before_failures
        .iter()
        .filter_map(|v| {
            let key = failure_key_json(v)?;
            if after_fail_keys.contains(&key) {
                return None;
            }
            let reason = v.get("reason").and_then(|r| r.as_str()).unwrap_or("");
            Some(format!(
                "[{} | {} | {}] origin={} range={} ({reason})",
                key.2, key.0, key.1, key.3, key.4
            ))
        })
        .collect();

    let all_keys: BTreeSet<(String, String)> = before_by_key
        .keys()
        .chain(after_by_key.keys())
        .cloned()
        .collect();
    let u = |cell: Option<&&serde_json::Value>, field: &str| {
        cell.and_then(|c| c.get(field)).and_then(|v| v.as_u64()).map(|n| n as usize)
    };
    let mut cells = Vec::with_capacity(all_keys.len());
    for (model, backend) in all_keys {
        let b = before_by_key.get(&(model.clone(), backend.clone()));
        let a = after_by_key.get(&(model.clone(), backend.clone()));
        let cell_added: Vec<String> = failures_added
            .iter()
            .filter(|f| f.model == model && f.backend == backend)
            .map(|f| format!("{}: {}", f.origin, f.reason))
            .collect();
        let cell_resolved: Vec<String> = before_failures
            .iter()
            .filter_map(|v| {
                let key = failure_key_json(v)?;
                if key.0 == model && key.1 == backend && !after_fail_keys.contains(&key) {
                    Some(format!("{}: {}", key.3, v.get("reason").and_then(|r| r.as_str()).unwrap_or("")))
                } else {
                    None
                }
            })
            .collect();

        let composed_passed_before = u(b, "composed_passed");
        let composed_passed_after = u(a, "composed_passed");
        let composed_failed_before = u(b, "composed_failed");
        let composed_failed_after = u(a, "composed_failed");
        let composed_launches_before = u(b, "composed_launches");
        let composed_launches_after = u(a, "composed_launches");
        let mma_emitted_gemm_before = u(b, "mma_emitted_gemm");
        let mma_emitted_gemm_after = u(a, "mma_emitted_gemm");
        let mma_emitted_fa2_before = u(b, "mma_emitted_fa2");
        let mma_emitted_fa2_after = u(a, "mma_emitted_fa2");
        let floor_ms_before = extract_floor_ms(b.and_then(|c| c.get("floor")));
        let floor_ms_after = extract_floor_ms(a.and_then(|c| c.get("floor")));
        let profile_digest_before = b
            .and_then(|c| c.get("profile_digest"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let profile_digest_after = a
            .and_then(|c| c.get("profile_digest"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let calibrated_before = b.and_then(|c| c.get("calibrated")).and_then(|v| v.as_bool());
        let calibrated_after = a.and_then(|c| c.get("calibrated")).and_then(|v| v.as_bool());
        let input_profile_changed = match (&profile_digest_before, &profile_digest_after) {
            (Some(pb), Some(pa)) => pb != pa,
            _ => calibrated_before != calibrated_after,
        };
        let scenarios = diff_scenarios(b, a);

        let status = match (b, a) {
            (None, Some(_)) => "added",
            (Some(_), None) => "removed",
            (Some(_), Some(_)) => {
                let regressed = !cell_added.is_empty()
                    || composed_failed_after > composed_failed_before
                    || mma_emitted_gemm_after < mma_emitted_gemm_before
                    || mma_emitted_fa2_after < mma_emitted_fa2_before
                    || scenarios.iter().any(|s| s.status == "regressed");
                let improved = !cell_resolved.is_empty()
                    || composed_failed_after < composed_failed_before
                    || mma_emitted_gemm_after > mma_emitted_gemm_before
                    || mma_emitted_fa2_after > mma_emitted_fa2_before
                    || scenarios.iter().any(|s| s.status == "improved");
                let changed = composed_passed_before != composed_passed_after
                    || composed_launches_before != composed_launches_after
                    || floor_ms_before != floor_ms_after
                    || input_profile_changed
                    || !scenarios.is_empty();
                if regressed {
                    "regressed"
                } else if improved {
                    "improved"
                } else if changed {
                    "changed"
                } else {
                    "unchanged"
                }
            }
            (None, None) => unreachable!(),
        };
        cells.push(CellDiff {
            model,
            backend,
            status: status.to_owned(),
            input_profile_changed,
            profile_digest_before,
            profile_digest_after,
            composed_passed_before,
            composed_passed_after,
            composed_failed_before,
            composed_failed_after,
            composed_launches_before,
            composed_launches_after,
            mma_emitted_gemm_before,
            mma_emitted_gemm_after,
            mma_emitted_fa2_before,
            mma_emitted_fa2_after,
            floor_ms_before,
            floor_ms_after,
            scenarios,
            failures_added: cell_added,
            failures_resolved: cell_resolved,
        });
    }
    Ok(OfflineVerifyDiff {
        cells,
        failures_added,
        failures_resolved,
    })
}

impl OfflineVerifyDiff {
    pub fn has_regressions(&self) -> bool {
        !self.failures_added.is_empty() || self.cells.iter().any(|c| c.status == "regressed")
    }

    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str("\nDiff vs baseline (before -> after):\n");
        let changed: Vec<&CellDiff> = self
            .cells
            .iter()
            .filter(|c| c.status != "unchanged")
            .collect();
        if changed.is_empty() && self.failures_added.is_empty() && self.failures_resolved.is_empty() {
            out.push_str("  no differences across all cells\n");
            return out;
        }
        let fmt_opt = |v: Option<usize>| v.map_or_else(|| "-".to_owned(), |n| n.to_string());
        out.push_str(&format!(
            "  {:<30} {:<18} {:<10} {:<14} {:<16} {:<16} {}\n",
            "MODEL", "BACKEND", "STATUS", "LAUNCHES", "GEMM_MMA", "FA2_MMA", "FLOOR_MS"
        ));
        for c in changed {
            let launches = format!(
                "{}->{}",
                fmt_opt(c.composed_launches_before),
                fmt_opt(c.composed_launches_after)
            );
            let gemm = format!(
                "{}->{}",
                fmt_opt(c.mma_emitted_gemm_before),
                fmt_opt(c.mma_emitted_gemm_after)
            );
            let fa2 = format!(
                "{}->{}",
                fmt_opt(c.mma_emitted_fa2_before),
                fmt_opt(c.mma_emitted_fa2_after)
            );
            let floor = match (c.floor_ms_before, c.floor_ms_after) {
                (Some(b), Some(a)) => format!("{b:.3}->{a:.3} ({:+.3})", a - b),
                (Some(b), None) => format!("{b:.3}->-"),
                (None, Some(a)) => format!("-->{a:.3}"),
                (None, None) => "-".to_owned(),
            };
            let profile_note = if c.input_profile_changed {
                " [profile changed]"
            } else {
                ""
            };
            out.push_str(&format!(
                "  {:<30} {:<18} {:<10} {:<14} {:<16} {:<16} {}{}\n",
                c.model, c.backend, c.status, launches, gemm, fa2, floor, profile_note
            ));
            for sc in &c.scenarios {
                let mut parts = Vec::new();
                if sc.launches_before != sc.launches_after {
                    parts.push(format!(
                        "launches={}->{}",
                        fmt_opt(sc.launches_before),
                        fmt_opt(sc.launches_after)
                    ));
                }
                if sc.mma_emitted_gemm_before != sc.mma_emitted_gemm_after {
                    parts.push(format!(
                        "gemm={}->{}",
                        fmt_opt(sc.mma_emitted_gemm_before),
                        fmt_opt(sc.mma_emitted_gemm_after)
                    ));
                }
                if sc.mma_emitted_fa2_before != sc.mma_emitted_fa2_after {
                    parts.push(format!(
                        "fa2={}->{}",
                        fmt_opt(sc.mma_emitted_fa2_before),
                        fmt_opt(sc.mma_emitted_fa2_after)
                    ));
                }
                if sc.plan_digest_changed {
                    parts.push("plan_digest=changed".to_owned());
                }
                if !sc.entry_family_deltas.is_empty() {
                    let fams: Vec<String> = sc
                        .entry_family_deltas
                        .iter()
                        .map(|(k, (b, a))| format!("{k}:{b}->{a}"))
                        .collect();
                    parts.push(format!("families=[{}]", fams.join(", ")));
                }
                out.push_str(&format!(
                    "      scenario {} [{}]: {}\n",
                    sc.scenario,
                    sc.status,
                    parts.join(", ")
                ));
            }
        }
        if !self.failures_added.is_empty() {
            out.push_str(&format!("\n  Failures added ({}):\n", self.failures_added.len()));
            for (idx, f) in self.failures_added.iter().enumerate() {
                out.push_str(&format!(
                    "    [{}] [{} | {} | {}] origin={} range={} · {}\n",
                    idx + 1, f.consumer, f.model, f.backend, f.origin, f.range, f.reason
                ));
                if let Some(ref path) = f.case_path {
                    out.push_str(&format!(
                        "        replay: mrig replay {path} --host <HOST>\n"
                    ));
                }
            }
        }
        if !self.failures_resolved.is_empty() {
            out.push_str(&format!("\n  Failures resolved ({}):\n", self.failures_resolved.len()));
            for (idx, line) in self.failures_resolved.iter().enumerate() {
                out.push_str(&format!("    [{}] {line}\n", idx + 1));
            }
        }
        out
    }
}

/// Versioned minimal failure case serialized for `magnitude-inspect replay`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OfflineFailureCase {
    pub version: u32,
    #[serde(flatten)]
    target: FailureTarget,
    pub model: String,
    pub backend: String,
    pub device_spec: DeviceSpec,
    /// Calibrated [`seismic::CalibrationRecord`] when the failure arose under
    /// calibrated [`seismic::DevicePhysics`], restored during `replay_case`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<seismic::CalibrationRecord>,
    pub origin: String,
    pub range: String,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "consumer", rename_all = "kebab-case")]
enum FailureTarget {
    Plan,
    Composed {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        composed: Option<ComposedFailurePayload>,
    },
    ComposedMma {
        composed: ComposedFailurePayload,
    },
}

impl FailureTarget {
    fn consumer(&self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Composed { .. } => "composed",
            Self::ComposedMma { .. } => "composed-mma",
        }
    }

    fn payload(&self) -> Option<&ComposedFailurePayload> {
        match self {
            Self::Plan => None,
            Self::Composed { composed } => composed.as_ref(),
            Self::ComposedMma { composed } => Some(composed),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComposedFailurePayload {
    pub regime: String,
    pub batch_m: u32,
    pub demand_select: bool,
    #[serde(default)]
    pub selection_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_id: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_idx: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entry_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub launch_idx: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_stage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_by: Option<String>,
}

/// Options for [`replay_case_with_options`].
#[derive(Clone, Debug, Default)]
pub struct ReplayOptions {
    pub emit_bundle_dir: Option<PathBuf>,
    pub diff_before_path: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Cold inspection targets
// ---------------------------------------------------------------------------

pub fn metal_apple8_target() -> OfflineBackendTarget {
    struct Apple8M2Pro;
    impl device::metal::Queries for Apple8M2Pro {
        fn max_threadgroup_memory_length(&self) -> Option<u64> {
            Some(32_768)
        }
        fn gpu_cores(&self) -> Option<u64> {
            Some(16)
        }
        fn thread_execution_width(&self) -> Option<u64> {
            Some(32)
        }
        fn max_threads_per_threadgroup(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_grid_dim(&self) -> Option<u64> {
            Some(u64::from(u32::MAX))
        }
        fn apple10_family(&self) -> Option<bool> {
            Some(false)
        }
        fn tensor_matmul_forms(&self) -> Option<bool> {
            Some(false)
        }
    }
    let props = device::metal::describe(&Apple8M2Pro, &device::metal::Probed::default())
        .expect("Apple8 M2 Pro Metal properties");
    OfflineBackendTarget {
        name: "preset:metal-apple8".to_owned(),
        backend: BackendName::Metal,
        device_spec: InspectionTarget::Metal { properties: Some(props), tensor_operations: false }.spec(),
        device_physics: None,
    }
}

pub fn metal_apple10_target() -> OfflineBackendTarget {
    struct Apple10Nax;
    impl device::metal::Queries for Apple10Nax {
        fn max_threadgroup_memory_length(&self) -> Option<u64> {
            Some(32_768)
        }
        fn gpu_cores(&self) -> Option<u64> {
            Some(20)
        }
        fn thread_execution_width(&self) -> Option<u64> {
            Some(32)
        }
        fn max_threads_per_threadgroup(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_grid_dim(&self) -> Option<u64> {
            Some(u64::from(u32::MAX))
        }
        fn apple10_family(&self) -> Option<bool> {
            Some(true)
        }
        fn tensor_matmul_forms(&self) -> Option<bool> {
            Some(true)
        }
    }
    let props = device::metal::describe(&Apple10Nax, &device::metal::Probed::default())
        .expect("Apple10 NAX Metal properties");
    OfflineBackendTarget {
        name: "preset:metal-apple10".to_owned(),
        backend: BackendName::Metal,
        device_spec: InspectionTarget::Metal { properties: Some(props), tensor_operations: true }.spec(),
        device_physics: None,
    }
}

pub fn vulkan_rdna3_target() -> OfflineBackendTarget {
    struct Rdna3V710;
    impl device::vulkan::Queries for Rdna3V710 {
        fn amd_compute_units(&self) -> Option<u64> {
            Some(54)
        }
        fn nv_shader_sm_count(&self) -> Option<u64> {
            None
        }
        fn fallback_units(&self) -> Option<u64> {
            Some(54)
        }
        fn subgroups(&self) -> Option<device::VulkanSubgroupCapabilities> {
            Some(device::VulkanSubgroupCapabilities {
                default_subgroup_size: 32,
                min_subgroup_size: 32,
                max_subgroup_size: 32,
                compute_full_subgroups: true,
                basic: true,
                vote: true,
                ballot: true,
                shuffle: true,
                arithmetic: true,
                uniform_control_flow: true,
                maximal_reconvergence: true,
                ..Default::default()
            })
        }
        fn max_compute_work_group_invocations(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_compute_shared_memory_size(&self) -> Option<u64> {
            Some(65_536)
        }
        fn max_compute_work_group_count_x(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_compute_work_group_count_y(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_compute_work_group_count_z(&self) -> Option<u64> {
            Some(65_535)
        }
        fn shader_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_rounding_mode_rte_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn cooperative_matrix(&self) -> Option<bool> {
            Some(true)
        }
        fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> {
            Some(true)
        }
        fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_buffer_float32_atomic_add(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_shared_int64_atomics(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_denorm_preserve_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_fma_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_rounding_mode_rte_float32(&self) -> Option<bool> {
            Some(true)
        }
    }
    let probed = device::vulkan::Probed {
        cooperative_matrix_f16: Some(device::ProbeResult::Answer(true)),
        ..device::vulkan::Probed::default()
    };
    let props =
        device::vulkan::describe(&Rdna3V710, &probed).expect("RDNA3 V710 Vulkan properties");
    OfflineBackendTarget {
        name: "preset:vulkan-rdna3".to_owned(),
        backend: BackendName::Vulkan,
        device_spec: InspectionTarget::Vulkan(Some(props)).spec(),
        device_physics: None,
    }
}

pub fn cuda_sm86_target() -> OfflineBackendTarget {
    struct Rtx3090;
    impl device::cuda::Queries for Rtx3090 {
        fn multiprocessor_count(&self) -> Option<u64> {
            Some(82)
        }
        fn warp_size(&self) -> Option<u64> {
            Some(32)
        }
        fn max_threads_per_block(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_threads_per_multiprocessor(&self) -> Option<u64> {
            Some(1536)
        }
        fn max_shared_memory_per_block_optin(&self) -> Option<u64> {
            Some(101_376)
        }
        fn max_shared_memory_per_multiprocessor(&self) -> Option<u64> {
            Some(102_400)
        }
        fn max_grid_dim_x(&self) -> Option<u64> {
            Some((1 << 31) - 1)
        }
        fn max_grid_dim_y(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_grid_dim_z(&self) -> Option<u64> {
            Some(65_535)
        }
        fn l2_cache_size(&self) -> Option<u64> {
            Some(6 * 1024 * 1024)
        }
        fn cooperative_launch(&self) -> Option<bool> {
            Some(true)
        }
        fn fp4_mma(&self) -> Option<bool> {
            Some(false)
        }
        fn max_registers_per_thread(&self) -> Option<u64> {
            Some(255)
        }
        fn max_registers_per_block(&self) -> Option<u64> {
            Some(65_536)
        }
    }
    let props = device::cuda::describe(&Rtx3090, &device::cuda::Probed::default())
        .expect("RTX 3090 CUDA properties");
    OfflineBackendTarget {
        name: "preset:cuda-sm86".to_owned(),
        backend: BackendName::Cuda,
        device_spec: InspectionTarget::Cuda { properties: Some(props), capability: (8, 6) }.spec(),
        device_physics: None,
    }
}

pub fn cuda_sm120_target() -> OfflineBackendTarget {
    struct Rtx5090;
    impl device::cuda::Queries for Rtx5090 {
        fn multiprocessor_count(&self) -> Option<u64> {
            Some(170)
        }
        fn warp_size(&self) -> Option<u64> {
            Some(32)
        }
        fn max_threads_per_block(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_threads_per_multiprocessor(&self) -> Option<u64> {
            Some(1536)
        }
        fn max_shared_memory_per_block_optin(&self) -> Option<u64> {
            Some(101_376)
        }
        fn max_shared_memory_per_multiprocessor(&self) -> Option<u64> {
            Some(102_400)
        }
        fn max_grid_dim_x(&self) -> Option<u64> {
            Some((1 << 31) - 1)
        }
        fn max_grid_dim_y(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_grid_dim_z(&self) -> Option<u64> {
            Some(65_535)
        }
        fn l2_cache_size(&self) -> Option<u64> {
            Some(96 * 1024 * 1024)
        }
        fn cooperative_launch(&self) -> Option<bool> {
            Some(true)
        }
        fn fp4_mma(&self) -> Option<bool> {
            Some(true)
        }
        fn max_registers_per_thread(&self) -> Option<u64> {
            Some(255)
        }
        fn max_registers_per_block(&self) -> Option<u64> {
            Some(65_536)
        }
    }
    let props = device::cuda::describe(&Rtx5090, &device::cuda::Probed::default())
        .expect("RTX 5090 CUDA properties");
    OfflineBackendTarget {
        name: "preset:cuda-sm120".to_owned(),
        backend: BackendName::Cuda,
        device_spec: InspectionTarget::Cuda { properties: Some(props), capability: (12, 0) }.spec(),
        device_physics: None,
    }
}

pub fn cpu_target() -> OfflineBackendTarget {
    struct PresetCpu;
    impl device::cpu::Queries for PresetCpu {
        fn worker_cores(&self) -> Option<u64> {
            Some(8)
        }
        fn bf16_tiles(&self) -> Option<bool> {
            Some(false)
        }
    }
    let props = device::cpu::describe(&PresetCpu, &device::cpu::Probed::default())
        .expect("preset CPU properties");
    OfflineBackendTarget {
        name: "preset:cpu-x86_64-baseline".to_owned(),
        backend: BackendName::Cpu,
        device_spec: InspectionTarget::X86Baseline(Some(props)).spec(),
        device_physics: None,
    }
}

/// Canonical preset [`DeviceSpec`] for a bare [`BackendName`] when no opened
/// device or explicit profile is supplied.
pub(crate) fn default_device_spec_for_backend(backend: BackendName) -> DeviceSpec {
    match backend {
        BackendName::Metal => metal_apple8_target().device_spec,
        BackendName::Vulkan => vulkan_rdna3_target().device_spec,
        BackendName::Cuda => cuda_sm86_target().device_spec,
        BackendName::Cpu => cpu_target().device_spec,
    }
}

/// Resolve backend selector (`all`, `metal`, `metal-apple8`, `metal-apple10`, `vulkan`, `cuda`, `cuda-sm120`, `cpu`).
pub fn targets_for_selector(selector: &str) -> Result<Vec<OfflineBackendTarget>, String> {
    let mut out = Vec::new();
    for tok in selector.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match tok {
            "all" => {
                return Ok(vec![
                    metal_apple8_target(),
                    metal_apple10_target(),
                    vulkan_rdna3_target(),
                    cuda_sm86_target(),
                    cuda_sm120_target(),
                ]);
            }
            "metal" | "metal-apple8" => out.push(metal_apple8_target()),
            "metal-apple10" => out.push(metal_apple10_target()),
            "vulkan" | "vulkan-rdna3" => out.push(vulkan_rdna3_target()),
            "cuda" | "cuda-sm86" => out.push(cuda_sm86_target()),
            "cuda-sm120" => out.push(cuda_sm120_target()),
            "cpu" => out.push(cpu_target()),
            other => {
                return Err(format!(
                    "unknown backend `{other}` (expected all|metal|metal-apple10|vulkan|cuda|cuda-sm120|cpu)"
                ));
            }
        }
    }
    if out.is_empty() {
        return Err("empty backend selector".to_owned());
    }
    Ok(out)
}

#[derive(Deserialize)]
struct InspectProfileWrapper {
    #[serde(default)]
    name: String,
    device_spec: DeviceSpec,
    #[serde(default)]
    calibration: Option<seismic::CalibrationRecord>,
}

/// Load a `DeviceSpec` (and optional restored `DevicePhysics`) from a JSON profile
/// (either `seismic inspect dump-profile` `{ name, device_spec, calibration, batch_m }`
/// wrapper or bare `DeviceSpec` JSON).
pub fn load_profile(path: &Path) -> Result<OfflineBackendTarget, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read profile {}: {e}", path.display()))?;
    let (name, device_spec, calibration) = if let Ok(wrapper) =
        serde_json::from_str::<InspectProfileWrapper>(&text)
    {
        let name = if wrapper.name.is_empty() {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("profile")
                .to_owned()
        } else {
            wrapper.name
        };
        (name, wrapper.device_spec, wrapper.calibration)
    } else {
        let spec: DeviceSpec = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse DeviceSpec profile {}: {e}", path.display()))?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("profile")
            .to_owned();
        (name, spec, None)
    };
    let device_physics = calibration
        .map(|record| {
            device_spec
                .restore_calibration(record)
                .map(Arc::new)
                .map_err(|e| format!("failed to restore calibration from {}: {e}", path.display()))
        })
        .transpose()?;
    let backend = backend_of_device_spec(&device_spec);
    Ok(OfflineBackendTarget {
        name: format!("profile:{name}"),
        backend,
        device_spec,
        device_physics,
    })
}

fn row_dispatch_mode_for_backend(backend: BackendName) -> RowDispatchMode {
    match backend {
        BackendName::Cuda => RowDispatchMode::CudaGraphCaptured,
        BackendName::Metal | BackendName::Vulkan | BackendName::Cpu => RowDispatchMode::Direct,
    }
}

// ---------------------------------------------------------------------------
// Real catalog model loader (zero synthetic fixture tables)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct AnyHeaderIndex {
    components: Vec<AnyHeaderComponent>,
}

#[derive(Deserialize)]
struct AnyHeaderComponent {
    model: String,
    role: String,
    repository: String,
    revision: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    shards: Vec<String>,
}

impl AnyHeaderComponent {
    fn shard_files(&self, root: &Path) -> Vec<PathBuf> {
        let base = root.join(&self.repository).join(&self.revision);
        if !self.shards.is_empty() {
            self.shards.iter().map(|s| base.join(s)).collect()
        } else if let Some(ref p) = self.path {
            vec![base.join(p)]
        } else {
            Vec::new()
        }
    }
}

fn resolve_headers_root() -> Result<PathBuf, String> {
    if let Some(env_path) = std::env::var_os("MAGNITUDE_CATALOG_HEADERS") {
        let p = PathBuf::from(env_path);
        if p.join("index.json").is_file() {
            return Ok(p);
        }
        return Err(format!(
            "MAGNITUDE_CATALOG_HEADERS={} has no index.json",
            p.display()
        ));
    }
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        for rel in [
            ".cache/magnitude/catalog-export-lfm3/headers",
            ".cache/magnitude-evaluation/catalog-headers/headers",
            ".cache/magnitude/catalog-export/headers",
        ] {
            let candidate = home.join(rel);
            if candidate.join("index.json").is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(
        "MAGNITUDE_CATALOG_HEADERS is not set and no cached catalog headers export was found under ~/.cache/magnitude"
            .to_owned(),
    )
}

fn resolve_requested_models(
    index: &AnyHeaderIndex,
    index_label: &str,
    filters: &[String],
) -> Result<Vec<(String, String)>, String> {
    let target_models: HashSet<&str> = index
        .components
        .iter()
        .filter(|c| c.role == "target")
        .map(|c| c.model.as_str())
        .collect();
    let pinned_tag_for = |model_id: &str| -> String {
        PINNED_MODELS
            .iter()
            .find(|&&(id, _)| id == model_id)
            .map(|&(_, tag)| tag.to_owned())
            .unwrap_or_else(|| "catalog".to_owned())
    };

    let effective_filters: Vec<&str> = filters
        .iter()
        .map(|f| f.trim())
        .filter(|f| !f.is_empty())
        .collect();

    let mut resolved: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_unique = |model_id: String, family_tag: String| {
        if seen.insert(model_id.clone()) {
            resolved.push((model_id, family_tag));
        }
    };

    if effective_filters.is_empty() {
        for &(model_id, family_tag) in PINNED_MODELS {
            if !target_models.contains(model_id) {
                return Err(format!(
                    "pinned catalog header `{model_id}` not found in {index_label}"
                ));
            }
            push_unique(model_id.to_owned(), family_tag.to_owned());
        }
        return Ok(resolved);
    }

    let mut unmatched: Vec<String> = Vec::new();
    for filter in effective_filters {
        if filter == "all" {
            for &(model_id, family_tag) in PINNED_MODELS {
                if !target_models.contains(model_id) {
                    return Err(format!(
                        "pinned catalog header `{model_id}` not found in {index_label}"
                    ));
                }
                push_unique(model_id.to_owned(), family_tag.to_owned());
            }
            continue;
        }

        // 1. Exact catalog ID match in `index.json` (covers both pinned and unpinned
        //    catalog models such as `qwen4-35b-a3b:gguf:nvfp4` and `qwen3.8-flash-next:gguf:q4`).
        if target_models.contains(filter) {
            push_unique(filter.to_owned(), pinned_tag_for(filter));
            continue;
        }

        // 2. Fallback to pinned model substring or family tag match.
        let mut matched_any = false;
        for &(model_id, family_tag) in PINNED_MODELS {
            if model_id.contains(filter) || family_tag == filter {
                if !target_models.contains(model_id) {
                    return Err(format!(
                        "pinned catalog header `{model_id}` not found in {index_label}"
                    ));
                }
                push_unique(model_id.to_owned(), family_tag.to_owned());
                matched_any = true;
            }
        }
        if !matched_any {
            unmatched.push(filter.to_owned());
        }
    }

    if !unmatched.is_empty() {
        return Err(format!(
            "unmatched --models filter(s) {:?} in {} (catalog targets: {}, pinned: {:?})",
            unmatched,
            index_label,
            target_models.len(),
            PINNED_MODELS
                .iter()
                .map(|(m, f)| format!("{m} ({f})"))
                .collect::<Vec<_>>()
        ));
    }
    Ok(resolved)
}

fn load_catalog_models(filters: &[String]) -> Result<Vec<OfflineModelSpec>, String> {
    let root = resolve_headers_root()?;
    let index_path = root.join("index.json");
    let index_bytes = std::fs::read(&index_path)
        .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
    let index: AnyHeaderIndex = serde_json::from_slice(&index_bytes)
        .map_err(|e| format!("failed to parse {}: {e}", index_path.display()))?;

    let index_label = index_path.display().to_string();
    let requested = resolve_requested_models(&index, &index_label, filters)?;

    let identity = PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: None,
    };
    let mut models = Vec::with_capacity(requested.len());
    for (model_id, family_tag) in requested {
        let Some(component) = index
            .components
            .iter()
            .find(|c| c.role == "target" && c.model == model_id)
        else {
            return Err(format!(
                "catalog header `{model_id}` not found in {index_label}"
            ));
        };
        let shard_files = component.shard_files(&root);
        if shard_files.is_empty() {
            return Err(format!("catalog header `{model_id}` has no shard paths"));
        }
        let target = PackageHeaders::open_shards(&shard_files, None)
            .map_err(|e| format!("open_shards for `{model_id}` ({shard_files:?}): {e}"))?
            .target()
            .clone();
        let family = FAMILIES
            .iter()
            .find(|f| f.recognizes(&target))
            .ok_or_else(|| format!("no family recognizes `{model_id}`"))?;
        let definition = family
            .inspect(&target, None, identity)
            .map_err(|e| format!("family inspect failed for `{model_id}`: {e}"))?;
        let manifest = PackageManifest {
            identity,
            target: ComponentManifest {
                identity: identity.target,
                files: vec![ComponentFile {
                    path: shard_files[0].clone(),
                    size: target.tensors.iter().map(|t| t.nbytes).sum(),
                }],
                tensors: target.tensors.clone(),
            },
            draft: None,
            projector: None,
        };
        models.push(OfflineModelSpec {
            name: model_id,
            family: family_tag,
            definition,
            manifest,
        });
    }
    Ok(models)
}

// ---------------------------------------------------------------------------
// Main offline fleet verification driver
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct ComposedScenario {
    name: &'static str,
    row_class: RowClass,
    actual_rows: usize,
    demand: Demand,
}

impl ComposedScenario {
    fn failure(self, selection_mode: String, stage: &str) -> ComposedFailurePayload {
        ComposedFailurePayload {
            regime: format!("{:?}", self.row_class.regime()),
            batch_m: self.row_class.rows() as u32,
            demand_select: self.demand.contains(Demand::SELECT),
            selection_mode,
            scenario: Some(self.name.to_owned()),
            node_id: None,
            node_name: None,
            region_idx: None,
            entry_names: Vec::new(),
            launch_idx: None,
            failure_stage: Some(stage.to_owned()),
            blocked_by: None,
        }
    }

    fn matches(self, payload: &ComposedFailurePayload) -> bool {
        payload
            .scenario
            .as_ref()
            .is_none_or(|name| self.name == name)
            && format!("{:?}", self.row_class.regime()) == payload.regime
            && self.row_class.rows() as u32 == payload.batch_m
            && self.demand.contains(Demand::SELECT) == payload.demand_select
    }

    fn is_prefill(&self) -> bool {
        matches!(self.row_class, RowClass::Prefill { .. })
    }

    fn range_label(&self) -> String {
        let rows = self.row_class.rows();
        if self.actual_rows != rows {
            format!("M={rows}(actual={})", self.actual_rows)
        } else {
            format!("M={rows}")
        }
    }
}

const COMPOSED_SCENARIOS: &[ComposedScenario] = &[
    ComposedScenario {
        name: "decode_m1_select",
        row_class: RowClass::Decode { segments: 1 },
        actual_rows: 1,
        demand: Demand::SELECT,
    },
    ComposedScenario {
        name: "prefill_m512_none",
        row_class: RowClass::Prefill {
            rows: 512,
            segments: 1,
        },
        actual_rows: 512,
        demand: Demand::NONE,
    },
    ComposedScenario {
        name: "prefill_m512_select",
        row_class: RowClass::Prefill {
            rows: 512,
            segments: 1,
        },
        actual_rows: 512,
        demand: Demand::SELECT,
    },
    ComposedScenario {
        name: "prefill_m1384_none",
        row_class: RowClass::Prefill {
            rows: 1384,
            segments: 1,
        },
        actual_rows: 1384,
        demand: Demand::NONE,
    },
    ComposedScenario {
        name: "prefill_m512_s4_none",
        row_class: RowClass::Prefill {
            rows: 512,
            segments: 4,
        },
        actual_rows: 512,
        demand: Demand::NONE,
    },
    ComposedScenario {
        name: "prefill_m2048_s8_a1384_none",
        row_class: RowClass::Prefill {
            rows: 2048,
            segments: 8,
        },
        actual_rows: 1384,
        demand: Demand::NONE,
    },
];

struct ScenarioUploadData {
    scenario: ComposedScenario,
    host_tokens: Vec<i32>,
    positions: Vec<[i32; 4]>,
    history_domains: Vec<DomainTablePack>,
    slot_segments: Vec<[i32; 2]>,
    recurrent_banks: Vec<RecurrentBankStep>,
    out_rows: Vec<i32>,
    select_rows: Vec<i32>,
    draws: Vec<[u32; 6]>,
    shaping: Vec<[f32; 8]>,
}

impl ScenarioUploadData {
    fn build(scenario: ComposedScenario, history_domain_count: usize, has_recurrent: bool) -> Self {
        let rows = scenario.row_class.rows();
        let actual_rows = scenario.actual_rows.min(rows);
        let segments = scenario.row_class.segments().max(1);

        let mut host_tokens = vec![-1i32; rows];
        for tok in &mut host_tokens[..actual_rows] {
            *tok = 0;
        }
        let positions: Vec<[i32; 4]> = (0..rows)
            .map(|i| {
                if i < actual_rows {
                    [i as i32, 0, 0, 0]
                } else {
                    [0, 0, 0, 0]
                }
            })
            .collect();

        let history_domains: Vec<DomainTablePack> = (0..history_domain_count)
            .map(|domain_index| {
                let mut destinations = Vec::with_capacity(rows);
                let mut visible_ranges = Vec::new();
                let mut visible_offsets = Vec::with_capacity(rows + 1);
                let mut context_lengths = Vec::with_capacity(rows);
                let mut fresh_ranges = Vec::with_capacity(rows);
                visible_offsets.push(0u32);
                for i in 0..rows {
                    if i < actual_rows {
                        let end = (i + 1) as i32;
                        destinations.push(i as i32);
                        if segments > 1 && i > 0 {
                            let mid = end / 2;
                            visible_ranges.push([0, mid]);
                            visible_ranges.push([mid, end]);
                        } else {
                            visible_ranges.push([0, end]);
                        }
                        visible_offsets.push(visible_ranges.len() as u32);
                        context_lengths.push(end as u32);
                        fresh_ranges.push([0, end]);
                    } else {
                        // Padded tail row: absent destination, empty fresh range,
                        // and zero visible ranges so all segment slots stay inactive.
                        destinations.push(-1);
                        visible_offsets.push(visible_ranges.len() as u32);
                        context_lengths.push(0);
                        fresh_ranges.push([0, 0]);
                    }
                }
                DomainTablePack {
                    domain_index,
                    destinations,
                    visible_ranges,
                    visible_offsets,
                    context_lengths,
                    fresh_ranges,
                }
            })
            .collect();

        let (slot_segments, recurrent_banks) = if has_recurrent {
            let mut segs = vec![[0i32, actual_rows as i32]];
            let mut banks = vec![RecurrentBankStep {
                slot_index: 0,
                bank: 0,
                previous_tape: 0,
                following_bank: 0,
                stop: actual_rows as i32,
            }];
            if segments > 1 {
                // Include an inactive empty trailing segment so multi-segment
                // recurrent routing exercises inactive slots alongside active ones.
                segs.push([actual_rows as i32, actual_rows as i32]);
                banks.push(RecurrentBankStep {
                    slot_index: 1,
                    bank: 1,
                    previous_tape: 0,
                    following_bank: 1,
                    stop: actual_rows as i32,
                });
            }
            (segs, banks)
        } else {
            (Vec::new(), Vec::new())
        };

        let out_rows = if scenario.demand != Demand::NONE && actual_rows > 0 {
            vec![(actual_rows - 1) as i32]
        } else {
            Vec::new()
        };
        let select_rows = if scenario.demand.contains(Demand::SELECT) {
            vec![0i32]
        } else {
            Vec::new()
        };
        let draws = if scenario.demand.contains(Demand::SELECT) {
            vec![[0u32; 6]]
        } else {
            Vec::new()
        };
        let shaping = if scenario.demand.contains(Demand::SELECT) {
            vec![IDENTITY_SHAPING]
        } else {
            Vec::new()
        };

        Self {
            scenario,
            host_tokens,
            positions,
            history_domains,
            slot_segments,
            recurrent_banks,
            out_rows,
            select_rows,
            draws,
            shaping,
        }
    }

    fn as_upload_view(&self) -> StepUploadView<'_> {
        StepUploadView {
            plan_key: StepPlanKey::new(self.scenario.row_class, self.scenario.demand),
            row_class: self.scenario.row_class,
            actual_rows: self.scenario.actual_rows,
            tokens: TokenInputView::Host(&self.host_tokens),
            positions: &self.positions,
            history_domains: HistoryDomainsView::Packed(&self.history_domains),
            recurrent: RecurrentUploadView::Packed {
                slot_segments: &self.slot_segments,
                banks: &self.recurrent_banks,
            },
            out_rows: &self.out_rows,
            feature_rows: if self.scenario.demand.computes_features() {
                &self.out_rows
            } else {
                &[]
            },
            select_rows: &self.select_rows,
            draws: &self.draws,
            shaping: &self.shaping,
            history: &[],
            mask_rows: &[],
            mask_words: 0,
            mask_count: 0,
        }
    }
}

fn build_failure(
    write_dir: Option<&Path>,
    model: &str,
    backend: &OfflineBackendTarget,
    origin: String,
    range: String,
    reason: String,
    target: FailureTarget,
) -> OfflineFailure {
    let consumer = target.consumer();
    let blocked_by = target.payload().and_then(|p| p.blocked_by.clone());
    let case_path = maybe_write_case(
        write_dir,
        &OfflineFailureCase {
            version: 1,
            target,
            model: model.to_owned(),
            backend: backend.name.clone(),
            device_spec: backend.device_spec.clone(),
            calibration: backend
                .device_physics
                .as_deref()
                .map(seismic::DevicePhysics::observations),
            origin: origin.clone(),
            range: range.clone(),
            reason: reason.clone(),
        },
    );
    OfflineFailure {
        consumer: consumer.to_owned(),
        model: model.to_owned(),
        backend: backend.name.clone(),
        origin,
        range,
        reason,
        blocked_by,
        case_path,
    }
}

struct PlannedCell {
    load: ModelLoadPlan,
    program_plan: crate::ProgramPlan,
    state: crate::StateResourcePlan,
}

/// A borrowed projection of either a fleet fixture or an admitted release plan.
struct CellView<'a> {
    name: &'a str,
    decoder: &'a Decoder,
    load: &'a ModelLoadPlan,
    program: &'a TargetProgramPlan,
    state: &'a crate::StateResourcePlan,
}

impl PlannedCell {
    fn view<'a>(&'a self, model: &'a OfflineModelSpec) -> CellView<'a> {
        CellView {
            name: &model.name,
            decoder: &model.definition.decoder,
            load: &self.load,
            program: self.program_plan.target(),
            state: &self.state,
        }
    }
}

pub(crate) fn offline_state_plan(
    definition: &ModelDefinition,
    load: &ModelLoadPlan,
    method: PlannedMethod,
    codec: KvCodec,
    limits: ResourceLimits,
    device_spec: &DeviceSpec,
) -> Result<crate::StateResourcePlan, String> {
    ResourcePlanner::state_plan(
        definition,
        load,
        method,
        codec,
        limits,
        ResourceCapacity {
            domain_bytes: 64 << 30,
            tensor_operations: TensorOperations::from_device_spec(device_spec),
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
}

fn plain_target_load(model: &OfflineModelSpec, backend: BackendName) -> Result<ModelLoadPlan, String> {
    ModelLoadPlan::derive(
        &model.manifest,
        &model.definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        resident_layout(ExecutionPath::Native, backend),
        PlannedMethod::Plain,
        OFFLINE_LIMITS,
    )
}

fn plan_cell(
    model: &OfflineModelSpec,
    target: &OfflineBackendTarget,
    write_dir: Option<&Path>,
) -> Result<PlannedCell, OfflineFailure> {
    let failure = |origin: &str, reason: String| {
        build_failure(
            write_dir,
            &model.name,
            target,
            origin.to_owned(),
            "-".to_owned(),
            reason,
            FailureTarget::Plan,
        )
    };
    let load = plain_target_load(model, target.backend)
        .map_err(|e| failure("ModelLoadPlan::derive", e.to_string()))?;
    let program_plan = load
        .program_plan(&model.definition, KvCodec::AffineK8V4)
        .map_err(|e| failure("program_plan", e.to_string()))?;
    let state = offline_state_plan(
        &model.definition,
        &load,
        PlannedMethod::Plain,
        KvCodec::AffineK8V4,
        OFFLINE_LIMITS,
        &target.device_spec,
    )
    .map_err(|e| failure("state_plan", e))?;
    Ok(PlannedCell {
        load,
        program_plan,
        state,
    })
}

#[derive(Default)]
struct ComposedCellOutcome {
    summary: ModelBackendCell,
    nodes_expected: usize,
    nodes_checked: usize,
    form_ns: u128,
    bind_ns: u128,
    bindings_rss_bytes: Option<u64>,
    peak_after_form_rss_bytes: Option<u64>,
    covered: bool,
    step_compute: Option<(String, u128, u128, Option<f64>)>,
    bundle: Option<(ReplayBundleV1, Vec<(String, EmittedShaderPayload)>)>,
    failures: Vec<OfflineFailure>,
}

/// Own the local device and storage tally for one offline run. Each cell
/// drops its bindings as soon as its launches have been inspected.
pub struct OfflineHost {
    cpu_device: Device,
    cpu_charges: Charges,
}

impl OfflineHost {
    pub fn open() -> Result<Self, String> {
        let devices = Devices::discover(&[]).map_err(|e| format!("Devices::discover: {e}"))?;
        let cpu_device = devices
            .open_backend(BackendName::Cpu)
            .map_err(|e| format!("failed to open local CPU device: {e}"))?;
        let cpu_charges = unbounded_charges(&cpu_device);
        Ok(Self {
            cpu_device,
            cpu_charges,
        })
    }
}

pub fn run(config: &OfflineVerifyConfig) -> Result<OfflineVerifyReport, String> {
    let baseline_rss_bytes = seismic::ProcessMemory::footprint_now();
    let total_start = Instant::now();
    let models = load_catalog_models(&config.model_filters)?;
    if config.measured_step_ms.is_some() {
        if models.len() != 1 || config.targets.len() != 1 {
            return Err("--measured-ms requires exactly one model and one target".into());
        }
        if config.targets[0].device_physics.is_none() {
            return Err(format!(
                "--measured-ms requires calibrated DevicePhysics (target `{}` has static DeviceSpec only; pass --profile with calibration)",
                config.targets[0].name
            ));
        }
    }
    let validators: Vec<Option<(seismic::formation::Validator, std::sync::Mutex<HashSet<seismic::ArtifactKey>>)>> = config
        .targets
        .iter()
        .map(|target| match seismic::formation::Validator::open(&target.device_spec) {
            Ok(validator) => Ok(Some((validator, std::sync::Mutex::new(HashSet::new())))),
            Err(error) if config.require_toolchain => Err(format!(
                "--require-toolchain: failed to open toolchain validator for {}: {error}",
                target.name
            )),
            Err(_) => Ok(None),
        })
        .collect::<Result<_, _>>()?;
    let write_dir = config.write_failure_case_dir.as_deref();
    let plan_start = Instant::now();
    let jobs: Vec<_> = models
        .iter()
        .flat_map(|model| {
            config
                .targets
                .iter()
                .zip(validators.iter())
                .map(move |(target, validator)| {
                    (model, target, validator.as_ref(), plan_cell(model, target, write_dir))
                })
        })
        .collect();
    let mut timings = OfflineStageTimingsMs {
        plan_ms: plan_start.elapsed().as_millis() as u64,
        ..Default::default()
    };
    let host = OfflineHost::open()?;
    let outcomes = run_parallel(&jobs, |(model, target, validator, plan)| match plan {
        Ok(cell) => {
            let mut observe = |entry: &str, launch: Launch<'_>| -> Result<(), String> {
                let Some((validator, validated)) = validator else {
                    return Ok(());
                };
                let check = validator.prepare(launch)?;
                if validated
                    .lock()
                    .expect("toolchain validation cache lock")
                    .contains(check.key())
                {
                    return Ok(());
                }
                let key = check
                    .validate()
                    .map_err(|e| format!("toolchain validation failed for `{entry}`: {e}"))?
                    .clone();
                validated
                    .lock()
                    .expect("toolchain validation cache lock")
                    .insert(key);
                Ok(())
            };
            let observer = validator.map(|_| &mut observe as &mut LaunchObserver<'_>);
            verify_cell(&host, cell.view(model), target, write_dir, None, observer)
        }
        Err(failure) => ComposedCellOutcome {
            summary: ModelBackendCell {
                composed_unsupported_reason: Some("planning failed".into()),
                readout_head: "-".into(),
                decode_select_mode: "-".into(),
                first_failure: Some(failure.reason.clone()),
                ..Default::default()
            },
            failures: vec![failure.clone()],
            ..Default::default()
        },
    });

    let mut total_composed_regions = 0usize;
    let mut total_composed_nodes_expected = 0usize;
    let mut total_composed_nodes_checked = 0usize;

    let mut composed_form_ns = 0u128;
    let mut composed_bind_ns = 0u128;
    let mut bindings_rss_bytes: Option<u64> = None;
    let mut peak_after_form_rss_bytes: Option<u64> = None;

    let mut cells = Vec::with_capacity(jobs.len());
    let mut failures = Vec::new();
    let measured_ns = config.measured_step_ms.map(|(lo, hi)| (lo * 1e6, hi * 1e6));
    for ((model, target, _validator, plan), out) in jobs.into_iter().zip(outcomes) {
        total_composed_regions += out.summary.composed_regions;
        total_composed_nodes_expected += out.nodes_expected;
        total_composed_nodes_checked += out.nodes_checked;
        composed_form_ns = composed_form_ns.max(out.form_ns);
        composed_bind_ns = composed_bind_ns.max(out.bind_ns);
        if let Some(b) = out.bindings_rss_bytes {
            bindings_rss_bytes = Some(bindings_rss_bytes.map_or(b, |prev| prev.max(b)));
        }
        if let Some(p) = out.peak_after_form_rss_bytes {
            peak_after_form_rss_bytes =
                Some(peak_after_form_rss_bytes.map_or(p, |prev| prev.max(p)));
        }
        failures.extend(out.failures);
        let (floor, step_floor) = match target.device_physics.as_deref() {
            Some(physics) => {
                let dram_bytes = plan.as_ref().ok().and_then(|p| p.load.weight_bytes().ok());
                let floor = dram_bytes.map(|b| estimated_weight_floor(physics, b, measured_ns));
                let step_floor = dram_bytes.and_then(|b| {
                    compute_offline_step_floor(
                        physics,
                        b,
                        out.step_compute.as_ref(),
                        config.measured_step_ms,
                    )
                });
                (floor, step_floor)
            }
            None => (None, None),
        };
        cells.push(ModelBackendCell {
            model: model.name.clone(),
            family: model.family.clone(),
            backend: target.name.clone(),
            profile_digest: target.profile_digest(),
            calibrated: target.device_physics.is_some(),
            floor,
            step_floor,
            ..out.summary
        });
    }
    timings.composed_partition_form_ms = (composed_form_ns / 1_000_000) as u64;
    timings.composed_bind_isa_ms = (composed_bind_ns / 1_000_000) as u64;
    timings.total_ms = total_start.elapsed().as_millis() as u64;
    let rss = OfflineRssReport {
        baseline_bytes: baseline_rss_bytes,
        bindings_bytes: bindings_rss_bytes,
        peak_after_form_bytes: peak_after_form_rss_bytes,
        process_peak_bytes: seismic::ProcessMemory::peak_footprint(),
    };

    Ok(OfflineVerifyReport {
        timings,
        rss,
        total_composed_regions,
        total_composed_nodes_expected,
        total_composed_nodes_checked,
        cells,
        failures,
    })
}

type LaunchObserver<'a> = dyn FnMut(&str, Launch<'_>) -> Result<(), String>
    + 'a;

/// Inspect a release plan without resolving a second set of headers or
/// substituting the fleet fixtures' method, codec, or limits.
pub(crate) fn verify_plan(
    host: &OfflineHost,
    name: &str,
    definition: &ModelDefinition,
    plan: &crate::BackendPlan,
    state: &crate::StateResourcePlan,
    target: &OfflineBackendTarget,
    inspect: &mut LaunchObserver<'_>,
) -> Result<(), String> {
    let mut launches = 0usize;
    let outcome = verify_cell(
        host,
        CellView {
            name,
            decoder: &definition.decoder,
            load: plan.load(),
            program: plan.programs().target(),
            state,
        },
        target,
        None,
        None,
        Some(&mut |entry, launch| {
            launches += 1;
            inspect(entry, launch)
        }),
    );
    if let Some(reason) = outcome.summary.composed_unsupported_reason {
        return Err(reason);
    }
    if !outcome.failures.is_empty() {
        return Err(outcome
            .failures
            .into_iter()
            .map(|f| format!("{} {}: {}", f.origin, f.range, f.reason))
            .collect::<Vec<_>>()
            .join("\n"));
    }
    if launches == 0
        || outcome.nodes_checked != outcome.nodes_expected
        || outcome.summary.composed_passed != COMPOSED_SCENARIOS.len()
    {
        return Err(format!(
            "incomplete coverage: {} scenarios, {}/{} nodes, {launches} launches",
            outcome.summary.composed_passed, outcome.nodes_checked, outcome.nodes_expected,
        ));
    }
    Ok(())
}

/// Verify the real serving graph. A saved case selects its scenario before
/// formation and its exact dependency chain before per-node checks. Both
/// cold and warm preparation still operate on the complete graph.
fn verify_cell(
    host: &OfflineHost,
    cell: CellView<'_>,
    target: &OfflineBackendTarget,
    write_dir: Option<&Path>,
    replay: Option<(&OfflineFailureCase, &ReplayOptions)>,
    mut observe: Option<&mut LaunchObserver<'_>>,
) -> ComposedCellOutcome {
    let OfflineHost {
        cpu_device,
        cpu_charges,
    } = host;
    let mut out = ComposedCellOutcome::default();
    out.summary.decode_select_mode = "-".into();
    let target_plan = cell.program;
    out.summary.readout_head = match target_plan.readout().head {
        ReadoutHead::Qualified { .. } => "qualified".to_owned(),
        ReadoutHead::Packed { .. } => "packed".to_owned(),
    };

    if let Err(reason) = supports_target_plan(cell.decoder, target_plan) {
        out.summary.composed_unsupported_reason = Some(reason.to_string());
        return out;
    }
    out.summary.composed_supported = true;

    let full_decoder = cell.decoder;
    let state_plan = cell.state;
    let (weights, state_bindings, rotary, ngram_tables, weight_refs) =
        match materialize_cpu_bindings_for_model(cpu_charges, full_decoder, state_plan, cell.load) {
            Ok(b) => b,
            Err(reason) => {
                out.summary.composed_failed += 1;
                out.summary
                    .first_failure
                    .get_or_insert_with(|| format!("composed-setup: {reason}"));
                out.failures.push(build_failure(
                    write_dir,
                    cell.name,
                    target,
                    "composed_setup".to_owned(),
                    "-".to_owned(),
                    reason,
                    FailureTarget::Composed { composed: None },
                ));
                return out;
            }
        };
    out.bindings_rss_bytes = seismic::ProcessMemory::footprint_now();

    let kv_index = KvPlaneIndex::from_planes(&state_bindings.kv_planes);
    let state_identity = StateBackingIdentity::from_bindings(&state_bindings);
    let ngram_arenas = vec![None; full_decoder.blocks.len()];
    let indexer_planes = vec![None; full_decoder.blocks.len()];
    let precision = PrecisionContract::default();
    let mut region_cache = FormedRegionCompileCache::new();

    let replay_payload = replay.and_then(|(case, _)| case.target.payload());
    if replay.is_some() && replay_payload.is_none() {
        out.covered = true;
        return out;
    }
    let bundle_case = replay.and_then(|(case, opts)| {
        (opts.emit_bundle_dir.is_some() || opts.diff_before_path.is_some()).then_some(case)
    });
    let source = TargetStepSource {
        rank_exchanges: None,
        device: cpu_device,
        charges: cpu_charges,
        device_id: DeviceId(0),
        geometry: full_decoder,
        plan: target_plan,
        state_plan: Some(state_plan),
        weights: crate::programs::decoder::bind::RegionWeights::Bound(&weights, &ngram_tables, None),
        graph_captured: false,
        source_overrides: None,
        search: match target.device_physics.as_deref() {
            Some(physics) => ComposedSearchContext::inspection(physics),
            None => ComposedSearchContext::qualification_inspection(&target.device_spec),
        },
    };
    let scenarios = match replay_payload {
        Some(payload) => {
            let Some(scenario) = payload.resolve_scenario() else {
                return out;
            };
            std::slice::from_ref(scenario)
        }
        None => COMPOSED_SCENARIOS,
    };
    let mut prev_rows: Option<usize> = None;
    for (scenario_idx, &scenario) in scenarios.iter().enumerate() {
        out.covered = true;
        let scenario_name = scenario.name;
        let row_class = scenario.row_class;
        if prev_rows.is_some_and(|r| r != row_class.rows()) {
            region_cache.retain_pinned();
        }
        prev_rows = Some(row_class.rows());
        let demand = scenario.demand;
        let range_str = scenario.range_label();
        out.summary.composed_scenarios += 1;
        let upload_data = ScenarioUploadData::build(
            scenario,
            state_plan.target_state().history.len(),
            !state_bindings.recurrent_arenas.is_empty(),
        );
        let upload_view = upload_data.as_upload_view();
        let selection_plan = match upload_view.admit_selection(full_decoder, target_plan) {
            Ok(plan) => plan,
            Err(e) => {
                let reason = format!("admit_selection: {e}");
                out.summary.composed_failed += 1;
                out.summary
                    .first_failure
                    .get_or_insert_with(|| format!("composed {scenario_name}: {reason}"));
                out.failures.push(build_failure(
                    write_dir,
                    cell.name,
                    target,
                    scenario_name.to_owned(),
                    range_str.clone(),
                    reason,
                    FailureTarget::Composed {
                        composed: Some(scenario.failure("unadmitted".to_owned(), "admit")),
                    },
                ));
                continue;
            }
        };
        let selection_mode = selection_plan.mode;
        if matches!(row_class, RowClass::Decode { segments: 1 }) && demand.contains(Demand::SELECT)
        {
            out.summary.decode_select_mode = format!("{selection_mode:?}");
        }
        let form_t0 = Instant::now();
        let key = if target.device_physics.is_some() {
            match CompiledPlanKey::admitted_observed(
                &upload_view,
                selection_plan,
                StepSource::Direct,
                full_decoder,
                target_plan,
                None,
                Some(StepStateSource::Direct(&state_bindings)),
                RowDispatchMode::Direct,
                &precision,
                false,
            ) {
                Ok(key) => key,
                Err(reason) => {
                    out.summary.composed_failed += 1;
                    out.summary
                        .first_failure
                        .get_or_insert_with(|| format!("composed {scenario_name}: observe_workload: {reason}"));
                    out.failures.push(build_failure(
                        write_dir,
                        cell.name,
                        target,
                        scenario_name.to_owned(),
                        range_str.clone(),
                        format!("observe_workload: {reason}"),
                        FailureTarget::Composed {
                            composed: Some(scenario.failure(format!("{selection_mode:?}"), "observe")),
                        },
                    ));
                    continue;
                }
            }
        } else {
            CompiledPlanKey::admitted_qualification(&upload_view, selection_plan, &precision)
        };
        let build_res = source
            .form(&key, &mut region_cache)
            .map_err(|e| e.to_string());
        out.form_ns += form_t0.elapsed().as_nanos();
        if let Some(now) = seismic::ProcessMemory::footprint_now() {
            out.peak_after_form_rss_bytes = Some(
                out.peak_after_form_rss_bytes
                    .map_or(now, |prev| prev.max(now)),
            );
        }

        let FormedTargetStep {
            layout,
            fused_plan,
            elided_scratch,
            plan: mut compiled_plan,
            ..
        } = match build_res {
            Ok(v) => v,
            Err(reason) => {
                out.summary.composed_failed += 1;
                out.summary
                    .first_failure
                    .get_or_insert_with(|| format!("composed {scenario_name}: {reason}"));
                out.failures.push(build_failure(
                    write_dir,
                    cell.name,
                    target,
                    scenario_name.to_owned(),
                    range_str.clone(),
                    reason,
                    FailureTarget::Composed {
                        composed: Some(scenario.failure(format!("{selection_mode:?}"), "form")),
                    },
                ));
                continue;
            }
        };

        let region_count = fused_plan.region_plan().regions.len();
        out.summary.composed_regions += region_count;
        let selected_nodes = match replay_payload {
            Some(payload) => {
                let Some(nodes) = payload.select_nodes(&fused_plan) else {
                    out.covered = false;
                    return out;
                };
                Some(nodes)
            }
            None => None,
        };

        let bind_t0 = Instant::now();
        let mut scenario_ok = true;
        let plan_digest = hex32(&fused_plan.graph().graph_compat_digest().0);
        let mut scenario_launches = 0usize;
        let mut scenario_entry_families: BTreeMap<String, usize> = BTreeMap::new();
        let mut scenario_mma_gemm = 0usize;
        let mut scenario_mma_fa2 = 0usize;

        if fused_plan.graph().graph_compat_digest().0 == [0u8; 32] {
            scenario_ok = false;
            let reason = "GraphCompatDigest is all-zero".to_owned();
            out.summary
                .first_failure
                .get_or_insert_with(|| format!("composed {scenario_name}: {reason}"));
            out.failures.push(build_failure(
                write_dir,
                cell.name,
                target,
                format!("{scenario_name}::digest"),
                range_str.clone(),
                reason,
                FailureTarget::Composed {
                    composed: Some(scenario.failure(format!("{selection_mode:?}"), "digest")),
                },
            ));
        }

        let expected_nodes = fused_plan.graph().nodes().len();
        out.nodes_expected += expected_nodes;
        struct BindCheckOutcome {
            checked: usize,
            failures: Vec<OfflineFailure>,
        }
        let bind_outcome = (|| -> BindCheckOutcome {
            let mut local_failures: Vec<OfflineFailure> = Vec::new();
            let make_composed_failure =
                |origin: String,
                 reason: String,
                 node_id: Option<usize>,
                 node_name: Option<String>,
                 failure_stage: &str,
                 blocked_by: Option<String>| {
                    build_failure(
                        write_dir,
                        cell.name,
                        target,
                        origin,
                        range_str.clone(),
                        reason,
                        FailureTarget::Composed {
                            composed: Some(ComposedFailurePayload {
                                node_id,
                                node_name,
                                blocked_by,
                                ..scenario.failure(format!("{selection_mode:?}"), failure_stage)
                            }),
                        },
                    )
                };

            let mut scratch = match StepScratchBuffers::allocate_with_elided(
                cpu_charges,
                full_decoder,
                target_plan,
                row_class,
                &elided_scratch,
                weights.embedding_table.is_streamed(),
            ) {
                Ok(s) => s,
                Err(e) => {
                    local_failures.push(make_composed_failure(
                        format!("{scenario_name}::bind"),
                        format!("allocate_with_elided: {e}"),
                        None,
                        None,
                        "bind",
                        None,
                    ));
                    return BindCheckOutcome {
                        checked: 0,
                        failures: local_failures,
                    };
                }
            };

            if let Err(e) = scratch.upload_step_view(
                cpu_charges,
                full_decoder,
                target_plan,
                &weights,
                None,
                &[],
                false,
                &upload_view,
                selection_plan,
                row_dispatch_mode_for_backend(target.backend),
            ) {
                local_failures.push(make_composed_failure(
                    format!("{scenario_name}::bind"),
                    format!("upload_step_view: {e}"),
                    None,
                    None,
                    "bind",
                    None,
                ));
                return BindCheckOutcome {
                    checked: 0,
                    failures: local_failures,
                };
            }

            let out_rows = selection_plan.out_rows_count;
            let sel_rows = selection_plan.select_rows_count;
            let outputs = if out_rows > 0 || sel_rows > 0 {
                match StepOutputBuffers::allocate(
                    cpu_charges,
                    full_decoder,
                    target_plan,
                    demand,
                    selection_plan,
                ) {
                    Ok(o) => Some(o),
                    Err(e) => {
                        local_failures.push(make_composed_failure(
                            format!("{scenario_name}::bind"),
                            format!("StepOutputBuffers::allocate: {e}"),
                            None,
                            None,
                            "bind",
                            None,
                        ));
                        return BindCheckOutcome {
                            checked: 0,
                            failures: local_failures,
                        };
                    }
                }
            } else {
                None
            };

            let template = match BoundStepTemplate::build(
                &layout,
                full_decoder,
                target_plan,
                &precision,
                selection_plan.has_mask,
                &weights,
                None,
                None,
                &state_bindings,
                state_identity.clone(),
                None,
                &kv_index,
                &rotary,
                &ngram_tables,
                &ngram_arenas,
                &indexer_planes,
                &scratch,
                &fused_plan,
            ) {
                Ok(t) => t,
                Err(e) => {
                    local_failures.push(make_composed_failure(
                        format!("{scenario_name}::bind"),
                        format!("BoundStepTemplate::build: {e:?}"),
                        None,
                        None,
                        "bind",
                        None,
                    ));
                    return BindCheckOutcome {
                        checked: 0,
                        failures: local_failures,
                    };
                }
            };

            let reserved = match template.reserve_signals() {
                Ok(g) => g,
                Err(e) => {
                    local_failures.push(make_composed_failure(
                        format!("{scenario_name}::bind"),
                        format!("reserve_signals: {e:?}"),
                        None,
                        None,
                        "bind",
                        None,
                    ));
                    return BindCheckOutcome {
                        checked: 0,
                        failures: local_failures,
                    };
                }
            };
            let actions = match reserved.materialize_actions(&scratch, outputs.as_ref()) {
                Ok(a) => a,
                Err(e) => {
                    local_failures.push(make_composed_failure(
                        format!("{scenario_name}::bind"),
                        format!("materialize_actions: {e:?}"),
                        None,
                        None,
                        "bind",
                        None,
                    ));
                    return BindCheckOutcome {
                        checked: 0,
                        failures: local_failures,
                    };
                }
            };

            // Walk selected nodes in topological order without stopping at the first
            // failure: collect EVERY independent node bind/ABI/limit failure and
            // tag downstream nodes that depend on a failed producer with
            // `blocked_by: <producer_node>`.
            let mut checked = 0usize;
            let mut failed_producers: HashMap<StepNodeId, String> = HashMap::new();
            let mut first_failed_node_label: Option<String> = None;
            let mut missing_action_seen = false;
            let mut verified_launches = HashMap::new();
            for &node_id in fused_plan.graph().topo_order() {
                if selected_nodes
                    .as_ref()
                    .is_some_and(|nodes| !nodes.contains(&node_id))
                {
                    continue;
                }
                let step_node = fused_plan.graph().node(node_id);
                let step_node_name = step_node
                    .map(|n| n.name.clone())
                    .unwrap_or_else(|| format!("node_{}", node_id.0));
                let node_label = format!("node#{} ({})", node_id.0, step_node_name);
                let pred_blocker: Option<String> = step_node.and_then(|n| {
                    n.predecessors
                        .iter()
                        .find_map(|pred| failed_producers.get(pred).cloned())
                });

                let Some(action) = actions.get(&node_id) else {
                    missing_action_seen = true;
                    let reason = format!(
                            "missing materialized action for step node {:?} ({}) (actions={}, nodes={})",
                            node_id,
                            step_node_name,
                            actions.len(),
                            expected_nodes
                        );
                    let blocker_for_children =
                        pred_blocker.clone().unwrap_or_else(|| node_label.clone());
                    failed_producers.insert(node_id, blocker_for_children);
                    first_failed_node_label.get_or_insert_with(|| node_label.clone());
                    local_failures.push(make_composed_failure(
                        format!("{scenario_name}::node[{}]({})", node_id.0, step_node_name),
                        reason,
                        Some(node_id.0 as usize),
                        Some(step_node_name),
                        "bind",
                        pred_blocker,
                    ));
                    continue;
                };
                if let Some(payload) =
                    replay_payload.filter(|p| p.node_id == Some(node_id.0 as usize))
                {
                    if let Some(expected) = payload.node_name.as_deref() {
                        let entry_matches = action.kernel().is_some_and(|(formed, _, _)|
                            formed.prepared().entry_name() == expected);
                        if expected != step_node_name && !entry_matches {
                            out.covered = false;
                            return BindCheckOutcome {
                                checked,
                                failures: local_failures,
                            };
                        }
                    }
                }
                match action.kernel() {
                    Some((formed, args, _)) => {
                        let entry_name = formed.prepared().entry_name().to_owned();
                        let launch_count = formed.prepared().launches().len();
                        out.summary.composed_launches += launch_count;
                        scenario_launches += launch_count;
                        *scenario_entry_families.entry(entry_name.clone()).or_insert(0) +=
                            launch_count;
                        if let Some(visit) = observe.as_deref_mut() {
                            for launch in formed.prepared().launches() {
                                let index = launch.ordinal();
                                if let Err(reason) = visit(&entry_name, launch) {
                                    local_failures.push(make_composed_failure(
                                        format!("{scenario_name}::node[{}]({entry_name})::launch[{index}]", node_id.0),
                                        reason,
                                        Some(node_id.0 as usize),
                                        Some(entry_name.clone()),
                                        "toolchain",
                                        pred_blocker.clone(),
                                    ));
                                }
                            }
                        }
                        match verify_bind_and_launch_limits_offline(
                            cpu_device,
                            &target.device_spec,
                            formed,
                            args,
                        ) {
                            Err(e) => {
                                let reason =
                                    format!("bind/limits node {:?} ({}): {e}", node_id, entry_name);
                                let blocker_for_children =
                                    pred_blocker.clone().unwrap_or_else(|| node_label.clone());
                                failed_producers.insert(node_id, blocker_for_children);
                                first_failed_node_label.get_or_insert_with(|| node_label.clone());
                                local_failures.push(make_composed_failure(
                                    format!("{scenario_name}::node[{}]({})", node_id.0, entry_name),
                                    reason,
                                    Some(node_id.0 as usize),
                                    Some(entry_name),
                                    "bind",
                                    pred_blocker,
                                ));
                            }
                            Ok(verified) => {
                                if bundle_case.is_some() {
                                    verified_launches.insert(node_id, verified);
                                }
                                checked += 1;
                                if let Some(blocker) = pred_blocker {
                                    failed_producers.insert(node_id, blocker);
                                }
                            }
                        }
                    }
                    None => {
                        checked += 1;
                        if let Some(blocker) = pred_blocker {
                            failed_producers.insert(node_id, blocker);
                        }
                    }
                }
            }

            if missing_action_seen {
                return BindCheckOutcome {
                    checked,
                    failures: local_failures,
                };
            }

            // Cold prepare + warm-rebind check: walks `physical_dag.topo_nodes`
            // with a real cross-node `StepProducerOverlay` (`prepare_overlay`).
            let cold_tokens_addr = scratch.tokens.device_address();
            // Pin only the tiny token slice so the allocator cannot reuse
            // `cold_tokens_addr` after releasing full cold scratch buffers.
            let _cold_tokens_pin = scratch.tokens.clone();

            // Warm-rebind check on the exact same `template` and `compiled_plan`
            // with changed buffer addresses and a non-zero aligned byte offset.
            let alloc_warm_buffers =
                || -> Result<(StepScratchBuffers, Option<StepOutputBuffers>), (&'static str, String)> {
                    let mut warm_scratch = StepScratchBuffers::allocate_with_elided(
                        cpu_charges,
                        full_decoder,
                        target_plan,
                        row_class,
                        &elided_scratch,
                        weights.embedding_table.is_streamed(),
                    )
                    .map_err(|e| ("warm_rebind", format!("allocate_with_elided (warm): {e}")))?;
                    warm_scratch
                        .upload_step_view(
                            cpu_charges,
                            full_decoder,
                            target_plan,
                            &weights,
                            None,
                            &[],
                            false,
                            &upload_view,
                            selection_plan,
                            row_dispatch_mode_for_backend(target.backend),
                        )
                        .map_err(|e| ("warm_rebind", format!("upload_step_view (warm): {e}")))?;
                    let active_rows = warm_scratch.rows;
                    let offset_elems = active_rows.max(64) as u64;
                    let shifted_tokens_backing = Tensor::zeros(
                        cpu_charges,
                        warm_scratch.tokens.element(),
                        &[offset_elems + active_rows as u64],
                    )
                    .map_err(|e| ("warm_rebind", format!("alloc shifted warm tokens: {e}")))?;
                    warm_scratch.tokens = shifted_tokens_backing
                        .slice_leading(offset_elems, offset_elems + active_rows as u64)
                        .map_err(|e| ("warm_rebind", format!("slice shifted warm tokens: {e}")))?;
                    if warm_scratch.tokens.device_address() == cold_tokens_addr {
                        return Err((
                            "warm_rebind",
                            "warm-rebind check expected distinct dynamic token buffer address"
                                .to_owned(),
                        ));
                    }
                    let warm_outputs = if out_rows > 0 || sel_rows > 0 {
                        Some(
                            StepOutputBuffers::allocate(
                                cpu_charges,
                                full_decoder,
                                target_plan,
                                demand,
                                selection_plan,
                            )
                            .map_err(|e| {
                                (
                                    "warm_rebind",
                                    format!("StepOutputBuffers::allocate (warm): {e}"),
                                )
                            })?,
                        )
                    } else {
                        None
                    };
                    Ok((warm_scratch, warm_outputs))
                };

            // When emitting a replay bundle, keep both cold and warm buffers live
            // together so the bundle stays available even if cold admission fails.
            // Otherwise complete cold inspection and release cold scratch/outputs
            // before allocating warm buffers so peak host RAM does not double.
            let preallocated_warm_res = if let Some(case) = bundle_case {
                (|| -> Result<
                    Option<(StepScratchBuffers, Option<StepOutputBuffers>)>,
                    (&'static str, String),
                > {
                    let (warm_scratch, warm_outputs) = alloc_warm_buffers()?;
                    let warm_reserved = template
                        .reserve_signals()
                        .map_err(|e| ("warm_rebind", format!("reserve_signals (warm): {e:?}")))?;
                    let warm_actions = warm_reserved
                        .materialize_actions(&warm_scratch, warm_outputs.as_ref())
                        .map_err(|e| {
                            ("warm_rebind", format!("materialize_actions (warm): {e:?}"))
                        })?;
                    let mut warm_verified = HashMap::new();
                    for &id in verified_launches.keys() {
                        if let Some((formed, args, _)) =
                            warm_actions.get(&id).and_then(StepNodeAction::kernel)
                        {
                            let verified = verify_bind_and_launch_limits_offline(
                                cpu_device,
                                &target.device_spec,
                                formed,
                                args,
                            )
                            .map_err(|e| ("warm_rebind", e.to_string()))?;
                            warm_verified.insert(id, verified);
                        }
                    }
                    out.bundle = Some(
                        build_composed_replay_bundle(
                            &case.model,
                            case.target.consumer(),
                            &case.origin,
                            &compute_case_id(case),
                            &target.device_spec,
                            fused_plan.graph(),
                            &actions,
                            &verified_launches,
                            &warm_verified,
                            selected_nodes.as_ref(),
                            &weight_refs,
                        )
                        .map_err(|e| ("replay_bundle", e))?,
                    );
                    drop(warm_actions);
                    drop(warm_reserved);
                    Ok(Some((warm_scratch, warm_outputs)))
                })()
            } else {
                Ok(None)
            };

            // Cold inspection consumes `actions` (or drops it on earlier bundle error),
            // unconditionally ending all borrows of `reserved`, `scratch`, and `outputs`.
            let cold_res = preallocated_warm_res.and_then(|preallocated_warm| {
                let cold_prepared = compiled_plan.inspect(actions).map_err(|e| {
                    (
                        "prepare",
                        format!("CompiledStepPlan::inspect (cold): {e:?}"),
                    )
                })?;
                let cold_digest = cold_prepared.graph_compat_digest();
                if cold_digest.0 == [0u8; 32] {
                    return Err((
                        "prepare",
                        "post-prepare GraphCompatDigest is all-zero".to_owned(),
                    ));
                }
                let cold_workspace_bytes = cold_prepared.workspace_bytes();
                drop(cold_prepared);
                let cold_hazard_computes = compiled_plan.hazard_plan_compute_count();
                let cold_run = compiled_plan
                    .rebind_and_revalidate(
                        Some(fused_plan.graph()),
                        BindingGenerations::new(1),
                        &HashMap::new(),
                        None,
                    )
                    .map_err(|e| ("prepare", format!("rebind_and_revalidate (cold): {e:?}")))?;
                drop(cold_run);
                Ok((
                    preallocated_warm,
                    cold_digest,
                    cold_workspace_bytes,
                    cold_hazard_computes,
                ))
            });
            drop(reserved);
            drop(scratch);
            drop(outputs);

            let prepare_warm_res = cold_res.and_then(
                |(preallocated_warm, cold_digest, cold_workspace_bytes, cold_hazard_computes)| {
                    let (warm_scratch, warm_outputs) = match preallocated_warm {
                        Some(warm) => warm,
                        None => alloc_warm_buffers()?,
                    };
                    let warm_reserved = template
                        .reserve_signals()
                        .map_err(|e| ("warm_rebind", format!("reserve_signals (warm): {e:?}")))?;
                    let warm_actions = warm_reserved
                        .materialize_actions(&warm_scratch, warm_outputs.as_ref())
                        .map_err(|e| {
                            ("warm_rebind", format!("materialize_actions (warm): {e:?}"))
                        })?;
                    let warm_run = compiled_plan
                        .rebind_and_revalidate(
                            Some(fused_plan.graph()),
                            BindingGenerations::new(2),
                            &HashMap::new(),
                            None,
                        )
                        .map_err(|e| {
                            (
                                "warm_rebind",
                                format!("rebind_and_revalidate (warm): {e:?}"),
                            )
                        })?;
                    let warm_prepared = compiled_plan.inspect(warm_actions).map_err(|e| {
                        (
                            "warm_rebind",
                            format!("CompiledStepPlan::inspect (warm): {e:?}"),
                        )
                    })?;
                    if warm_prepared.graph_compat_digest() != cold_digest {
                        return Err((
                            "warm_rebind",
                            format!(
                                "warm-rebind GraphCompatDigest drifted: cold={:?} warm={:?}",
                                cold_digest,
                                warm_prepared.graph_compat_digest(),
                            ),
                        ));
                    }
                    if warm_prepared.workspace_bytes() != cold_workspace_bytes {
                        return Err((
                            "warm_rebind",
                            format!(
                                "warm-rebind workspace_bytes drifted: cold={} warm={}",
                                cold_workspace_bytes,
                                warm_prepared.workspace_bytes(),
                            ),
                        ));
                    }
                    drop(warm_prepared);
                    drop(warm_run);
                    if compiled_plan.hazard_plan_compute_count() != cold_hazard_computes {
                        return Err((
                            "warm_rebind",
                            format!(
                                "warm-rebind recomputed PhysicalHazardPlan: cold={} warm={}",
                                cold_hazard_computes,
                                compiled_plan.hazard_plan_compute_count(),
                            ),
                        ));
                    }
                    Ok(())
                },
            );

            if let Err((stage, reason)) = prepare_warm_res {
                local_failures.push(make_composed_failure(
                    format!("{scenario_name}::{stage}"),
                    reason,
                    None,
                    None,
                    stage,
                    first_failed_node_label,
                ));
            }

            BindCheckOutcome {
                checked,
                failures: local_failures,
            }
        })();

        out.nodes_checked += bind_outcome.checked;
        if !bind_outcome.failures.is_empty() {
            scenario_ok = false;
            if let Some(first) = bind_outcome.failures.first() {
                out.summary.first_failure.get_or_insert_with(|| {
                    format!("composed-bind {}: {}", first.origin, first.reason)
                });
            }
            out.failures.extend(bind_outcome.failures);
        }

        if target.backend != BackendName::Cpu {
            use seismic::measure::pricing::MissingServiceRates;

            enum BarrierRegionError {
                LaunchCountMismatch(String),
                Launch { launch_idx: usize, reason: String },
            }

            let region_plan = fused_plan.region_plan();
            // Deduplicate static BarrierSites reconciliation across identical
            // repeated layers (e.g. 24 GDN / 8 Attention blocks) while still
            // emitting per-region failures for every matching region.
            let mut verified_barriers: HashMap<(u64, &str), Vec<(usize, Vec<BarrierRegionError>)>> =
                HashMap::new();
            for (index, region) in region_plan.regions.iter().enumerate() {
                if replay_payload.is_some_and(|p| p.region_idx != Some(region.region_idx)) {
                    continue;
                }
                if region.formed.is_native() {
                    continue;
                }
                let winning_ra = region_plan
                    .search_result
                    .winning_region_alternative(region.region_idx);
                let units = &winning_ra.launch_units;
                let lowered = region.formed.prepared().lowered_kernels();
                let bucket_key = (
                    region.cache_key.structural_hash(),
                    region.formed.artifact_identity().0.as_str(),
                );
                let bucket = verified_barriers.entry(bucket_key).or_default();
                let cached_pos = bucket.iter().position(|&(rep_idx, _)| {
                    let rep = &region_plan.regions[rep_idx];
                    if region.cache_key != rep.cache_key {
                        return false;
                    }
                    let same_lowered = Arc::ptr_eq(&region.formed, &rep.formed) || {
                        let rep_lowered = rep.formed.prepared().lowered_kernels();
                        region.formed.artifact_identity() == rep.formed.artifact_identity()
                            && lowered.len() == rep_lowered.len()
                            && lowered
                                .iter()
                                .zip(rep_lowered.iter())
                                .all(|(a, b)| a.barrier_sites == b.barrier_sites)
                    };
                    if !same_lowered {
                        return false;
                    }
                    let rep_ra = region_plan
                        .search_result
                        .winning_region_alternative(rep.region_idx);
                    std::ptr::eq(winning_ra, rep_ra)
                        || (units.len() == rep_ra.launch_units.len()
                            && units.iter().zip(rep_ra.launch_units.iter()).all(|(a, b)| {
                                let sa = &a.launch_payload.physical_spec;
                                let sb = &b.launch_payload.physical_spec;
                                sa.dynamic_barriers_per_cta == sb.dynamic_barriers_per_cta
                                    && sa.instruction_demand.subgroup_barriers
                                        == sb.instruction_demand.subgroup_barriers
                                    && sa
                                        .instruction_demand
                                        .unresolved
                                        .contains(MissingServiceRates::SYMBOLIC_DOMAIN)
                                        == sb
                                            .instruction_demand
                                            .unresolved
                                            .contains(MissingServiceRates::SYMBOLIC_DOMAIN)
                            }))
                });
                let entry_idx = match cached_pos {
                    Some(pos) => pos,
                    None => {
                        let mut region_errors = Vec::new();
                        if lowered.len() != units.len() {
                            region_errors.push(BarrierRegionError::LaunchCountMismatch(format!(
                                "BARRIER_COUNT: lowered kernel count ({}) != scheduled launch unit count ({})",
                                lowered.len(),
                                units.len(),
                            )));
                        } else {
                            for (launch_idx, (kernel, unit)) in
                                lowered.iter().zip(units.iter()).enumerate()
                            {
                                let spec = &unit.launch_payload.physical_spec;
                                let allows_unobserved_symbolic = target.device_physics.is_none()
                                    && spec
                                        .instruction_demand
                                        .unresolved
                                        .contains(MissingServiceRates::SYMBOLIC_DOMAIN);
                                match kernel.barrier_sites {
                                    None => {
                                        region_errors.push(BarrierRegionError::Launch {
                                            launch_idx,
                                            reason: "BARRIER_COUNT: generated GPU kernel missing static BarrierSites"
                                                .to_owned(),
                                        });
                                    }
                                    Some(sites) => {
                                        let wg_reconciled = sites
                                            .workgroup_demand(spec.dynamic_barriers_per_cta);
                                        if sites.async_wait != 0
                                            || (wg_reconciled.count().is_none()
                                                && (!allows_unobserved_symbolic
                                                    || spec
                                                        .dynamic_barriers_per_cta
                                                        .count()
                                                        .is_some()))
                                        {
                                            region_errors.push(BarrierRegionError::Launch {
                                                launch_idx,
                                                reason: format!(
                                                    "BARRIER_COUNT: static BarrierSites {sites:?} failed workgroup reconciliation against scheduled dynamic_barriers_per_cta={:?}",
                                                    spec.dynamic_barriers_per_cta,
                                                ),
                                            });
                                        }
                                        let sg_reconciled = sites.subgroup_demand(
                                            spec.instruction_demand.subgroup_barriers,
                                        );
                                        if sg_reconciled.count().is_none()
                                            && (!allows_unobserved_symbolic
                                                || spec
                                                    .instruction_demand
                                                    .subgroup_barriers
                                                    .count()
                                                    .is_some())
                                        {
                                            region_errors.push(BarrierRegionError::Launch {
                                                launch_idx,
                                                reason: format!(
                                                    "SUBGROUP_BARRIER_COUNT: static BarrierSites {sites:?} failed subgroup reconciliation against scheduled subgroup_barriers={:?}",
                                                    spec.instruction_demand.subgroup_barriers,
                                                ),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        bucket.push((index, region_errors));
                        bucket.len() - 1
                    }
                };
                for err in &bucket[entry_idx].1 {
                    match err {
                        BarrierRegionError::LaunchCountMismatch(reason) => {
                            scenario_ok = false;
                            let origin = format!(
                                "{scenario_name}::region[{}]({})",
                                region.region_idx,
                                region.entry_names.join("+")
                            );
                            out.summary
                                .first_failure
                                .get_or_insert_with(|| format!("barrier {origin}: {reason}"));
                            out.failures.push(build_failure(
                                write_dir,
                                cell.name,
                                target,
                                origin,
                                range_str.clone(),
                                reason.clone(),
                                FailureTarget::Composed {
                                    composed: Some(ComposedFailurePayload {
                                        region_idx: Some(region.region_idx),
                                        entry_names: region.entry_names.clone(),
                                        ..scenario.failure(format!("{selection_mode:?}"), "barrier")
                                    }),
                                },
                            ));
                        }
                        BarrierRegionError::Launch { launch_idx, reason } => {
                            if replay_payload
                                .and_then(|p| p.launch_idx)
                                .is_some_and(|idx| idx != *launch_idx)
                            {
                                continue;
                            }
                            scenario_ok = false;
                            let origin = format!(
                                "{scenario_name}::region[{}]({})::launch[{launch_idx}]",
                                region.region_idx,
                                region.entry_names.join("+")
                            );
                            out.summary
                                .first_failure
                                .get_or_insert_with(|| format!("barrier {origin}: {reason}"));
                            out.failures.push(build_failure(
                                write_dir,
                                cell.name,
                                target,
                                origin,
                                range_str.clone(),
                                reason.clone(),
                                FailureTarget::Composed {
                                    composed: Some(ComposedFailurePayload {
                                        region_idx: Some(region.region_idx),
                                        entry_names: region.entry_names.clone(),
                                        launch_idx: Some(*launch_idx),
                                        ..scenario.failure(format!("{selection_mode:?}"), "barrier")
                                    }),
                                },
                            ));
                        }
                    }
                }
            }
        }

        if !target.device_spec.capabilities().matrix_atoms.is_empty() {
            let region_plan = fused_plan.region_plan();
            // Deduplicate per-region MMA ISA verification across identical
            // repeated layers while accumulating metrics and failures for every
            // region in the graph.
            let mut verified_mma: HashMap<
                (u64, &str),
                Vec<(usize, seismic::step::assessment::RegionMmaVerification)>,
            > = HashMap::new();
            for (index, region) in region_plan.regions.iter().enumerate() {
                if replay_payload.is_some_and(|p| p.region_idx != Some(region.region_idx)) {
                    continue;
                }
                let winning_ra = region_plan
                    .search_result
                    .winning_region_alternative(region.region_idx);
                let bucket_key = (
                    region.cache_key.structural_hash(),
                    region.formed.artifact_identity().0.as_str(),
                );
                let bucket = verified_mma.entry(bucket_key).or_default();
                let cached_pos = bucket.iter().position(|&(rep_idx, _)| {
                    let rep = &region_plan.regions[rep_idx];
                    if region.cache_key != rep.cache_key || region.entry_names != rep.entry_names {
                        return false;
                    }
                    let same_formed = Arc::ptr_eq(&region.formed, &rep.formed)
                        || (Arc::ptr_eq(
                            region.formed.prepared().artifact(),
                            rep.formed.prepared().artifact(),
                        ) && region.formed.artifact_identity()
                            == rep.formed.artifact_identity());
                    if !same_formed {
                        return false;
                    }
                    let rep_ra = region_plan
                        .search_result
                        .winning_region_alternative(rep.region_idx);
                    std::ptr::eq(winning_ra, rep_ra)
                        || (winning_ra.alternative.payload == rep_ra.alternative.payload
                            && winning_ra.origin_sub_dags.len() == rep_ra.origin_sub_dags.len()
                            && winning_ra
                                .origin_sub_dags
                                .iter()
                                .zip(&rep_ra.origin_sub_dags)
                                .all(|(a, b)| {
                                    a.origin == b.origin
                                        && a.launch_indices == b.launch_indices
                                        && a.alternative.payload == b.alternative.payload
                                })
                            && winning_ra.launch_units.len() == rep_ra.launch_units.len()
                            && winning_ra
                                .launch_units
                                .iter()
                                .zip(&rep_ra.launch_units)
                                .all(|(a, b)| {
                                    a.launch_index == b.launch_index
                                        && a.owned_origins == b.owned_origins
                                        && a.diagnostic_label == b.diagnostic_label
                                        && a.payload == b.payload
                                }))
                });
                let entry_idx = match cached_pos {
                    Some(pos) => pos,
                    None => {
                        let mma = region_plan
                            .region_mma_verification(index, scenario.is_prefill())
                            .expect("index belongs to this region plan");
                        bucket.push((index, mma));
                        bucket.len() - 1
                    }
                };
                let mma = &bucket[entry_idx].1;
                out.summary.mma_checked += mma.launches_checked;
                out.summary.mma_failed += mma.launches_failed;
                out.summary.mma_origins_checked += mma.origins_checked;
                out.summary.mma_origins_failed += mma.origins_failed;
                out.summary.mma_candidate_gemm += mma.candidate_gemm_origins;
                out.summary.mma_emitted_gemm += mma.emitted_gemm_origins;
                out.summary.mma_exact_gemm += mma.exact_gemm_origins;
                out.summary.mma_candidate_fa2 += mma.candidate_fa2_origins;
                out.summary.mma_emitted_fa2 += mma.emitted_fa2_origins;
                scenario_mma_gemm += mma.emitted_gemm_origins;
                scenario_mma_fa2 += mma.emitted_fa2_origins;
                for (launch_idx, reason) in &mma.errors {
                    if replay_payload
                        .and_then(|p| p.launch_idx)
                        .is_some_and(|idx| idx != *launch_idx)
                    {
                        continue;
                    }
                    scenario_ok = false;
                    let origin = format!(
                        "{scenario_name}::region[{}]({})::launch[{launch_idx}]",
                        region.region_idx,
                        region.entry_names.join("+")
                    );
                    out.summary
                        .first_failure
                        .get_or_insert_with(|| format!("mma {origin}: {reason}"));
                    out.failures.push(build_failure(
                        write_dir,
                        cell.name,
                        target,
                        origin,
                        range_str.clone(),
                        reason.clone(),
                        FailureTarget::ComposedMma {
                            composed: ComposedFailurePayload {
                                region_idx: Some(region.region_idx),
                                entry_names: region.entry_names.clone(),
                                launch_idx: Some(*launch_idx),
                                ..scenario.failure(format!("{selection_mode:?}"), "mma")
                            },
                        },
                    ));
                }
            }
        }
        out.bind_ns += bind_t0.elapsed().as_nanos();

        if scenario_ok {
            out.summary.composed_passed += 1;
            if target.device_physics.is_some()
                && (out.step_compute.is_none()
                    || matches!(row_class, RowClass::Decode { segments: 1 }))
            {
                let search_result = &fused_plan.region_plan().search_result;
                let mut matrix_flops = 0u128;
                let mut vector_flops = 0u128;
                for node in &search_result.winning_dag.nodes {
                    let m = node.launch.compute.matrix_ops();
                    if m.is_finite() && m > 0.0 {
                        matrix_flops = matrix_flops.saturating_add(m.round() as u128);
                    }
                    let v = node.launch.compute.vector_fp32_ops();
                    if v.is_finite() && v > 0.0 {
                        vector_flops = vector_flops.saturating_add(v.round() as u128);
                    }
                }
                let predicted_step_ms = search_result
                    .winning_cost
                    .predicted_us()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(|us| us / 1000.0);
                out.step_compute = Some((
                    scenario_name.to_owned(),
                    matrix_flops,
                    vector_flops,
                    predicted_step_ms,
                ));
            }
        } else {
            out.summary.composed_failed += 1;
        }
        out.summary.scenarios.push(ScenarioSummary {
            scenario: scenario_name.to_owned(),
            passed: scenario_ok,
            regions: region_count,
            launches: scenario_launches,
            mma_emitted_gemm: scenario_mma_gemm,
            mma_emitted_fa2: scenario_mma_fa2,
            plan_digest,
            entry_families: scenario_entry_families,
        });
        drop(compiled_plan);
        drop(fused_plan);
        let next_same_rows = scenarios
            .get(scenario_idx + 1)
            .is_some_and(|next| next.row_class.rows() == row_class.rows());
        if !next_same_rows {
            region_cache.retain_pinned();
        }
    }
    if replay.is_none()
        && !target.device_spec.capabilities().matrix_atoms.is_empty()
        && out.summary.has_zero_mma_winners()
    {
        let reason = format!(
            "zero MMA winners on prefill MMA candidates (GEMM {}/{} [exact={}], FA2 {}/{})",
            out.summary.mma_emitted_gemm,
            out.summary.mma_candidate_gemm,
            out.summary.mma_exact_gemm,
            out.summary.mma_emitted_fa2,
            out.summary.mma_candidate_fa2,
        );
        out.summary
            .first_failure
            .get_or_insert_with(|| format!("mma-zero-winners: {reason}"));
        out.failures.push(build_failure(
            write_dir,
            cell.name,
            target,
            "prefill::mma-winners".to_owned(),
            "-".to_owned(),
            reason,
            FailureTarget::Composed { composed: None },
        ));
    }
    out
}

/// Replay a captured `CASE.json` through the current compiler, distinguishing
/// `Reproduced`, `Fixed`, `UnrelatedFailure`, and `Missing`.
pub fn replay_case(path: &Path) -> Result<String, String> {
    replay_case_with_options(path, &ReplayOptions::default())
}

/// Targeted pre-work replay of a captured `CASE.json` with optional portable
/// hardware bundle emission (`--emit-bundle <dir>`) and launch/code diffing
/// (`--diff <before.json>`).
///
/// Replay uses the same plan, formation, binding and warm preparation as a fleet run.
pub fn replay_case_with_options(path: &Path, opts: &ReplayOptions) -> Result<String, String> {
    let t0 = Instant::now();
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let case: OfflineFailureCase = serde_json::from_str(&text)
        .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
    let backend = backend_of_device_spec(&case.device_spec);
    let device_physics = case
        .calibration
        .clone()
        .map(|record| {
            case.device_spec
                .restore_calibration(record)
                .map(Arc::new)
                .map_err(|e| format!("failed to restore calibration from {}: {e}", path.display()))
        })
        .transpose()?;
    let target = OfflineBackendTarget {
        name: case.backend.clone(),
        backend,
        device_spec: case.device_spec.clone(),
        device_physics,
    };
    if case.version != 1 {
        return Err(format!("unsupported failure case version {}", case.version));
    }

    // Load ONLY the single catalog model named in CASE.json.
    let models = load_catalog_models(&[case.model.clone()])?;
    let model = models
        .into_iter()
        .find(|m| m.name == case.model)
        .ok_or_else(|| {
            format!(
                "REPLAY [Missing]: model `{}` not found in catalog\n",
                case.model
            )
        })?;

    let plan = match plan_cell(&model, &target, None) {
        Ok(plan) => plan,
        Err(failure) => {
            return finish_replay_outcome(
                &case,
                t0.elapsed().as_millis() as u64,
                Some((
                    &failure.consumer,
                    &failure.origin,
                    &failure.range,
                    failure.reason,
                )),
                true,
                None,
                &[],
                opts,
            )
        }
    };

    let floor_line = match (target.device_physics.as_deref(), plan.load.weight_bytes()) {
        (Some(physics), Ok(dram_bytes)) => format!(
            "Weight traffic estimate (loaded_weights={dram_bytes} B): {}\n",
            estimated_weight_floor(physics, dram_bytes, None).format_compact(),
        ),
        (None, Ok(dram_bytes)) => format!(
            "Weight traffic estimate (loaded_weights={dram_bytes} B) unavailable (no envelope or calibration)\n"
        ),
        (_, Err(_)) => "Weight traffic unavailable\n".to_owned(),
    };
    let append_floor = |res: Result<String, String>| match res {
        Ok(mut s) => {
            s.push_str(&floor_line);
            Ok(s)
        }
        Err(mut e) => {
            e.push_str(&floor_line);
            Err(e)
        }
    };

    let out = match &case.target {
        FailureTarget::Plan => ComposedCellOutcome {
            covered: true,
            ..Default::default()
        },
        _ => verify_cell(
            &OfflineHost::open()?,
            plan.view(&model),
            &target,
            None,
            Some((&case, opts)),
            None,
        ),
    };
    let observed = out
        .failures
        .iter()
        .find(|f| {
            f.consumer == case.target.consumer() && f.origin == case.origin && f.range == case.range
        })
        .or_else(|| out.failures.first())
        .map(|f| {
            (
                f.consumer.as_str(),
                f.origin.as_str(),
                f.range.as_str(),
                f.reason.clone(),
            )
        });
    let (bundle, shaders) = match out.bundle {
        Some((bundle, shaders)) => (Some(bundle), shaders),
        None => (None, Vec::new()),
    };
    append_floor(finish_replay_outcome(
        &case,
        t0.elapsed().as_millis() as u64,
        observed,
        out.covered,
        bundle,
        &shaders,
        opts,
    ))
}

impl ComposedFailurePayload {
    fn resolve_scenario(&self) -> Option<&'static ComposedScenario> {
        // Earlier cases may omit the scenario name. Row count alone cannot
        // distinguish single-segment and packed multi-segment prefill.
        let mut candidates = COMPOSED_SCENARIOS.iter().filter(|s| s.matches(self));
        let unique = candidates.next()?;
        candidates.next().is_none().then_some(unique)
    }

    fn select_nodes(&self, step: &FusedStepPlan) -> Option<BTreeSet<StepNodeId>> {
        let node = match (self.node_id, self.region_idx) {
            (Some(index), None) => {
                let id = StepNodeId(index.try_into().ok()?);
                step.graph().node(id)?;
                id
            }
            (None, Some(index)) => {
                let region = step.region_plan().regions.get(index)?;
                if self.launch_idx.is_some_and(|launch| {
                    launch >= region.kernel_launch_count()
                }) || region.region_idx != index
                    || (!self.entry_names.is_empty() && self.entry_names != region.entry_names)
                {
                    return None;
                }
                *step.region_step_nodes().get(index)?
            }
            (Some(_), Some(_)) => return None,
            (None, None) => return Some(step.graph().topo_order().iter().copied().collect()),
        };
        Some(collect_dependency_chain(step.graph(), node))
    }
}

fn collect_dependency_chain(
    graph: &ComposedStepGraph,
    target: StepNodeId,
) -> BTreeSet<StepNodeId> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![target];
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        if let Some(node) = graph.node(nid) {
            for &pred in &node.predecessors {
                if !visited.contains(&pred) {
                    stack.push(pred);
                }
            }
        }
    }
    visited
}

fn write_replay_bundle(
    dir: &Path,
    bundle: &ReplayBundleV1,
    shaders: &[(String, EmittedShaderPayload)],
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create bundle dir {}: {e}", dir.display()))?;
    for (filename, payload) in shaders {
        let shader_path = dir.join(filename);
        std::fs::write(&shader_path, payload.as_bytes())
            .map_err(|e| format!("failed to write shader {}: {e}", shader_path.display()))?;
    }
    let bundle_path = dir.join("bundle.json");
    let json = serde_json::to_string_pretty(bundle)
        .map_err(|e| format!("failed to serialize bundle.json: {e}"))?;
    std::fs::write(&bundle_path, json)
        .map_err(|e| format!("failed to write {}: {e}", bundle_path.display()))?;
    Ok(bundle_path)
}

fn format_bundle_diff(
    before_path: &Path,
    after: &ReplayBundleV1,
    after_shaders: &[(String, EmittedShaderPayload)],
) -> Result<String, String> {
    let text = std::fs::read_to_string(before_path)
        .map_err(|e| format!("failed to read --diff file {}: {e}", before_path.display()))?;
    let before: ReplayBundleV1 = serde_json::from_str(&text).map_err(|e| {
        format!(
            "failed to parse --diff bundle {}: {e}",
            before_path.display()
        )
    })?;
    let before_dir = before_path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = String::new();
    out.push_str(&format!(
        "\nDiff vs {} (launches: {} -> {}):\n",
        before_path.display(),
        before.launches.len(),
        after.launches.len(),
    ));
    let mut diffs = 0usize;
    let max_len = before.launches.len().max(after.launches.len());
    for idx in 0..max_len {
        match (before.launches.get(idx), after.launches.get(idx)) {
            (Some(b), Some(a)) => {
                let mut changes = Vec::new();
                if b.entry_name != a.entry_name {
                    changes.push(format!("entry: `{}` -> `{}`", b.entry_name, a.entry_name));
                }
                if b.grid != a.grid {
                    changes.push(format!("grid: {:?} -> {:?}", b.grid, a.grid));
                }
                if b.block != a.block {
                    changes.push(format!("block: {:?} -> {:?}", b.block, a.block));
                }
                if b.smem_bytes != a.smem_bytes {
                    changes.push(format!("smem: {} -> {}", b.smem_bytes, a.smem_bytes));
                }
                if b.subgroup_mode != a.subgroup_mode {
                    changes.push(format!(
                        "subgroup_mode: {:?} -> {:?}",
                        b.subgroup_mode, a.subgroup_mode
                    ));
                }
                if b.scalar_words != a.scalar_words {
                    changes.push(format!(
                        "scalar_words: {:?} -> {:?}",
                        b.scalar_words, a.scalar_words
                    ));
                }
                if b.buffers.len() != a.buffers.len() {
                    changes.push(format!(
                        "buffers: {} -> {}",
                        b.buffers.len(),
                        a.buffers.len()
                    ));
                }
                if b.shader_sha256 != a.shader_sha256 {
                    let b_sha = b.shader_sha256.as_deref().unwrap_or("");
                    let a_sha = a.shader_sha256.as_deref().unwrap_or("");
                    changes.push(format!(
                        "shader_sha256: {}.. -> {}..",
                        &b_sha[..12.min(b_sha.len())],
                        &a_sha[..12.min(a_sha.len())]
                    ));
                }
                if !changes.is_empty() {
                    diffs += 1;
                    out.push_str(&format!(
                        "  launch[{idx}] ({}): {}\n",
                        a.entry_name,
                        changes.join(", ")
                    ));
                    if b.shader_sha256 != a.shader_sha256 {
                        if let (Ok(before_src), Some((_, after_payload))) = (
                            std::fs::read_to_string(before_dir.join(&b.shader_file)),
                            after_shaders.get(idx),
                        ) {
                            if let Some(after_src) = after_payload.as_text() {
                                out.push_str(&format_text_diff_excerpt(&before_src, after_src, 24));
                            }
                        }
                    }
                }
            }
            (Some(b), None) => {
                diffs += 1;
                out.push_str(&format!("  launch[{idx}]: REMOVED `{}`\n", b.entry_name));
            }
            (None, Some(a)) => {
                diffs += 1;
                out.push_str(&format!("  launch[{idx}]: ADDED `{}`\n", a.entry_name));
            }
            (None, None) => {}
        }
    }
    if diffs == 0 {
        out.push_str("  (identical launch plans and emitted shaders)\n");
    }
    Ok(out)
}

fn format_text_diff_excerpt(before: &str, after: &str, max_lines: usize) -> String {
    let b_lines: Vec<&str> = before.lines().collect();
    let a_lines: Vec<&str> = after.lines().collect();
    let mut out = String::new();
    let mut shown = 0usize;
    let max_n = b_lines.len().max(a_lines.len());
    for i in 0..max_n {
        let bl = b_lines.get(i).copied();
        let al = a_lines.get(i).copied();
        if bl != al {
            if let Some(l) = bl {
                out.push_str(&format!("    -L{}: {l}\n", i + 1));
                shown += 1;
            }
            if let Some(l) = al {
                out.push_str(&format!("    +L{}: {l}\n", i + 1));
                shown += 1;
            }
            if shown >= max_lines {
                out.push_str("    ... (diff truncated)\n");
                break;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn finish_replay_outcome(
    case: &OfflineFailureCase,
    elapsed_ms: u64,
    observed_failure: Option<(&str, &str, &str, String)>,
    covered: bool,
    bundle: Option<ReplayBundleV1>,
    shaders: &[(String, EmittedShaderPayload)],
    opts: &ReplayOptions,
) -> Result<String, String> {
    let mut extra = String::new();
    if let (Some(ref dir), Some(ref b)) = (&opts.emit_bundle_dir, &bundle) {
        let bundle_path = write_replay_bundle(dir, b, shaders)?;
        extra.push_str(&format!(
            "Bundle emitted: {} ({} launches, {} shader files, {} warm-rebind offsets)\n",
            bundle_path.display(),
            b.launches.len(),
            shaders.len(),
            b.warm_rebind_offsets.len(),
        ));
    }
    if let (Some(ref before_path), Some(ref b)) = (&opts.diff_before_path, &bundle) {
        extra.push_str(&format_bundle_diff(before_path, b, shaders)?);
    }

    if let Some((consumer, origin, range, reason)) = observed_failure {
        let same_target =
            consumer == case.target.consumer() && origin == case.origin && range == case.range;
        if same_target && reason == case.reason {
            return Err(format!(
                "REPLAY [Reproduced] ({elapsed_ms} ms): `{}` [{}] on `{}` ({}) still fails with the same reason:\n  {}\n{extra}",
                case.origin, case.range, case.backend, case.model, reason
            ));
        }
        return Err(format!(
            "REPLAY [UnrelatedFailure] ({elapsed_ms} ms): `{}` [{}] on `{}` ({}) failed differently:\n  expected: {} ({} [{}])\n  actual:   {} ({} [{}])\n{extra}",
            case.origin,
            case.range,
            case.backend,
            case.model,
            case.reason,
            case.origin,
            case.range,
            reason,
            origin,
            range
        ));
    }

    if !covered {
        return Err(format!(
            "REPLAY [Missing] ({elapsed_ms} ms): target ({}, {}, {}, {}) was not found during targeted replay!\n{extra}",
            case.target.consumer(), case.model, case.backend, case.origin
        ));
    }

    Ok(format!(
        "REPLAY [Fixed] ({elapsed_ms} ms): `{}` [{}] on `{}` ({}) now passes cleanly under the current compiler.\n{extra}",
        case.origin, case.range, case.backend, case.model
    ))
}

fn compute_offline_step_floor(
    physics: &seismic::DevicePhysics,
    dram_bytes: u64,
    step_compute: Option<&(String, u128, u128, Option<f64>)>,
    measured_step_ms: Option<(f64, f64)>,
) -> Option<OfflineStepFloorSummary> {
    let (scenario, matrix_flops, vector_flops, predicted_step_ms) = step_compute?;
    let mem_peak_gb_s = physics
        .memory()
        .curve()
        .observations()
        .iter()
        .flat_map(|o| o.samples_bytes_per_ns())
        .reduce(f64::max)
        .filter(|v| v.is_finite() && *v > 0.0);
    let vector_peak_tflop_s =
        Some(physics.vector_f32_samples().hi() / 1000.0).filter(|v| v.is_finite() && *v > 0.0);
    let matrix_peak_tflop_s = physics
        .matrices()
        .iter()
        .map(|m| m.ops_per_ns.hi() / 1000.0)
        .reduce(f64::max)
        .filter(|v| v.is_finite() && *v > 0.0);
    let mut scratch = seismic::TracedWork::default();
    let reads = if dram_bytes > 0 {
        vec![(1u64, 0u64, dram_bytes)]
    } else {
        Vec::new()
    };
    scratch.record_step_external_boundary(&reads, &[], 0, 0);
    let assumption =
        "observed device peak probe envelope over resident model weights and scheduled step FLOPs";
    if let Some((measured_ms, delta_ms)) = measured_step_ms {
        let eval = seismic::TracedWork::evaluate_whole_step_semantic_floor(
            &scratch.step_external_reads,
            &scratch.step_external_writes,
            *matrix_flops,
            *vector_flops,
            mem_peak_gb_s,
            matrix_peak_tflop_s,
            vector_peak_tflop_s,
            false,
            assumption,
            true,
            measured_ms * 1000.0,
            delta_ms * 1000.0,
        )
        .ok()?;
        Some(OfflineStepFloorSummary {
            scenario: scenario.clone(),
            step_floor_ms: eval.floor.step_floor_us / 1000.0,
            dominant_axis: eval.floor.dominant_axis_label().to_owned(),
            scope: eval.floor.scope_label().to_owned(),
            compulsory_external_read_bytes: u64::try_from(eval.floor.compulsory_external_read_bytes)
                .unwrap_or(u64::MAX),
            compulsory_matrix_flops: u64::try_from(*matrix_flops).unwrap_or(u64::MAX),
            compulsory_vector_flops: u64::try_from(*vector_flops).unwrap_or(u64::MAX),
            predicted_step_ms: *predicted_step_ms,
            step_floor_fraction: Some(eval.step_floor_fraction),
            step_floor_falsified: eval.falsified,
        })
    } else {
        let floor = seismic::TracedWork::compute_whole_step_semantic_floor(
            &scratch.step_external_reads,
            &scratch.step_external_writes,
            *matrix_flops,
            *vector_flops,
            mem_peak_gb_s,
            matrix_peak_tflop_s,
            vector_peak_tflop_s,
            false,
            assumption,
            true,
        )
        .ok()?;
        Some(OfflineStepFloorSummary {
            scenario: scenario.clone(),
            step_floor_ms: floor.step_floor_us / 1000.0,
            dominant_axis: floor.dominant_axis_label().to_owned(),
            scope: floor.scope_label().to_owned(),
            compulsory_external_read_bytes: u64::try_from(floor.compulsory_external_read_bytes)
                .unwrap_or(u64::MAX),
            compulsory_matrix_flops: u64::try_from(*matrix_flops).unwrap_or(u64::MAX),
            compulsory_vector_flops: u64::try_from(*vector_flops).unwrap_or(u64::MAX),
            predicted_step_ms: *predicted_step_ms,
            step_floor_fraction: None,
            step_floor_falsified: false,
        })
    }
}

fn compute_case_id(case: &OfflineFailureCase) -> String {
    use sha2::{Digest, Sha256};
    // Include the saved device profile, scenario, region and failure stage.
    // Equal diagnostics can arise from distinct plans.
    let digest = Sha256::digest(serde_json::to_vec(case).expect("serializable replay case"));
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn run_parallel<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], f: F) -> Vec<R> {
    if items.is_empty() {
        return Vec::new();
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(items.len())
        .max(1);
    if workers == 1 {
        return items.iter().map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<R>>> = (0..items.len())
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= items.len() {
                    break;
                }
                let val = f(&items[idx]);
                *slots[idx].lock().unwrap() = Some(val);
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("every job populated"))
        .collect()
}

fn unbounded_charges(device: &Device) -> Charges {
    let tally = Arc::new(seismic::memory::Tally::unbounded(
        seismic::StoreIdentity::HostRam,
    ));
    device.charges_in(seismic::Contract::Shared, tally)
}

#[allow(clippy::type_complexity)]
fn materialize_cpu_bindings_for_model(
    charges: &Charges,
    decoder: &Decoder,
    state_plan: &crate::StateResourcePlan,
    load: &ModelLoadPlan,
) -> Result<
    (
        TargetWeights,
        StateBindings,
        Vec<Option<RotaryBuffers>>,
        Vec<Option<crate::programs::decoder::NGramBuffers>>,
        HashMap<u64, WeightTensorRefMeta>,
    ),
    String,
> {
    let (weights, rotary, ngram_tables, weight_refs) =
        materialize_cpu_weights_for_model(charges, decoder, load)?;
    let target_state = state_plan.target_state();
    let granule = target_state
        .recurrent_granule
        .unwrap_or(target_state.granule)
        .max(target_state.granule)
        .max(4096);
    let pool = seismic::Pool::open(
        &seismic::PoolCharges::one(charges),
        seismic::Contract::Shared,
        granule,
        granule,
    )
    .map_err(|e| format!("Pool::open: {e}"))?;
    let (store, _) = StateStore::new(
        charges,
        pool,
        target_state.context_rows.min(2048).max(64),
        target_state.max_advance.min(512).max(16),
        target_state.history.clone(),
        target_state.recurrent_components.clone(),
        BankCapacity {
            active: 4,
            in_flight: 4,
            retained: 0,
        },
    )
    .map_err(|e| format!("StateStore::new: {e}"))?;
    let state_bindings = StateBindings::bind_store(state_plan, &store)?;
    Ok((weights, state_bindings, rotary, ngram_tables, weight_refs))
}

#[allow(clippy::type_complexity)]
fn materialize_cpu_weights_for_model(
    charges: &Charges,
    decoder: &Decoder,
    load: &ModelLoadPlan,
) -> Result<
    (
        TargetWeights,
        Vec<Option<RotaryBuffers>>,
        Vec<Option<crate::programs::decoder::NGramBuffers>>,
        HashMap<u64, WeightTensorRefMeta>,
    ),
    String,
> {
    let mut next_id = WEIGHT_ALLOC_ID_BASE;
    let mut weight_refs: HashMap<u64, WeightTensorRefMeta> = HashMap::new();
    // Share one zeroed CPU tensor allocation per unique `(Element, shape)` so
    // full-depth catalog models use minimal host RAM while every weight binding
    // receives its own unique `allocation_id`.
    let mut shared_tensors: HashMap<(Element, Vec<u64>), Tensor> = HashMap::new();
    let mut alloc_weight = |elem: Element,
                            shape: &[u64],
                            scale_extent: Option<u64>,
                            bound: u64|
     -> Result<WeightBinding, String> {
        let key = (elem, shape.to_vec());
        let values = if let Some(t) = shared_tensors.get(&key) {
            t.clone()
        } else {
            let t = Tensor::zeros(charges, elem, shape)
                .map_err(|e| format!("alloc weight ({elem:?}, {shape:?}): {e}"))?;
            shared_tensors.insert(key, t.clone());
            t
        };
        let scale_t = match scale_extent {
            Some(ext) => {
                let se = Element::f32();
                let ss = vec![ext];
                let skey = (se, ss.clone());
                if let Some(t) = shared_tensors.get(&skey) {
                    Some(t.clone())
                } else {
                    let t = Tensor::zeros(charges, se, &ss)
                        .map_err(|e| format!("alloc scale ([{ext}]): {e}"))?;
                    shared_tensors.insert(skey, t.clone());
                    Some(t)
                }
            }
            None => None,
        };
        let bound_t = if bound > 0 {
            let bkey = (Element::f32(), vec![bound]);
            if let Some(t) = shared_tensors.get(&bkey) {
                Some(t.clone())
            } else {
                let t = Tensor::zeros(charges, Element::f32(), &[bound])
                    .map_err(|e| format!("alloc bound ([{bound}]): {e}"))?;
                shared_tensors.insert(bkey, t.clone());
                Some(t)
            }
        } else {
            None
        };
        Ok(WeightBinding::from_tensors(
            &values,
            scale_t.as_ref(),
            bound_t.as_ref(),
            &mut next_id,
        ))
    };

    let mut by_role: HashMap<WeightRole, &crate::WeightPlan> = HashMap::new();
    for wp in load.weights() {
        by_role.insert(wp.role, wp);
    }

    let emb_wp = by_role
        .get(&WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Embedding,
        })
        .ok_or_else(|| "missing Embedding weight in ModelLoadPlan".to_owned())?;
    let embedding = alloc_weight(
        emb_wp.resident,
        &emb_wp.shape,
        emb_wp.scale.as_ref().map(|s| s.extent),
        emb_wp.bound,
    )?;
    let embedding_table = EmbeddingTable::Whole;

    let entry_norm = if let Some(wp) = by_role.get(&WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::EntryNorm,
    }) {
        Some(alloc_weight(
            wp.resident,
            &wp.shape,
            wp.scale.as_ref().map(|s| s.extent),
            wp.bound,
        )?)
    } else {
        None
    };

    let output_norm = if let Some(wp) = by_role.get(&WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::OutputNorm,
    }) {
        Some(alloc_weight(
            wp.resident,
            &wp.shape,
            wp.scale.as_ref().map(|s| s.extent),
            wp.bound,
        )?)
    } else {
        None
    };

    let mut sublayers = HashMap::new();
    let mut block_roles: Vec<Vec<WeightRole>> = vec![Vec::new(); decoder.blocks.len()];
    for wp in load.weights() {
        match wp.role.scope {
            WeightScope::TargetSublayer(SublayerIndex { block, .. })
            | WeightScope::TargetBranch {
                sublayer: SublayerIndex { block, .. },
                ..
            } => {
                let bidx = block as usize;
                if bidx < block_roles.len() {
                    let binding = alloc_weight(
                        wp.resident,
                        &wp.shape,
                        wp.scale.as_ref().map(|s| s.extent),
                        wp.bound,
                    )?;
                    sublayers.insert(wp.role, binding);
                    block_roles[bidx].push(wp.role);
                }
            }
            WeightScope::Target
                if !matches!(
                    wp.role.kind,
                    WeightKind::Embedding
                        | WeightKind::OutputNorm
                        | WeightKind::Output
                        | WeightKind::OutputPlane(_)
                ) =>
            {
                let binding = alloc_weight(
                    wp.resident,
                    &wp.shape,
                    wp.scale.as_ref().map(|s| s.extent),
                    wp.bound,
                )?;
                sublayers.insert(wp.role, binding);
            }
            _ => {}
        }
    }
    let blocks = block_roles
        .into_iter()
        .enumerate()
        .map(|(block, mut roles)| {
            roles.sort_by_key(|r| format!("{r:?}"));
            BlockWeightIndex { block, roles }
        })
        .collect();

    let progressive_planes = ProgressivePlane::ALL
        .into_iter()
        .map(|plane| {
            by_role
                .get(&WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::OutputPlane(plane),
                })
                .copied()
        })
        .collect::<Option<Vec<_>>>();
    let output = if let Some(planes) = progressive_planes {
        let [top_wp, next_wp, rest_wp, scales_wp, radius_wp] = planes
            .try_into()
            .map_err(|_| "expected 5 progressive output planes".to_owned())?;
        OutputWeights::Progressive {
            top: alloc_weight(
                top_wp.resident,
                &top_wp.shape,
                top_wp.scale.as_ref().map(|s| s.extent),
                top_wp.bound,
            )?,
            next: alloc_weight(
                next_wp.resident,
                &next_wp.shape,
                next_wp.scale.as_ref().map(|s| s.extent),
                next_wp.bound,
            )?,
            rest: alloc_weight(
                rest_wp.resident,
                &rest_wp.shape,
                rest_wp.scale.as_ref().map(|s| s.extent),
                rest_wp.bound,
            )?,
            scales: alloc_weight(
                scales_wp.resident,
                &scales_wp.shape,
                scales_wp.scale.as_ref().map(|s| s.extent),
                scales_wp.bound,
            )?,
            radius: alloc_weight(
                radius_wp.resident,
                &radius_wp.shape,
                radius_wp.scale.as_ref().map(|s| s.extent),
                radius_wp.bound,
            )?,
        }
    } else {
        let output_wp = by_role
            .get(&WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            })
            .unwrap_or(emb_wp);
        let output_binding = alloc_weight(
            output_wp.resident,
            &output_wp.shape,
            output_wp.scale.as_ref().map(|s| s.extent),
            output_wp.bound,
        )?;
        OutputWeights::Packed(output_binding)
    };

    // Populate zero-copy reshaped stream views via the single production builder.
    let stream_views = TargetWeights::build_stream_views(&sublayers, decoder);

    let weights = TargetWeights {
        embedding,
        embedding_table,
        entry_norm,
        blocks,
        sublayers,
        output_norm,
        output,
        stream_views,
        total_weight_bytes: 0,
    };

    let rotary = RotaryBuffers::for_decoder(charges, decoder)
        .map_err(|e| format!("RotaryBuffers::for_decoder: {e}"))?;
    let ngram_tables = vec![None; decoder.blocks.len()];

    // Populate deterministic weight tensor metadata keyed by storage allocation identity
    // (zero raw pointers, zero embedded multi-GB weights).
    for wp in load.weights() {
        let key = (wp.resident, wp.shape.clone());
        if let Some(t) = shared_tensors.get(&key) {
            let alloc_id = t.observe_storage().identity();
            weight_refs
                .entry(alloc_id)
                .or_insert_with(|| WeightTensorRefMeta {
                    tensor_name: wp.descriptor.name.clone(),
                    role: format!("{:?}", wp.role),
                    shape: wp.shape.clone(),
                    dtype: format!("{:?}", wp.resident),
                });
        }
    }

    Ok((weights, rotary, ngram_tables, weight_refs))
}

fn maybe_write_case(dir: Option<&Path>, case: &OfflineFailureCase) -> Option<String> {
    let dir = dir?;
    if std::fs::create_dir_all(dir).is_err() {
        return None;
    }
    let hex = compute_case_id(case);
    let prefix: String = format!("{}_{}", case.target.consumer(), case.backend)
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{prefix}_{hex}.json"));
    let json = serde_json::to_string_pretty(case).ok()?;
    std::fs::write(&path, json).ok()?;
    Some(path.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_case_preserves_scenario_and_launch_identity() {
        let target = cuda_sm120_target();
        let scenario = COMPOSED_SCENARIOS
            .iter()
            .find(|s| s.name == "prefill_m512_s4_none")
            .unwrap();
        let mut case = OfflineFailureCase {
            version: 1,
            model: "model".into(),
            backend: target.name,
            device_spec: target.device_spec,
            calibration: None,
            origin: "prefill_m512_s4_none::region[3](project)::launch[1]".into(),
            range: scenario.range_label(),
            reason: "missing MMA".into(),
            target: FailureTarget::ComposedMma {
                composed: ComposedFailurePayload {
                    region_idx: Some(3),
                    entry_names: vec!["project".into()],
                    launch_idx: Some(1),
                    ..scenario.failure("None".into(), "mma")
                },
            },
        };
        let mut json = serde_json::to_value(&case).unwrap();
        assert_eq!(json["consumer"], "composed-mma");
        let saved: OfflineFailureCase = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(compute_case_id(&case), compute_case_id(&saved));
        let payload = saved.target.payload().unwrap();
        assert_eq!(payload.resolve_scenario().unwrap().name, scenario.name);
        assert_eq!(payload.region_idx, Some(3));
        assert_eq!(payload.entry_names, ["project"]);
        assert_eq!(payload.launch_idx, Some(1));
        let FailureTarget::ComposedMma { composed } = &mut case.target else {
            unreachable!()
        };
        composed.launch_idx = Some(2);
        assert_ne!(compute_case_id(&case), compute_case_id(&saved));
        let mut ambiguous = payload.clone();
        ambiguous.scenario = None;
        assert!(ambiguous.resolve_scenario().is_none());
        json["consumer"] = "native".into();
        assert!(serde_json::from_value::<OfflineFailureCase>(json).is_err());
    }

    #[test]
    fn replay_bundle_roundtrip_strided_offsets_scalars_metadata_and_precision() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "magnitude_offline_verify_bundle_rt_{}_{}",
            std::process::id(),
            unique
        ));

        let k0_src = r#"
#include <stdint.h>
void stage0_strided_to_scratch(const uint64_t *bufs, const uint64_t *words,
                               uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x) {
    (void)cta_y; (void)cta_z; (void)block_x;
    const float *x = (const float *)(uintptr_t)bufs[0];
    const float *w = (const float *)(uintptr_t)bufs[1];
    float *scratch = (float *)(uintptr_t)bufs[2];
    uint32_t n = (uint32_t)words[0];
    float scale = 0.0f;
    uint32_t scale_bits = (uint32_t)words[1];
    __builtin_memcpy(&scale, &scale_bits, sizeof(float));
    if (cta_x < n) {
        scratch[cta_x] = x[cta_x] * w[cta_x] + scale;
    }
}
"#;
        let k1_src = r#"
#include <stdint.h>
void stage1_scratch_to_out(const uint64_t *bufs, const uint64_t *words,
                           uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x) {
    (void)cta_y; (void)cta_z; (void)block_x;
    const float *x_base = (const float *)(uintptr_t)bufs[0];
    const float *scratch = (const float *)(uintptr_t)bufs[1];
    float *out = (float *)(uintptr_t)bufs[2];
    uint32_t n = (uint32_t)words[0];
    uint64_t bias_int = words[1];
    if (cta_x < n) {
        out[cta_x] = scratch[cta_x] + x_base[cta_x] + (float)bias_int;
    }
}
"#;

        let mut alias_map = HashMap::new();
        let mut weight_refs = HashMap::new();
        weight_refs.insert(
            2002u64,
            WeightTensorRefMeta {
                tensor_name: "blk.0.attn_q.weight".to_owned(),
                role: "attention_q".to_owned(),
                shape: vec![2, 4],
                dtype: "f32".to_owned(),
            },
        );

        // Launch 0: strided non-zero-offset input view (alloc 1001 @ +256B), weight (alloc 2002),
        // and aliased scratch slab slot (offset 256B).
        let slots_l0 = vec![
            VerifiedOfflineBufferSlot {
                ordinal: 0,
                name: "x_strided_slice".to_owned(),
                allocation_id: Some(1001),
                byte_offset: 256,
                byte_len: 32,
                shape: vec![2, 4],
                strides: vec![8, 1],
                dtype: "f32".to_owned(),
                mutable: false,
                is_scratch: false,
            },
            VerifiedOfflineBufferSlot {
                ordinal: 1,
                name: "q_weight".to_owned(),
                allocation_id: Some(2002),
                byte_offset: 0,
                byte_len: 32,
                shape: vec![2, 4],
                strides: vec![4, 1],
                dtype: "f32".to_owned(),
                mutable: false,
                is_scratch: false,
            },
            VerifiedOfflineBufferSlot {
                ordinal: 2,
                name: "scratch_workspace".to_owned(),
                allocation_id: None,
                byte_offset: 256,
                byte_len: 32,
                shape: Vec::new(),
                strides: Vec::new(),
                dtype: "u8".to_owned(),
                mutable: true,
                is_scratch: true,
            },
        ];

        // Launch 1: distinct arguments — base view of alloc 1001 @ 0B, same aliased scratch slot,
        // and mutable output (alloc 3003).
        let slots_l1 = vec![
            VerifiedOfflineBufferSlot {
                ordinal: 0,
                name: "x_base".to_owned(),
                allocation_id: Some(1001),
                byte_offset: 0,
                byte_len: 32,
                shape: vec![2, 4],
                strides: vec![4, 1],
                dtype: "f32".to_owned(),
                mutable: false,
                is_scratch: false,
            },
            VerifiedOfflineBufferSlot {
                ordinal: 1,
                name: "scratch_workspace".to_owned(),
                allocation_id: None,
                byte_offset: 256,
                byte_len: 32,
                shape: Vec::new(),
                strides: Vec::new(),
                dtype: "u8".to_owned(),
                mutable: true,
                is_scratch: true,
            },
            VerifiedOfflineBufferSlot {
                ordinal: 2,
                name: "out_y".to_owned(),
                allocation_id: Some(3003),
                byte_offset: 0,
                byte_len: 32,
                shape: vec![2, 4],
                strides: vec![4, 1],
                dtype: "f32".to_owned(),
                mutable: true,
                is_scratch: false,
            },
        ];

        let bufs_l0 = build_replay_buffers_from_verified(
            "rt_case_01",
            StepNodeId(7),
            0,
            &slots_l0,
            &mut alias_map,
            &weight_refs,
        );
        let bufs_l1 = build_replay_buffers_from_verified(
            "rt_case_01",
            StepNodeId(7),
            1,
            &slots_l1,
            &mut alias_map,
            &weight_refs,
        );

        let p0 = EmittedShaderPayload::Text(k0_src.to_owned());
        let p1 = EmittedShaderPayload::Text(k1_src.to_owned());
        let sha0 = sha256_hex(p0.as_bytes());
        let sha1 = sha256_hex(p1.as_bytes());
        let target = metal_apple8_target();

        let bundle = ReplayBundleV1 {
            schema_version: REPLAY_BUNDLE_SCHEMA_VERSION_V1,
            backend: ReplayBackend::Cpu,
            case_id: "rt_case_01".to_owned(),
            model: "qwen-unit-test".to_owned(),
            consumer: Some("composed".to_owned()),
            origin: Some("prefill::region[0](stage0+stage1)".to_owned()),
            target_device_spec: Some(target.device_spec.clone()),
            launches: vec![
                ReplayLaunchV1 {
                    check_status_ordinal: None,
                    indirect_command: None,
                    step_node_id: Some(7),
                    step_node_name: Some("fused_q_proj_region".to_owned()),
                    entry_name: "stage0_strided_to_scratch".to_owned(),
                    shader_file: "kernel_0.c".to_owned(),
                    shader_sha256: Some(sha0.clone()),
                    grid: [8, 1, 1],
                    block: [1, 1, 1],
                    smem_bytes: 1024,
                    subgroup_mode: seismic::replay::SubgroupStageMode::Pinned { size: 32, require_full_subgroups: true },
                    disable_fmad: true,
                    require_safe_math: true,
                    arithmetic_provenance: Default::default(),
                    buffers: bufs_l0,
                    scalar_words: vec![8, u64::from(0.25f32.to_bits())],
                    dependencies: vec![],
                    expected_outputs: vec![],
                },
                ReplayLaunchV1 {
                    check_status_ordinal: None,
                    indirect_command: None,
                    step_node_id: Some(7),
                    step_node_name: Some("fused_q_proj_region".to_owned()),
                    entry_name: "stage1_scratch_to_out".to_owned(),
                    shader_file: "kernel_1.c".to_owned(),
                    shader_sha256: Some(sha1.clone()),
                    grid: [8, 1, 1],
                    block: [1, 1, 1],
                    smem_bytes: 0,
                    subgroup_mode: Default::default(),
                    disable_fmad: false,
                    require_safe_math: true,
                    arithmetic_provenance: Default::default(),
                    buffers: bufs_l1,
                    scalar_words: vec![8, 3],
                    dependencies: vec![0],
                    expected_outputs: vec![],
                },
            ],
            cpu_reference: Some(ReplayCpuReferenceV1 {
                enabled: true,
                output_digest_sha256: None,
                rtol: 1e-4,
                atol: 1e-4,
            }),
            warm_rebind_offsets: vec![ReplayWarmRebindOffsetV1 {
                launch_index: 0,
                buffer_index: 0,
                name: "x_strided_slice".to_owned(),
                cold_offset_bytes: 256,
                warm_offset_bytes: 512,
            }],
        };

        let shaders = vec![("kernel_0.c".to_owned(), p0), ("kernel_1.c".to_owned(), p1)];

        // 1. Write via real offline_verify writer and load via real seismic_exec loader.
        let bundle_path =
            write_replay_bundle(&dir, &bundle, &shaders).expect("write_replay_bundle must succeed");
        let loaded = seismic_exec::replay_bundle::load_from_dir(&dir)
            .expect("ReplayBundleV1::load_from_dir must deserialize and validate emitted bundle");
        assert_eq!(loaded, bundle);

        // Verify strided non-zero offset, aliasing across launches, weight metadata, and precision flags.
        assert_eq!(loaded.launches[0].buffers[0].offset_bytes, 256);
        assert_eq!(loaded.launches[0].buffers[0].strides, vec![8, 1]);
        assert_eq!(
            loaded.launches[0].buffers[0].alias_group, loaded.launches[1].buffers[0].alias_group,
            "shared backing allocation 1001 must produce identical alias_group across launches"
        );
        assert_eq!(loaded.launches[0].buffers[1].role, BufferRole::Weight);
        assert!(loaded.launches[0].buffers[1].weight_ref.is_none());
        assert_eq!(
            loaded.launches[0].buffers[1]
                .weight_meta
                .as_ref()
                .map(|m| m.tensor_name.as_str()),
            Some("blk.0.attn_q.weight")
        );
        assert_eq!(loaded.launches[0].buffers[2].role, BufferRole::Scratch);
        assert_eq!(
            loaded.launches[0].buffers[2].alias_group, loaded.launches[1].buffers[1].alias_group,
            "scratch slab slots in the same node must alias across sub-launches"
        );
        assert!(loaded.launches[0].disable_fmad);
        assert!(loaded.launches[0].require_safe_math);
        assert_eq!(loaded.launches[0].subgroup_mode.required_width(), Some(32));
        assert_eq!(
            loaded.launches[0].scalar_words,
            vec![8, u64::from(0.25f32.to_bits())]
        );
        assert_eq!(loaded.launches[1].scalar_words, vec![8, 3]);
        assert_eq!(
            loaded.launches[0].shader_sha256.as_deref(),
            Some(sha0.as_str())
        );
        assert_eq!(
            loaded.launches[1].shader_sha256.as_deref(),
            Some(sha1.as_str())
        );
        assert_eq!(loaded.warm_rebind_offsets.len(), 1);
        assert_eq!(loaded.warm_rebind_offsets[0].cold_offset_bytes, 256);
        assert_eq!(loaded.warm_rebind_offsets[0].warm_offset_bytes, 512);

        // 2. Self-diff via format_bundle_diff must report identical plans.
        let diff = format_bundle_diff(&bundle_path, &loaded, &shaders)
            .expect("format_bundle_diff must parse unified ReplayBundleV1");
        assert!(
            diff.contains("identical launch plans and emitted shaders"),
            "unexpected self-diff: {diff}"
        );

        // 3. Execute end-to-end through production `seismic_exec::replay_bundle::replay_bundle` on CPU.
        // SAFETY: The test owns the C source and its matching capture.
        let report = unsafe {
            seismic_exec::replay_bundle::replay_bundle(
                &dir,
                &seismic_exec::replay_bundle::ReplayOptions {
                    backend_override: Some(ReplayBackend::Cpu),
                    warm_rebind: true,
                },
            )
        }
        .expect("seismic-exec replay_bundle must execute emitted bundle cleanly");
        assert!(
            report.overall_ok,
            "emitted bundle replay failed:\n{}",
            report.format_human()
        );
        assert_eq!(report.passed_launches, 2);
        assert_eq!(report.failed_launches, 0);
        assert_eq!(report.blocked_launches, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_requested_models_supports_exact_catalog_ids_and_fails_closed_per_filter() {
        let comp = |model: &str, role: &str| AnyHeaderComponent {
            model: model.to_owned(),
            role: role.to_owned(),
            repository: "repo".to_owned(),
            revision: "rev".to_owned(),
            path: Some("model.gguf".to_owned()),
            shards: Vec::new(),
        };
        let index = AnyHeaderIndex {
            components: vec![
                comp("lfm3-1.7b:gguf:q8", "target"),
                comp("gemma-4-12b-it-qat:gguf:q4", "target"),
                comp("qwen3.5-4b:gguf:q8", "target"),
                comp("qwen3.6-35b-a3b:gguf:q4", "target"),
                comp("nemotron-3.5-lightning-30b-a3b:gguf:q4", "target"),
                comp("qwen4-35b-a3b:gguf:nvfp4", "target"),
                comp("qwen3.8-flash-next:gguf:q4", "target"),
                comp("vision-only-model:gguf:q4", "projector"),
            ],
        };

        // 1. Exact unpinned catalog IDs resolve cleanly.
        let resolved = resolve_requested_models(
            &index,
            "index.json",
            &[
                "qwen4-35b-a3b:gguf:nvfp4".to_owned(),
                "qwen3.8-flash-next:gguf:q4".to_owned(),
            ],
        )
        .expect("exact unpinned catalog IDs must resolve");
        assert_eq!(
            resolved,
            vec![
                ("qwen4-35b-a3b:gguf:nvfp4".to_owned(), "catalog".to_owned()),
                (
                    "qwen3.8-flash-next:gguf:q4".to_owned(),
                    "catalog".to_owned()
                ),
            ]
        );

        // 2. Pinned family tag + exact pinned ID deduplicates cleanly.
        let deduped = resolve_requested_models(
            &index,
            "index.json",
            &["dense".to_owned(), "gemma-4-12b-it-qat:gguf:q4".to_owned()],
        )
        .expect("pinned tag and exact ID must resolve and dedup");
        assert_eq!(
            deduped,
            vec![("gemma-4-12b-it-qat:gguf:q4".to_owned(), "dense".to_owned())]
        );

        // 3. Individual unmatched filter fails closed even when a sibling filter matches.
        let err = resolve_requested_models(
            &index,
            "index.json",
            &[
                "qwen4-35b-a3b:gguf:nvfp4".to_owned(),
                "does-not-exist:gguf:q4".to_owned(),
                "vision-only-model:gguf:q4".to_owned(),
            ],
        )
        .expect_err("unmatched individual filters must fail closed");
        assert!(
            err.contains("does-not-exist:gguf:q4") && err.contains("vision-only-model:gguf:q4"),
            "error must name every unmatched filter: {err}"
        );
    }

    #[test]
    fn vulkan_rdna3_target_advertises_coopmat_mma_atoms() {
        let target = vulkan_rdna3_target();
        assert_eq!(target.backend, BackendName::Vulkan);
        assert!(
            !target.device_spec.capabilities().matrix_atoms.is_empty(),
            "preset:vulkan-rdna3 must record cooperative_matrix_f16 probe and advertise matrix_atoms"
        );
    }

    #[test]
    fn composed_scenarios_include_padded_multisegment_prefill_with_inactive_tails() {
        let s4 = COMPOSED_SCENARIOS
            .iter()
            .copied()
            .find(|s| {
                matches!(
                    s.row_class,
                    RowClass::Prefill {
                        rows: 512,
                        segments: 4
                    }
                ) && s.actual_rows == 512
            })
            .expect("missing Prefill { rows: 512, segments: 4 }, actual_rows = 512 scenario");
        let s8 = COMPOSED_SCENARIOS
            .iter()
            .copied()
            .find(|s| {
                matches!(
                    s.row_class,
                    RowClass::Prefill {
                        rows: 2048,
                        segments: 8
                    }
                ) && s.actual_rows == 1384
            })
            .expect("missing Prefill { rows: 2048, segments: 8 }, actual_rows = 1384 scenario");

        let data_s4 = ScenarioUploadData::build(s4, 1, true);
        assert_eq!(data_s4.host_tokens.len(), 512);
        assert!(data_s4.host_tokens.iter().all(|&t| t == 0));
        assert_eq!(data_s4.slot_segments, vec![[0, 512], [512, 512]]);

        let data_s8 = ScenarioUploadData::build(s8, 1, true);
        assert_eq!(data_s8.host_tokens.len(), 2048);
        assert!(data_s8.host_tokens[..1384].iter().all(|&t| t == 0));
        assert!(data_s8.host_tokens[1384..].iter().all(|&t| t == -1));
        assert_eq!(data_s8.history_domains[0].destinations[1383], 1383);
        assert_eq!(data_s8.history_domains[0].destinations[1384], -1);
        assert_eq!(data_s8.history_domains[0].fresh_ranges[1384], [0, 0]);
        assert_eq!(data_s8.history_domains[0].context_lengths[1384], 0);
        assert_eq!(
            data_s8.history_domains[0].visible_offsets[1384],
            data_s8.history_domains[0].visible_offsets[2048],
            "padded tail rows must have zero visible ranges"
        );
        assert_eq!(data_s8.slot_segments, vec![[0, 1384], [1384, 1384]]);
        assert_eq!(s8.range_label(), "M=2048(actual=1384)");
    }

    #[test]
    fn format_table_surfaces_empty_mma_winner_denominator_on_eligible_prefill_origins() {
        let report = OfflineVerifyReport {
            timings: OfflineStageTimingsMs::default(),
            rss: OfflineRssReport::default(),
            total_composed_regions: 10,
            total_composed_nodes_expected: 10,
            total_composed_nodes_checked: 10,
            cells: vec![ModelBackendCell {
                model: "qwen4-35b-a3b:gguf:nvfp4".to_owned(),
                family: "catalog".to_owned(),
                backend: "preset:vulkan-rdna3".to_owned(),
                composed_supported: true,
                composed_unsupported_reason: None,
                readout_head: "packed".to_owned(),
                decode_select_mode: "Direct".to_owned(),
                composed_scenarios: 6,
                composed_regions: 10,
                composed_launches: 12,
                composed_passed: 6,
                composed_failed: 0,
                mma_checked: 4,
                mma_failed: 0,
                mma_origins_checked: 4,
                mma_origins_failed: 0,
                mma_candidate_gemm: 48,
                mma_emitted_gemm: 0,
                mma_exact_gemm: 2,
                mma_candidate_fa2: 4,
                mma_emitted_fa2: 4,
                floor: None,
                first_failure: None,
                ..Default::default()
            }],
            failures: Vec::new(),
        };
        assert!(
            !report.is_ok(),
            "zero MMA winners on prefill MMA candidates must fail is_ok()"
        );
        let table = report.format_table();
        assert!(
            table.contains("G:0/48! F:4/4 E:2"),
            "table must explicitly surface 0/48 GEMM MMA candidates and distinct exact count:\n{table}"
        );
        assert!(
            table.contains("Zero MMA winners on prefill MMA candidates"),
            "table must emit honest candidate callout:\n{table}"
        );
        let mut passing_report = report.clone();
        passing_report.cells[0].mma_emitted_gemm = 48;
        assert!(
            passing_report.is_ok(),
            "supported cell with MMA winners and zero failures must pass is_ok"
        );

        // Unsupported composed target MUST fail `is_ok()` even when `failures` is empty.
        let mut unsupported_report = report.clone();
        unsupported_report.cells[0].composed_supported = false;
        unsupported_report.cells[0].composed_unsupported_reason =
            Some("backend unsupported".to_owned());
        assert!(
            !unsupported_report.is_ok(),
            "report with skipped unsupported target must NOT silently pass is_ok()"
        );
    }

    #[test]
    fn upload_step_view_slices_direct_rows_across_1384_512_2048_and_fails_closed() {
        use crate::{EmbeddingBinding, ReadoutBinding};
        use magnitude_family_contracts::{
            ActivationDType, EmbeddingScale, EntryForm, ExitForm, ExitNorm, RmsNorm,
            WeightDescriptor,
        };
        use seismic::DType;

        let devices = Devices::discover(&[]).expect("discover devices");
        let cpu_device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let cpu_charges = unbounded_charges(&cpu_device);

        let hidden = 32u64;
        let vocab = 64u64;
        let f16 = Element::f16();
        let make_wd = |name: &str, shape: &[u64]| WeightDescriptor {
            name: name.into(),
            shape: shape.to_vec(),
            transforms: Vec::new(),
        };
        let decoder = Decoder {
            activation_dtype: ActivationDType::F16,
            hidden,
            vocabulary: vocab,
            context_limit: 4096,
            residual: magnitude_family_contracts::ResidualForm::Single,
            entry: EntryForm {
                embedding: make_wd("embed", &[vocab, hidden]),
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks: Vec::new(),
            exit: ExitForm {
                norm: ExitNorm::Rms(RmsNorm {
                    weight: make_wd("out_norm", &[hidden]),
                    epsilon: 1e-6,
                }),
                output: make_wd("lm_head", &[vocab, hidden]),
                softcap: None,
                unpadded_vocabulary: None,
            },
        };
        let target_plan = TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            Vec::new(),
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        );
        let mut next_id = WEIGHT_ALLOC_ID_BASE;
        let mut mk_weight = |shape: &[u64]| {
            let t = Tensor::zeros(&cpu_charges, f16, shape).expect("alloc weight");
            WeightBinding::from_tensors(&t, None, None, &mut next_id)
        };
        let embedding = mk_weight(&[vocab, hidden]);
        let output_norm = Some(mk_weight(&[hidden]));
        let output = OutputWeights::Packed(mk_weight(&[vocab, hidden]));
        let total_weight_bytes =
            embedding.total_bytes() + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
        let weights = TargetWeights {
            embedding,
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers: HashMap::new(),
            output_norm,
            output,
            stream_views: HashMap::new(),
            total_weight_bytes,
        };

        let row_class = RowClass::Prefill {
            rows: 2048,
            segments: 8,
        };
        let mut scratch = StepScratchBuffers::allocate_with_elided(
            &cpu_charges,
            &decoder,
            &target_plan,
            row_class,
            &Default::default(),
            false,
        )
        .expect("allocate prefill scratch");

        let run_step = |scratch: &mut StepScratchBuffers,
                        actual_rows: usize,
                        mode: RowDispatchMode|
         -> Result<(), String> {
            let scenario = ComposedScenario {
                name: "direct_slice_test",
                row_class,
                actual_rows,
                demand: Demand::NONE,
            };
            let upload_data = ScenarioUploadData::build(scenario, 0, false);
            let upload_view = upload_data.as_upload_view();
            let selection_plan = upload_view
                .admit_selection(&decoder, &target_plan)
                .map_err(|e| format!("admit_selection: {e}"))?;
            scratch
                .upload_step_view(
                    &cpu_charges,
                    &decoder,
                    &target_plan,
                    &weights,
                    None,
                    &[],
                    false,
                    &upload_view,
                    selection_plan,
                    mode,
                )
                .map(|_| ())
                .map_err(|e| e.to_string())
        };

        // Direct mode slices 1384 -> 512 -> 2048 in place on the same 2048-row capacity.
        for expected in [1384usize, 512, 2048] {
            run_step(&mut scratch, expected, RowDispatchMode::Direct)
                .unwrap_or_else(|e| panic!("Direct upload for actual_rows={expected} failed: {e}"));
            assert_eq!(scratch.rows, expected);
            assert_eq!(scratch.capacity_rows, 2048);
            assert_eq!(scratch.tokens.extents(), &[expected as u64]);
            assert_eq!(scratch.coordinates.extents(), &[expected as u64, 4]);
            assert_eq!(scratch.identity_rows.extents(), &[expected as u64]);
            assert_eq!(scratch.hidden_a.extents()[0], expected as u64);
        }

        // CudaGraphCaptured stays capacity-stable at 2048 for partial actual_rows=1384.
        run_step(&mut scratch, 1384, RowDispatchMode::CudaGraphCaptured)
            .expect("CudaGraphCaptured upload for actual_rows=1384 must succeed");
        assert_eq!(scratch.rows, 2048);
        assert_eq!(scratch.tokens.extents(), &[2048]);
        assert_eq!(scratch.coordinates.extents(), &[2048, 4]);

        // Invalid actual_rows (0 or > capacity) fail closed in both Direct and CudaGraphCaptured.
        for mode in [RowDispatchMode::Direct, RowDispatchMode::CudaGraphCaptured] {
            assert!(
                run_step(&mut scratch, 0, mode).is_err(),
                "actual_rows=0 must fail closed in {mode:?}"
            );
            assert!(
                run_step(&mut scratch, 2049, mode).is_err(),
                "actual_rows=2049 must fail closed in {mode:?}"
            );
        }
    }

    #[test]
    fn format_table_and_json_report_single_owner_floor_ratio_bounds() {
        let cold_target = cuda_sm120_target();
        let cold_physics =
            seismic::DevicePhysics::test_fixture(&cold_target.device_spec, |_| Ok(1.0))
                .expect("valid cold DevicePhysics test fixture");
        let cold_floor = estimated_weight_floor(&cold_physics, 4_000_000_000, None);
        assert!(cold_floor
            .format_compact()
            .contains("unavailable (no envelope or calibration)"));

        // An unscoped size estimate uses empirical calibration on `DevicePhysics` only.
        // MUST report `empirical[max(bytes,ops)]` + `U/L_emp` and `arch:UnknownGap`, never certified!
        let cal_spec = cuda_sm120_target().device_spec;
        let exec_key = cal_spec.default_executor_key();
        let store_key = cal_spec.default_store_key();
        let mut cal_physics = seismic::DevicePhysics::test_fixture(&cal_spec, |_| Ok(1.0))
            .expect("valid calibrated DevicePhysics test fixture");
        let tier = seismic::measure::MemoryHierarchyProbe::from_measured_peak_and_sustained(
            1_792.0,
            1_600.0,
            None,
            None,
            "rtx5090-probe",
        )
        .unwrap();
        cal_physics
            .record_memory_tier_physics(store_key, tier)
            .unwrap();
        let pipes = seismic::measure::PipeThroughputProbe::from_measured_rates(
            &[(seismic::measure::PipeKind::ScalarF32Fma, 100_000.0)],
            None,
            "rtx5090-probe",
        )
        .unwrap();
        cal_physics.record_pipe_rates(exec_key, pipes);

        let cal_floor =
            estimated_weight_floor(&cal_physics, 1_792_000_000, Some((1_250_000.0, 50_000.0)));
        assert!(cal_floor
            .format_compact()
            .contains("empirical[max(bytes,ops)]=1.000ms"));
        assert!(cal_floor
            .format_compact()
            .contains("U/L_emp=1.25x[1.20..1.30] (arch:UnknownGap)"));

        let report = OfflineVerifyReport {
            timings: OfflineStageTimingsMs::default(),
            rss: OfflineRssReport::default(),
            total_composed_regions: 0,
            total_composed_nodes_expected: 0,
            total_composed_nodes_checked: 0,
            cells: vec![
                ModelBackendCell {
                    model: "model-cold".to_owned(),
                    family: "dense".to_owned(),
                    backend: "preset:cuda-sm120".to_owned(),
                    composed_supported: true,
                    readout_head: "packed".to_owned(),
                    decode_select_mode: "CudaGraphCaptured".to_owned(),
                    composed_scenarios: 1,
                    composed_regions: 1,
                    composed_passed: 1,
                    floor: Some(cold_floor),
                    ..Default::default()
                },
                ModelBackendCell {
                    model: "model-emp".to_owned(),
                    family: "dense".to_owned(),
                    backend: "profile:rtx5090".to_owned(),
                    calibrated: true,
                    composed_supported: true,
                    readout_head: "packed".to_owned(),
                    decode_select_mode: "CudaGraphCaptured".to_owned(),
                    composed_scenarios: 1,
                    composed_regions: 1,
                    composed_passed: 1,
                    floor: Some(cal_floor),
                    ..Default::default()
                },
            ],
            failures: Vec::new(),
        };

        let table = report.format_table();
        assert!(
            table.contains("FLOOR (L | U/L)"),
            "missing floor header:\n{table}"
        );
        assert!(
            table.contains("unavailable (no envelope or calibration)"),
            "missing unavailable cell:\n{table}"
        );
        assert!(
            table.contains(
                "empirical[max(bytes,ops)]=1.000ms U/L_emp=1.25x[1.20..1.30] (arch:UnknownGap)"
            ),
            "missing empirical floor + UnknownGap label:\n{table}"
        );
        let json = serde_json::to_value(&report).expect("serialize OfflineVerifyReport");
        assert!(json["cells"][0]["floor"]["denominator"]["Unavailable"].is_string());
        let emp = &json["cells"][1]["floor"]["denominator"]["Empirical"];
        assert!(
            (emp["unpadded_max_ms"].as_f64().unwrap() - 1.0).abs() < 1e-6,
            "expected empirical unpadded_max_ms == 1.0, got {emp}"
        );
        assert!(emp["launch_strengthened_ms"].is_null());
        assert_eq!(
            json["cells"][1]["floor"]["observation"]["Compared"]["comparison"]["UnknownGap"]["reason"]
                .as_str(),
            Some("UnprovenDemand")
        );
    }

    #[test]
    fn diff_reports_tracks_semantic_scenarios_and_profile_identity() {
        let make_report = |profile_digest: &str, launches: usize, gemm: usize, fam_a: usize, fam_fused: usize, plan_digest: &str| {
            let mut fams = BTreeMap::new();
            if fam_a > 0 {
                fams.insert("matmul_qkv".to_owned(), fam_a);
            }
            if fam_fused > 0 {
                fams.insert("fused_qkv_rope".to_owned(), fam_fused);
            }
            OfflineVerifyReport {
                timings: OfflineStageTimingsMs::default(),
                rss: OfflineRssReport::default(),
                total_composed_regions: 1,
                total_composed_nodes_expected: 1,
                total_composed_nodes_checked: 1,
                cells: vec![ModelBackendCell {
                    model: "qwen3.5-4b:gguf:q8".to_owned(),
                    family: "gated-delta".to_owned(),
                    backend: "preset:metal-apple10".to_owned(),
                    profile_digest: profile_digest.to_owned(),
                    calibrated: false,
                    composed_supported: true,
                    composed_scenarios: 1,
                    composed_regions: 1,
                    composed_launches: launches,
                    composed_passed: 1,
                    mma_candidate_gemm: 4,
                    mma_emitted_gemm: gemm,
                    scenarios: vec![ScenarioSummary {
                        scenario: "prefill_32".to_owned(),
                        passed: true,
                        regions: 1,
                        launches,
                        mma_emitted_gemm: gemm,
                        mma_emitted_fa2: 0,
                        plan_digest: plan_digest.to_owned(),
                        entry_families: fams,
                    }],
                    ..Default::default()
                }],
                failures: Vec::new(),
            }
        };

        let before = make_report("aaa", 10, 4, 4, 0, "digest-1");
        let before_json = serde_json::to_value(&before).expect("serialize before");

        // Same report -> unchanged.
        let same = diff_reports(&before_json, &before).expect("diff identical");
        assert!(!same.has_regressions());
        assert_eq!(same.cells[0].status, "unchanged");
        assert!(!same.cells[0].input_profile_changed);
        assert!(same.cells[0].scenarios.is_empty());

        // Fusion reduces launch count & swaps entry families without changing profile.
        let fused = make_report("aaa", 7, 4, 1, 1, "digest-2");
        let fused_diff = diff_reports(&before_json, &fused).expect("diff fused");
        assert!(!fused_diff.has_regressions());
        assert_eq!(fused_diff.cells[0].status, "changed");
        assert!(!fused_diff.cells[0].input_profile_changed);
        assert_eq!(fused_diff.cells[0].scenarios.len(), 1);
        let sc = &fused_diff.cells[0].scenarios[0];
        assert_eq!(sc.scenario, "prefill_32");
        assert!(sc.plan_digest_changed);
        assert_eq!(sc.entry_family_deltas.get("matmul_qkv"), Some(&(4, 1)));
        assert_eq!(sc.entry_family_deltas.get("fused_qkv_rope"), Some(&(0, 1)));

        // Profile change + MMA regression flags both profile change and regression.
        let regressed = make_report("bbb", 10, 2, 4, 0, "digest-1");
        let reg_diff = diff_reports(&before_json, &regressed).expect("diff regressed");
        assert!(reg_diff.has_regressions());
        assert_eq!(reg_diff.cells[0].status, "regressed");
        assert!(reg_diff.cells[0].input_profile_changed);
        assert!(reg_diff.format_table().contains("[profile changed]"));
    }
}
