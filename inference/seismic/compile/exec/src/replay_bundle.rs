//! File loading, independent reference comparison and per-launch diagnostics.
use crate::{verify_f32_parity, ExecError};
pub use seismic::replay::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Instant;

/// Number of timed warm iterations (median reported as `warm_ms` / `isolated_replay_ms`).
const WARM_TIMED_ITERS: usize = 3;

/// Default absolute tolerance for `f32` reference file parity checks.
const DEFAULT_F32_ATOL: f32 = 1e-4;

/// Default relative tolerance for `f32` reference file parity checks.
const DEFAULT_F32_RTOL: f32 = 1e-4;

/// Load and validate `<bundle_dir>/bundle.json`.
pub fn load_from_dir(bundle_dir: &Path) -> Result<ReplayBundleV1, ExecError> {
    let manifest_path = bundle_dir.join("bundle.json");
    let text = std::fs::read_to_string(&manifest_path).map_err(|e| {
        ExecError::InvalidConfig(format!(
            "failed to read bundle manifest '{}': {e}",
            manifest_path.display()
        ))
    })?;
    let bundle: ReplayBundleV1 = serde_json::from_str(&text).map_err(|e| {
        ExecError::InvalidConfig(format!(
            "failed to parse bundle manifest '{}': {e}",
            manifest_path.display()
        ))
    })?;
    bundle.validate().map_err(ExecError::InvalidConfig)?;
    Ok(bundle)
}

/// Execution options for [`replay_bundle`].
#[derive(Clone, Debug, Default)]
pub struct ReplayOptions {
    /// Override the backend declared in `bundle.json`.
    pub backend_override: Option<ReplayBackend>,
    /// Run warm execution + shifted-offset changed-binding rebind verification.
    pub warm_rebind: bool,
}

/// Overall execution outcome of a single launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LaunchStatus {
    Passed,
    Failed,
    Blocked,
}

/// Upstream dependency that blocked a launch from executing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockedDependency {
    pub launch_index: usize,
    pub entry_name: String,
    pub reason: String,
}

/// Stage 1: Driver compilation / PSO creation result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompileStageReport {
    pub compile_ok: bool,
    pub compile_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Stage 2: Cold execution result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColdExecStageReport {
    pub exec_ok: bool,
    pub cold_ms: f64,
    pub isolated_replay_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Stage 3: Warm execution & changed-binding rebind result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarmRebindStageReport {
    pub warm_ok: bool,
    pub warm_ms: f64,
    pub isolated_replay_ms: f64,
    pub rebind_ok: bool,
    pub rebind_offset_shift_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Per-output-buffer digest and numerical sanity summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputBufferDigest {
    pub buffer_index: usize,
    pub dtype: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub non_finite_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_matched: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_err: Option<f32>,
}

/// Stage 4: Output correctness result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectnessStageReport {
    pub correctness_ok: bool,
    pub outputs: Vec<OutputBufferDigest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Full report for a single launch inside a replay bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaunchReplayReport {
    pub launch_index: usize,
    pub entry_name: String,
    pub shader_file: String,
    pub status: LaunchStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_by: Vec<BlockedDependency>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compile: Option<CompileStageReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cold: Option<ColdExecStageReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warm_rebind: Option<WarmRebindStageReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correctness: Option<CorrectnessStageReport>,
}

impl LaunchReplayReport {
    fn failure_summary(&self) -> String {
        if let Some(c) = &self.compile {
            if !c.compile_ok {
                return format!(
                    "compile failed: {}",
                    c.error.as_deref().unwrap_or("unknown compile error")
                );
            }
        }
        if let Some(cold) = &self.cold {
            if !cold.exec_ok {
                return format!(
                    "cold execution failed: {}",
                    cold.error.as_deref().unwrap_or("unknown execution error")
                );
            }
        }
        if let Some(warm) = &self.warm_rebind {
            if !warm.warm_ok || !warm.rebind_ok {
                return format!(
                    "warm/rebind failed: {}",
                    warm.error.as_deref().unwrap_or("unknown warm/rebind error")
                );
            }
        }
        if let Some(corr) = &self.correctness {
            if !corr.correctness_ok {
                return format!(
                    "correctness failed: {}",
                    corr.error.as_deref().unwrap_or("unknown correctness error")
                );
            }
        }
        if self.status == LaunchStatus::Blocked {
            let names: Vec<String> = self
                .blocked_by
                .iter()
                .map(|b| format!("#{} ({})", b.launch_index, b.entry_name))
                .collect();
            return format!("blocked by [{}]", names.join(", "));
        }
        "failed".to_string()
    }
}

/// Top-level structured report produced by [`replay_bundle`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayBundleReport {
    pub schema_version: u32,
    pub case_id: String,
    pub model: String,
    pub backend: ReplayBackend,
    pub device_name: String,
    /// Explicitly labels all execution timings in this report as isolated kernel/region
    /// replay measurements (never production end-to-end model A/B).
    pub timing_scope: String,
    pub warm_rebind_enabled: bool,
    pub overall_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_error: Option<String>,
    pub passed_launches: usize,
    pub failed_launches: usize,
    pub blocked_launches: usize,
    pub total_compile_ms: f64,
    pub total_isolated_replay_ms: f64,
    pub launches: Vec<LaunchReplayReport>,
}

impl ReplayBundleReport {
    /// Format a clear human-readable report separating all four stages and explicitly
    /// listing all failed and blocked launches.
    pub fn format_human(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "=== Seismic Replay Bundle ({}) ===\n",
            if self.overall_ok { "PASS" } else { "FAIL" }
        ));
        out.push_str(&format!(
            "case_id: {} | model: {} | backend: {} | device: {}\n",
            self.case_id, self.model, self.backend, self.device_name
        ));
        out.push_str(&format!(
            "timing_scope: {} (isolated kernel/region replay; NOT production model A/B)\n",
            self.timing_scope
        ));
        out.push_str(&format!(
            "summary: passed={} failed={} blocked={} total={} | compile={:.3} ms | total_isolated_replay_ms={:.3} ms\n",
            self.passed_launches,
            self.failed_launches,
            self.blocked_launches,
            self.launches.len(),
            self.total_compile_ms,
            self.total_isolated_replay_ms,
        ));
        if let Some(error) = &self.reference_error {
            out.push_str(&format!("reference error: {error}\n"));
        }
        for launch in &self.launches {
            let status_str = match launch.status {
                LaunchStatus::Passed => "PASS",
                LaunchStatus::Failed => "FAIL",
                LaunchStatus::Blocked => "BLOCKED",
            };
            out.push_str(&format!(
                "\n[launch {}] {} ({}) -> {}\n",
                launch.launch_index, launch.entry_name, launch.shader_file, status_str
            ));
            if !launch.blocked_by.is_empty() {
                out.push_str("  blocked_by:\n");
                for dep in &launch.blocked_by {
                    out.push_str(&format!(
                        "    - launch[{}] '{}' ({})\n",
                        dep.launch_index, dep.entry_name, dep.reason
                    ));
                }
                continue;
            }
            if let Some(c) = &launch.compile {
                out.push_str(&format!(
                    "  1. compile:     compile_ok={} compile_ms={:.3}",
                    c.compile_ok, c.compile_ms
                ));
                if let Some(err) = &c.error {
                    out.push_str(&format!(" error={err}"));
                }
                out.push('\n');
            }
            if let Some(cold) = &launch.cold {
                out.push_str(&format!(
                    "  2. cold_exec:   exec_ok={} cold_ms={:.3} (isolated_replay_ms={:.3})",
                    cold.exec_ok, cold.cold_ms, cold.isolated_replay_ms
                ));
                if let Some(err) = &cold.error {
                    out.push_str(&format!(" error={err}"));
                }
                out.push('\n');
            }
            if let Some(warm) = &launch.warm_rebind {
                out.push_str(&format!(
                    "  3. warm_rebind: warm_ok={} warm_ms={:.3} (isolated_replay_ms={:.3}) rebind_ok={} shift={}B",
                    warm.warm_ok,
                    warm.warm_ms,
                    warm.isolated_replay_ms,
                    warm.rebind_ok,
                    warm.rebind_offset_shift_bytes
                ));
                if let Some(err) = &warm.error {
                    out.push_str(&format!(" error={err}"));
                }
                out.push('\n');
            }
            if let Some(corr) = &launch.correctness {
                out.push_str(&format!(
                    "  4. correctness: correctness_ok={} outputs={}",
                    corr.correctness_ok,
                    corr.outputs.len()
                ));
                if let Some(err) = &corr.error {
                    out.push_str(&format!(" error={err}"));
                }
                out.push('\n');
                for o in &corr.outputs {
                    let short_hash = &o.sha256[..o.sha256.len().min(16)];
                    out.push_str(&format!(
                        "       buf[{}] dtype={} bytes={} sha256={}.. non_finite={}",
                        o.buffer_index, o.dtype, o.size_bytes, short_hash, o.non_finite_count
                    ));
                    if let Some(matched) = o.reference_matched {
                        out.push_str(&format!(" ref_matched={matched}"));
                    }
                    if let Some(err) = o.max_abs_err {
                        out.push_str(&format!(" max_abs_err={err:.3e}"));
                    }
                    out.push('\n');
                }
            }
        }
        out
    }
}

/// Load and replay a [`ReplayBundleV1`] directory on hardware.
///
/// # Safety
/// The directory must contain trusted native programs. Their ABI, accesses
/// and workgroup independence must match the recorded bindings and geometry
/// throughout the run, including every changed-offset replay.
pub unsafe fn replay_bundle(
    bundle_dir: &Path,
    options: &ReplayOptions,
) -> Result<ReplayBundleReport, ExecError> {
    let bundle = load_from_dir(bundle_dir)?;
    let backend = options.backend_override.unwrap_or(bundle.backend);
    let session = ReplaySession::open(&bundle, backend, options.warm_rebind)
        .map_err(ExecError::InvalidConfig)?;
    let topo = bundle
        .topological_order()
        .map_err(ExecError::InvalidConfig)?;

    let reference = bundle.cpu_reference.as_ref().filter(|r| r.enabled);
    let mut aggregate = reference
        .and_then(|r| r.output_digest_sha256.as_deref())
        .map(|expected| (expected, Sha256::new()));
    let mut initialized: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
    let mut reports_by_index: BTreeMap<usize, LaunchReplayReport> = BTreeMap::new();
    let mut total_compile_ms = 0.0f64;
    let mut total_isolated_replay_ms = 0.0f64;

    for launch_idx in topo {
        let launch = &bundle.launches[launch_idx];

        // Check whether any upstream dependency failed or was blocked.
        let mut blocked_by = Vec::new();
        for &dep_idx in &launch.dependencies {
            if let Some(dep_report) = reports_by_index.get(&dep_idx) {
                if dep_report.status != LaunchStatus::Passed {
                    blocked_by.push(BlockedDependency {
                        launch_index: dep_idx,
                        entry_name: dep_report.entry_name.clone(),
                        reason: dep_report.failure_summary(),
                    });
                }
            }
        }

        if !blocked_by.is_empty() {
            reports_by_index.insert(
                launch_idx,
                LaunchReplayReport {
                    launch_index: launch_idx,
                    entry_name: launch.entry_name.clone(),
                    shader_file: launch.shader_file.clone(),
                    status: LaunchStatus::Blocked,
                    blocked_by,
                    compile: None,
                    cold: None,
                    warm_rebind: None,
                    correctness: None,
                },
            );
            continue;
        }

        // Stage 1: Driver compilation / PSO creation.
        let t_compile = Instant::now();
        let compiled_result = std::fs::read(bundle_dir.join(&launch.shader_file))
            .map_err(|e| format!("{}: {e}", launch.shader_file))
            // SAFETY: The caller guarantees the native code and recorded ABI.
            .and_then(|bytes| unsafe { session.form(launch_idx, bytes) });
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;
        total_compile_ms += compile_ms;

        let compiled_handle = match compiled_result {
            Ok(h) => h,
            Err(err) => {
                reports_by_index.insert(
                    launch_idx,
                    LaunchReplayReport {
                        launch_index: launch_idx,
                        entry_name: launch.entry_name.clone(),
                        shader_file: launch.shader_file.clone(),
                        status: LaunchStatus::Failed,
                        blocked_by: Vec::new(),
                        compile: Some(CompileStageReport {
                            compile_ok: false,
                            compile_ms,
                            error: Some(err),
                        }),
                        cold: None,
                        warm_rebind: None,
                        correctness: None,
                    },
                );
                continue;
            }
        };

        let compile_stage = CompileStageReport {
            compile_ok: true,
            compile_ms,
            error: None,
        };

        // Sort buffer bindings in ABI index order and initialize inputs/weights/outputs.
        let mut sorted_bufs: Vec<&ReplayBufferV1> = launch.buffers.iter().collect();
        sorted_bufs.sort_by_key(|b| b.index);

        // Restore only the bytes that have no previous value. Disjoint
        // slices of an alias group may be initialized at different nodes.
        let mut pre_launch_inputs = Vec::new();
        let cold = (|| -> Result<f64, String> {
            for buf in &sorted_bufs {
                let (id, start, end) = compiled_handle.cold_view(buf.index);
                let known = initialized.entry(id).or_default();
                if known.iter().any(|&(lo, hi)| lo <= start && hi >= end) {
                    continue;
                }
                let mut bytes = init_buffer_bytes(bundle_dir, buf)?;
                if known.iter().any(|&(lo, hi)| lo < end && hi > start) {
                    let prior = compiled_handle.read(ReplayPass::Cold, buf.index)?;
                    for &(lo, hi) in known.iter().filter(|&&(lo, hi)| lo < end && hi > start) {
                        let range =
                            (lo.max(start) - start) as usize..(hi.min(end) - start) as usize;
                        bytes[range.clone()].copy_from_slice(&prior[range]);
                    }
                }
                compiled_handle.write(ReplayPass::Cold, buf.index, &bytes)?;
                known.push((start, end));
            }
            if options.warm_rebind {
                for buf in &sorted_bufs {
                    pre_launch_inputs.push(compiled_handle.read(ReplayPass::Cold, buf.index)?);
                }
            }
            compiled_handle.run(ReplayPass::Cold)
        })();
        let cold_stage = match cold {
            Ok(cold_ms) => {
                total_isolated_replay_ms += cold_ms;
                ColdExecStageReport {
                    exec_ok: true,
                    cold_ms,
                    isolated_replay_ms: cold_ms,
                    error: None,
                }
            }
            Err(err) => {
                reports_by_index.insert(
                    launch_idx,
                    LaunchReplayReport {
                        launch_index: launch_idx,
                        entry_name: launch.entry_name.clone(),
                        shader_file: launch.shader_file.clone(),
                        status: LaunchStatus::Failed,
                        blocked_by: Vec::new(),
                        compile: Some(compile_stage),
                        cold: Some(ColdExecStageReport {
                            exec_ok: false,
                            cold_ms: 0.0,
                            isolated_replay_ms: 0.0,
                            error: Some(err),
                        }),
                        warm_rebind: None,
                        correctness: None,
                    },
                );
                continue;
            }
        };

        let mut cold_outputs = BTreeMap::new();
        let mut readback_err = None;
        for buf in sorted_bufs.iter().filter(|b| b.role == BufferRole::Output) {
            match compiled_handle.read(ReplayPass::Cold, buf.index) {
                Ok(bytes) => {
                    cold_outputs.insert(buf.index, bytes);
                }
                Err(error) => {
                    readback_err = Some(error);
                    break;
                }
            }
        }

        let warm_stage = (options.warm_rebind && readback_err.is_none())
            .then(|| run_warm_and_rebind(&compiled_handle, &pre_launch_inputs, &cold_outputs));
        // Stage 4: Reference correctness.
        let correctness_stage = if let Some(err) = readback_err {
            CorrectnessStageReport {
                correctness_ok: false,
                outputs: Vec::new(),
                error: Some(err),
            }
        } else {
            if let Some((_, digest)) = &mut aggregate {
                for bytes in cold_outputs.values() {
                    digest.update(bytes);
                }
            }
            evaluate_correctness(bundle_dir, launch, &sorted_bufs, &cold_outputs, reference)
        };

        let warm_ok = warm_stage.as_ref().is_none_or(|w| w.warm_ok && w.rebind_ok);
        let passed = compile_stage.compile_ok
            && cold_stage.exec_ok
            && warm_ok
            && correctness_stage.correctness_ok;

        reports_by_index.insert(
            launch_idx,
            LaunchReplayReport {
                launch_index: launch_idx,
                entry_name: launch.entry_name.clone(),
                shader_file: launch.shader_file.clone(),
                status: if passed {
                    LaunchStatus::Passed
                } else {
                    LaunchStatus::Failed
                },
                blocked_by: Vec::new(),
                compile: Some(compile_stage),
                cold: Some(cold_stage),
                warm_rebind: warm_stage,
                correctness: Some(correctness_stage),
            },
        );
    }

    let launches: Vec<LaunchReplayReport> = reports_by_index.into_values().collect();
    let passed_launches = launches
        .iter()
        .filter(|l| l.status == LaunchStatus::Passed)
        .count();
    let failed_launches = launches
        .iter()
        .filter(|l| l.status == LaunchStatus::Failed)
        .count();
    let blocked_launches = launches
        .iter()
        .filter(|l| l.status == LaunchStatus::Blocked)
        .count();

    let reference_error = aggregate.and_then(|(expected, digest)| {
        if blocked_launches != 0 || failed_launches != 0 {
            return Some("cannot verify aggregate digest after a launch failure".into());
        }
        let actual = format!("{:x}", digest.finalize());
        (!actual.eq_ignore_ascii_case(expected.trim()))
            .then(|| format!("cold output SHA-256 mismatch: got {actual}, expected {expected}"))
    });

    Ok(ReplayBundleReport {
        schema_version: bundle.schema_version,
        case_id: bundle.case_id.clone(),
        model: bundle.model.clone(),
        backend,
        device_name: session.device_name(),
        timing_scope: "isolated_replay_ms".to_string(),
        warm_rebind_enabled: options.warm_rebind,
        overall_ok: failed_launches == 0 && blocked_launches == 0 && reference_error.is_none(),
        reference_error,
        passed_launches,
        failed_launches,
        blocked_launches,
        total_compile_ms,
        total_isolated_replay_ms,
        launches,
    })
}

fn run_warm_and_rebind(
    kernel: &RecordedKernel<'_>,
    inputs: &[Vec<u8>],
    cold_outputs: &BTreeMap<usize, Vec<u8>>,
) -> WarmRebindStageReport {
    let mut report = WarmRebindStageReport {
        warm_ok: false,
        warm_ms: 0.0,
        isolated_replay_ms: 0.0,
        rebind_ok: false,
        rebind_offset_shift_bytes: kernel.shifted_bytes(),
        error: None,
    };
    let run = |pass| -> Result<f64, String> {
        for (index, bytes) in inputs.iter().enumerate() {
            kernel.write(pass, index, bytes)?;
        }
        let time = kernel.run(pass)?;
        for (&index, expected) in cold_outputs {
            let got = kernel.read(pass, index)?;
            if &got != expected {
                return Err(format!(
                    "replay mismatch on output buffer[{index}]: cold sha256={} vs replay sha256={}",
                    sha256_hex(expected),
                    sha256_hex(&got)
                ));
            }
        }
        Ok(time)
    };
    report.error = (|| -> Result<(), String> {
        run(ReplayPass::Warm)?;
        let mut samples = [0.0; WARM_TIMED_ITERS];
        for sample in &mut samples {
            *sample = run(ReplayPass::Warm)?;
        }
        samples.sort_by(f64::total_cmp);
        report.warm_ms = samples[samples.len() / 2];
        report.isolated_replay_ms = report.warm_ms;
        report.warm_ok = true;
        run(ReplayPass::Rebind)?;
        report.rebind_ok = true;
        Ok(())
    })()
    .err();
    report
}

fn evaluate_correctness(
    bundle_dir: &Path,
    launch: &ReplayLaunchV1,
    sorted_bufs: &[&ReplayBufferV1],
    cold_outputs: &BTreeMap<usize, Vec<u8>>,
    reference: Option<&ReplayCpuReferenceV1>,
) -> CorrectnessStageReport {
    let expectations: HashMap<usize, &ReplayOutputExpectationV1> = launch
        .expected_outputs
        .iter()
        .map(|e| (e.buffer_index, e))
        .collect();

    let mut digests = Vec::new();
    let mut errors = Vec::new();

    for buf in sorted_bufs {
        if buf.role != BufferRole::Output {
            continue;
        }
        let Some(actual_bytes) = cold_outputs.get(&buf.index) else {
            errors.push(format!("missing output readback for buffer[{}]", buf.index));
            continue;
        };
        let digest = sha256_hex(actual_bytes);
        let non_finite_count = count_non_finite(&buf.dtype, actual_bytes);
        if non_finite_count > 0 {
            errors.push(format!(
                "output buffer[{}] (dtype={}) contains {non_finite_count} NaN/Inf values",
                buf.index, buf.dtype
            ));
        }

        let mut reference_matched = None;
        let mut max_abs_err = None;

        if let Some(exp) = expectations.get(&buf.index) {
            let mut matched = true;
            if let Some(expected_sha) = &exp.sha256 {
                if !digest.eq_ignore_ascii_case(expected_sha.trim()) {
                    matched = false;
                    errors.push(format!(
                        "output buffer[{}] sha256 mismatch: got {digest}, expected {expected_sha}",
                        buf.index
                    ));
                }
            }
            if let Some(ref_file) = &exp.reference_file {
                let ref_path = bundle_dir.join(ref_file);
                match std::fs::read(&ref_path) {
                    Ok(ref_bytes) => {
                        if buf.dtype.eq_ignore_ascii_case("f32")
                            && actual_bytes.len() % 4 == 0
                            && ref_bytes.len() % 4 == 0
                        {
                            let actual_f32 = bytes_to_f32_vec(actual_bytes);
                            let expected_f32 = bytes_to_f32_vec(&ref_bytes);
                            let atol = exp
                                .atol
                                .or_else(|| reference.map(|r| r.atol as f32))
                                .unwrap_or(DEFAULT_F32_ATOL);
                            let rtol = exp
                                .rtol
                                .or_else(|| reference.map(|r| r.rtol as f32))
                                .unwrap_or(DEFAULT_F32_RTOL);
                            match verify_f32_parity(&actual_f32, &expected_f32, atol, rtol) {
                                Ok(err) => {
                                    max_abs_err = Some(err);
                                }
                                Err(e) => {
                                    matched = false;
                                    errors.push(format!("output buffer[{}] {e}", buf.index));
                                }
                            }
                        } else if actual_bytes != &ref_bytes {
                            matched = false;
                            errors.push(format!(
                                "output buffer[{}] byte mismatch against reference '{}' (got {}B sha256={}, ref {}B sha256={})",
                                buf.index,
                                ref_file,
                                actual_bytes.len(),
                                digest,
                                ref_bytes.len(),
                                sha256_hex(&ref_bytes),
                            ));
                        }
                    }
                    Err(e) => {
                        matched = false;
                        errors.push(format!(
                            "failed to read reference file '{}': {e}",
                            ref_path.display()
                        ));
                    }
                }
            }
            reference_matched = Some(matched);
        }

        digests.push(OutputBufferDigest {
            buffer_index: buf.index,
            dtype: buf.dtype.clone(),
            size_bytes: buf.size_bytes,
            sha256: digest,
            non_finite_count,
            reference_matched,
            max_abs_err,
        });
    }

    CorrectnessStageReport {
        correctness_ok: errors.is_empty(),
        outputs: digests,
        error: if errors.is_empty() {
            None
        } else {
            Some(errors.join("; "))
        },
    }
}

fn init_buffer_bytes(bundle_dir: &Path, buf: &ReplayBufferV1) -> Result<Vec<u8>, String> {
    let size = usize::try_from(buf.size_bytes)
        .map_err(|_| format!("buffer size {} exceeds host usize", buf.size_bytes))?;
    if let Some(weight_ref) = &buf.weight_ref {
        let path = bundle_dir.join(weight_ref);
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("failed to read weight_ref '{}': {e}", path.display()))?;
        if bytes.len() < size {
            return Err(format!(
                "weight_ref '{}' is {} bytes, smaller than buffer size {} bytes",
                path.display(),
                bytes.len(),
                size
            ));
        }
        return Ok(bytes[..size].to_vec());
    }
    if matches!(buf.role, BufferRole::Output | BufferRole::Scratch) {
        return Ok(vec![0u8; size]);
    }
    let Some(seed) = buf.init_seed else {
        return Ok(vec![0u8; size]);
    };
    Ok(fill_deterministic_bytes(&buf.dtype, size, seed))
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        let payload = if mantissa == 0 {
            0
        } else {
            0x0200 | (mantissa >> 13) as u16
        };
        return sign | 0x7c00 | payload;
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let half = (((unbiased + 15) as u32) << 10) | (mantissa >> 13);
        let dropped = mantissa & 0x1fff;
        let round_up = dropped > 0x1000 || (dropped == 0x1000 && (half & 1) == 1);
        return sign | (half + u32::from(round_up)) as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    let full = mantissa | 0x0080_0000;
    let shift = (-unbiased - 14 + 13) as u32;
    let half = full >> shift;
    let dropped = full & ((1u32 << shift) - 1);
    let midpoint = 1u32 << (shift - 1);
    let round_up = dropped > midpoint || (dropped == midpoint && (half & 1) == 1);
    sign | (half + u32::from(round_up)) as u16
}

fn fill_deterministic_bytes(dtype: &str, size_bytes: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(size_bytes);
    match dtype.to_ascii_lowercase().as_str() {
        "f32" => {
            let elems = size_bytes / 4;
            for _ in 0..elems {
                let r = (splitmix64(&mut state) >> 40) as f32 / ((1u32 << 24) as f32);
                let val = r * 2.0 - 1.0;
                out.extend_from_slice(&val.to_le_bytes());
            }
            out.resize(size_bytes, 0);
        }
        "bf16" => {
            let elems = size_bytes / 2;
            for _ in 0..elems {
                let r = (splitmix64(&mut state) >> 40) as f32 / ((1u32 << 24) as f32);
                let val = r * 2.0 - 1.0;
                let bf16 = f32_to_bf16_rne(val);
                out.extend_from_slice(&bf16.to_le_bytes());
            }
            out.resize(size_bytes, 0);
        }
        "f16" => {
            let elems = size_bytes / 2;
            for _ in 0..elems {
                let r = (splitmix64(&mut state) >> 40) as f32 / ((1u32 << 24) as f32);
                let val = r * 2.0 - 1.0;
                let f16 = f32_to_f16_rne(val);
                out.extend_from_slice(&f16.to_le_bytes());
            }
            out.resize(size_bytes, 0);
        }
        _ => {
            while out.len() < size_bytes {
                let w = splitmix64(&mut state).to_le_bytes();
                let take = (size_bytes - out.len()).min(8);
                out.extend_from_slice(&w[..take]);
            }
        }
    }
    out
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn count_non_finite(dtype: &str, bytes: &[u8]) -> usize {
    match dtype.to_ascii_lowercase().as_str() {
        "f32" => bytes
            .chunks_exact(4)
            .filter(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite())
            .count(),
        "bf16" => bytes
            .chunks_exact(2)
            .filter(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                !f32::from_bits((bits as u32) << 16).is_finite()
            })
            .count(),
        "f16" => bytes
            .chunks_exact(2)
            .filter(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                (bits & 0x7C00) == 0x7C00
            })
            .count(),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_bundle_dir(tag: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "seismic_exec_replay_test_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp bundle dir");
        dir
    }

    #[test]
    fn bundle_v1_deserializes_and_validates_schema() {
        let dir = temp_bundle_dir("schema");
        let manifest = serde_json::json!({
            "schema_version": 1,
            "backend": "cpu",
            "case_id": "unit_schema_case",
            "model": "qwen-test",
            "launches": [
                {
                    "entry_name": "k0",
                    "shader_file": "kernel_0.c",
                    "grid": [4, 1, 1],
                    "block": [1, 1, 1],
                    "smem_bytes": 0,
                    "required_subgroup_size": null,
                    "arithmetic_provenance": ArithmeticProvenance::exact_ieee754(),
                    "buffers": [
                        {
                            "index": 0,
                            "size_bytes": 16,
                            "offset_bytes": 0,
                            "alias_group": "x",
                            "role": "input",
                            "dtype": "f32",
                            "shape": [4],
                            "init_seed": 42
                        },
                        {
                            "index": 1,
                            "size_bytes": 16,
                            "offset_bytes": 0,
                            "alias_group": "y",
                            "role": "output",
                            "dtype": "f32",
                            "shape": [4]
                        }
                    ],
                    "scalar_words": [4],
                    "dependencies": []
                },
                {
                    "entry_name": "k1",
                    "shader_file": "kernel_1.c",
                    "grid": [4, 1, 1],
                    "block": [1, 1, 1],
                    "smem_bytes": 0,
                    "required_subgroup_size": 32,
                    "arithmetic_provenance": ArithmeticProvenance::exact_ieee754(),
                    "buffers": [
                        {
                            "index": 0,
                            "size_bytes": 16,
                            "offset_bytes": 0,
                            "alias_group": "y",
                            "role": "input",
                            "dtype": "f32",
                            "shape": [4]
                        }
                    ],
                    "scalar_words": [4],
                    "dependencies": [0]
                }
            ]
        });
        std::fs::write(dir.join("bundle.json"), manifest.to_string()).unwrap();

        let loaded = load_from_dir(&dir).expect("valid v1 bundle must load");
        assert_eq!(loaded.schema_version, 1);
        assert_eq!(loaded.backend, ReplayBackend::Cpu);
        assert_eq!(loaded.case_id, "unit_schema_case");
        assert_eq!(loaded.launches.len(), 2);
        assert_eq!(loaded.launches[1].subgroup_mode.required_width(), Some(32));
        assert_eq!(loaded.topological_order().unwrap(), vec![0, 1]);

        let mut invalid = loaded.clone();
        invalid.launches[0].dependencies.push(1);
        assert!(invalid.validate().is_err());
        let mut invalid = loaded.clone();
        invalid.launches[0].buffers[1].index = 0;
        assert!(invalid.validate().is_err());
        let mut invalid = loaded.clone();
        invalid.warm_rebind_offsets.push(ReplayWarmRebindOffsetV1 {
            launch_index: 0,
            buffer_index: 0,
            name: "x".into(),
            cold_offset_bytes: 4,
            warm_offset_bytes: 8,
        });
        assert!(invalid.validate().is_err());
        let mut invalid = loaded;
        invalid.launches[0]
            .expected_outputs
            .push(ReplayOutputExpectationV1 {
                buffer_index: 0,
                reference_file: Some("input.bin".into()),
                sha256: None,
                atol: None,
                rtol: None,
            });
        assert!(invalid.validate().is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_replay_collects_independent_failures_and_blocks_dependents() {
        let dir = temp_bundle_dir("cpu_dag");

        // Launch 0: valid C11 kernel: out[gx] = in[gx] * 2.0f + 1.0f
        let k0_src = r#"
#include <stdint.h>
void k0_scale_add(const uint64_t *bufs, const uint64_t *words,
                  uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x) {
    (void)cta_y; (void)cta_z; (void)block_x;
    const float *inp = (const float *)(uintptr_t)bufs[0];
    float *out = (float *)(uintptr_t)bufs[1];
    uint32_t n = (uint32_t)words[0];
    if (cta_x < n) {
        out[cta_x] = inp[cta_x] * 2.0f + 1.0f;
    }
}
"#;
        // Launch 1: deliberately broken C11 source (independent compile failure)
        let k1_broken_src = "void k1_broken( { SYNTAX ERROR HERE";
        // Launch 2: valid C11 kernel, but depends on launch 1 -> MUST be reported Blocked
        let k2_dep_src = r#"
#include <stdint.h>
void k2_dependent(const uint64_t *bufs, const uint64_t *words,
                  uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x) {
    (void)bufs; (void)words; (void)cta_x; (void)cta_y; (void)cta_z; (void)block_x;
}
"#;
        // Launch 3: valid C11 kernel depending on launch 0 (shares alias_group "mid"):
        // out[gx] = mid[gx] + 3.0f
        let k3_after_k0_src = r#"
#include <stdint.h>
void k3_add3(const uint64_t *bufs, const uint64_t *words,
             uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x) {
    (void)cta_y; (void)cta_z; (void)block_x;
    const float *mid = (const float *)(uintptr_t)bufs[0];
    float *out = (float *)(uintptr_t)bufs[1];
    uint32_t n = (uint32_t)words[0];
    if (cta_x < n) {
        out[cta_x] = mid[cta_x] + 3.0f;
    }
}
"#;

        std::fs::write(dir.join("kernel_0.c"), k0_src).unwrap();
        std::fs::write(dir.join("kernel_1.c"), k1_broken_src).unwrap();
        std::fs::write(dir.join("kernel_2.c"), k2_dep_src).unwrap();
        std::fs::write(dir.join("kernel_3.c"), k3_after_k0_src).unwrap();

        // Write explicit input weights and expected reference output for launch 3:
        // inp = [1.0, 2.0, 3.0, 4.0] -> k0 -> [3.0, 5.0, 7.0, 9.0] -> k3 -> [6.0, 8.0, 10.0, 12.0]
        let inp: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let exp_k3: [f32; 4] = [6.0, 8.0, 10.0, 12.0];
        let inp_bytes: Vec<u8> = inp.iter().flat_map(|v| v.to_le_bytes()).collect();
        let exp_k3_bytes: Vec<u8> = exp_k3.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("inp.bin"), &inp_bytes).unwrap();
        std::fs::write(dir.join("exp_k3.bin"), &exp_k3_bytes).unwrap();

        let bundle = ReplayBundleV1 {
            schema_version: 1,
            backend: ReplayBackend::Cpu,
            case_id: "cpu_dag_and_rebind".to_string(),
            model: "test-model".to_string(),
            consumer: None,
            origin: None,
            target_device_spec: None,
            launches: vec![
                ReplayLaunchV1 {
                    check_status_ordinal: None,
                    indirect_command: None,
                    step_node_id: None,
                    step_node_name: None,
                    entry_name: "k0_scale_add".to_string(),
                    shader_file: "kernel_0.c".to_string(),
                    shader_sha256: None,
                    grid: [4, 1, 1],
                    block: [1, 1, 1],
                    smem_bytes: 0,
                    subgroup_mode: Default::default(),
                    disable_fmad: false,
                    require_safe_math: false,
                    arithmetic_provenance: ArithmeticProvenance::exact_ieee754(),
                    buffers: vec![
                        ReplayBufferV1 {
                            index: 0,
                            name: None,
                            size_bytes: 16,
                            offset_bytes: 0,
                            alias_group: None,
                            role: BufferRole::Input,
                            dtype: "f32".to_string(),
                            shape: vec![4],
                            strides: vec![],
                            init_seed: None,
                            weight_ref: Some("inp.bin".to_string()),
                            weight_meta: None,
                        },
                        ReplayBufferV1 {
                            index: 1,
                            name: None,
                            size_bytes: 16,
                            offset_bytes: 0,
                            alias_group: Some("mid".to_string()),
                            role: BufferRole::Output,
                            dtype: "f32".to_string(),
                            shape: vec![4],
                            strides: vec![],
                            init_seed: None,
                            weight_ref: None,
                            weight_meta: None,
                        },
                    ],
                    scalar_words: vec![4],
                    dependencies: vec![],
                    expected_outputs: vec![],
                },
                ReplayLaunchV1 {
                    check_status_ordinal: None,
                    indirect_command: None,
                    step_node_id: None,
                    step_node_name: None,
                    entry_name: "k1_broken".to_string(),
                    shader_file: "kernel_1.c".to_string(),
                    shader_sha256: None,
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    smem_bytes: 0,
                    subgroup_mode: Default::default(),
                    disable_fmad: false,
                    require_safe_math: false,
                    arithmetic_provenance: ArithmeticProvenance::exact_ieee754(),
                    buffers: vec![],
                    scalar_words: vec![],
                    dependencies: vec![],
                    expected_outputs: vec![],
                },
                ReplayLaunchV1 {
                    check_status_ordinal: None,
                    indirect_command: None,
                    step_node_id: None,
                    step_node_name: None,
                    entry_name: "k2_dependent".to_string(),
                    shader_file: "kernel_2.c".to_string(),
                    shader_sha256: None,
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    smem_bytes: 0,
                    subgroup_mode: Default::default(),
                    disable_fmad: false,
                    require_safe_math: false,
                    arithmetic_provenance: ArithmeticProvenance::exact_ieee754(),
                    buffers: vec![],
                    scalar_words: vec![],
                    dependencies: vec![1],
                    expected_outputs: vec![],
                },
                ReplayLaunchV1 {
                    check_status_ordinal: None,
                    indirect_command: None,
                    step_node_id: None,
                    step_node_name: None,
                    entry_name: "k3_add3".to_string(),
                    shader_file: "kernel_3.c".to_string(),
                    shader_sha256: None,
                    grid: [4, 1, 1],
                    block: [1, 1, 1],
                    smem_bytes: 0,
                    subgroup_mode: Default::default(),
                    disable_fmad: false,
                    require_safe_math: false,
                    arithmetic_provenance: ArithmeticProvenance::exact_ieee754(),
                    buffers: vec![
                        ReplayBufferV1 {
                            index: 0,
                            name: None,
                            size_bytes: 16,
                            offset_bytes: 0,
                            alias_group: Some("mid".to_string()),
                            role: BufferRole::Input,
                            dtype: "f32".to_string(),
                            shape: vec![4],
                            strides: vec![],
                            init_seed: None,
                            weight_ref: None,
                            weight_meta: None,
                        },
                        ReplayBufferV1 {
                            index: 1,
                            name: None,
                            size_bytes: 16,
                            offset_bytes: 0,
                            alias_group: None,
                            role: BufferRole::Output,
                            dtype: "f32".to_string(),
                            shape: vec![4],
                            strides: vec![],
                            init_seed: None,
                            weight_ref: None,
                            weight_meta: None,
                        },
                    ],
                    scalar_words: vec![4],
                    dependencies: vec![0],
                    expected_outputs: vec![ReplayOutputExpectationV1 {
                        buffer_index: 1,
                        sha256: None,
                        reference_file: Some("exp_k3.bin".to_string()),
                        atol: Some(1e-6),
                        rtol: Some(1e-6),
                    }],
                },
            ],
            cpu_reference: None,
            warm_rebind_offsets: vec![],
        };
        std::fs::write(
            dir.join("bundle.json"),
            serde_json::to_string_pretty(&bundle).unwrap(),
        )
        .unwrap();

        // SAFETY: This fixture supplies the source, bounds and matching bindings.
        let report = unsafe {
            replay_bundle(
                &dir,
                &ReplayOptions {
                    backend_override: None,
                    warm_rebind: true,
                },
            )
        }
        .expect("replay_bundle should return structured report even with launch failures");

        assert!(!report.overall_ok);
        assert_eq!(report.timing_scope, "isolated_replay_ms");
        assert_eq!(report.passed_launches, 2);
        assert_eq!(report.failed_launches, 1);
        assert_eq!(report.blocked_launches, 1);

        // Launch 0 passed with warm+rebind
        assert_eq!(report.launches[0].status, LaunchStatus::Passed);
        assert!(report.launches[0].compile.as_ref().unwrap().compile_ok);
        assert!(report.launches[0].cold.as_ref().unwrap().exec_ok);
        assert!(report.launches[0].warm_rebind.as_ref().unwrap().warm_ok);
        assert!(report.launches[0].warm_rebind.as_ref().unwrap().rebind_ok);

        // Launch 1 failed at compile
        assert_eq!(report.launches[1].status, LaunchStatus::Failed);
        assert!(!report.launches[1].compile.as_ref().unwrap().compile_ok);
        assert!(report.launches[1].compile.as_ref().unwrap().error.is_some());

        // Launch 2 explicitly blocked by launch 1
        assert_eq!(report.launches[2].status, LaunchStatus::Blocked);
        assert_eq!(report.launches[2].blocked_by.len(), 1);
        assert_eq!(report.launches[2].blocked_by[0].launch_index, 1);
        assert_eq!(report.launches[2].blocked_by[0].entry_name, "k1_broken");

        // Launch 3 ran independently of launch 1, read aliased "mid" output from launch 0,
        // passed warm+rebind AND matched reference file exp_k3.bin!
        assert_eq!(report.launches[3].status, LaunchStatus::Passed);
        let corr3 = report.launches[3].correctness.as_ref().unwrap();
        assert!(corr3.correctness_ok);
        assert_eq!(corr3.outputs[0].reference_matched, Some(true));
        assert_eq!(corr3.outputs[0].max_abs_err, Some(0.0));

        // Ensure human output and JSON serialize cleanly
        let human = report.format_human();
        assert!(human.contains("isolated_replay_ms"));
        assert!(human.contains("BLOCKED"));
        let json = serde_json::to_string_pretty(&report).unwrap();
        assert!(json.contains("\"isolated_replay_ms\""));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_replay_executes_and_verifies_warm_rebind() {
        // Skip gracefully only if no Metal device exists on this macOS host.
        if seismic_metal::DeviceHandle::system_default().is_err() {
            return;
        }
        let dir = temp_bundle_dir("metal_live");

        let msl = r#"
#include <metal_stdlib>
using namespace metal;

kernel void add_const_f32(
    device const float* inp [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint64_t* words [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n = (uint)words[0];
    if (gid < n) {
        out[gid] = inp[gid] * 2.0f + 5.0f;
    }
}
"#;
        std::fs::write(dir.join("kernel_0.metal"), msl).unwrap();

        let inp: [f32; 8] = [0.0, 1.0, 2.0, 3.0, -1.0, 0.5, 4.0, 8.0];
        let expected: [f32; 8] = inp.map(|x| x * 2.0 + 5.0);
        std::fs::write(
            dir.join("inp.bin"),
            inp.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        std::fs::write(
            dir.join("expected.bin"),
            expected
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let bundle = ReplayBundleV1 {
            schema_version: 1,
            backend: ReplayBackend::Metal,
            case_id: "metal_live_add_const".to_string(),
            model: "test-metal".to_string(),
            consumer: None,
            origin: None,
            target_device_spec: None,
            launches: vec![ReplayLaunchV1 {
                check_status_ordinal: None,
                indirect_command: None,
                step_node_id: None,
                step_node_name: None,
                entry_name: "add_const_f32".to_string(),
                shader_file: "kernel_0.metal".to_string(),
                shader_sha256: None,
                grid: [1, 1, 1],
                block: [8, 1, 1],
                smem_bytes: 0,
                subgroup_mode: Default::default(),
                disable_fmad: false,
                require_safe_math: false,
                arithmetic_provenance: ArithmeticProvenance::exact_ieee754(),
                buffers: vec![
                    ReplayBufferV1 {
                        index: 0,
                        name: None,
                        size_bytes: 32,
                        offset_bytes: 0,
                        alias_group: None,
                        role: BufferRole::Input,
                        dtype: "f32".to_string(),
                        shape: vec![8],
                        strides: vec![],
                        init_seed: None,
                        weight_ref: Some("inp.bin".to_string()),
                        weight_meta: None,
                    },
                    ReplayBufferV1 {
                        index: 1,
                        name: None,
                        size_bytes: 32,
                        offset_bytes: 0,
                        alias_group: None,
                        role: BufferRole::Output,
                        dtype: "f32".to_string(),
                        shape: vec![8],
                        strides: vec![],
                        init_seed: None,
                        weight_ref: None,
                        weight_meta: None,
                    },
                ],
                scalar_words: vec![8],
                dependencies: vec![],
                expected_outputs: vec![ReplayOutputExpectationV1 {
                    buffer_index: 1,
                    sha256: None,
                    reference_file: Some("expected.bin".to_string()),
                    atol: Some(1e-5),
                    rtol: Some(1e-5),
                }],
            }],
            cpu_reference: None,
            warm_rebind_offsets: vec![],
        };
        std::fs::write(
            dir.join("bundle.json"),
            serde_json::to_string_pretty(&bundle).unwrap(),
        )
        .unwrap();

        // SAFETY: This fixture supplies the source, bounds and matching bindings.
        let report = unsafe {
            replay_bundle(
                &dir,
                &ReplayOptions {
                    backend_override: None,
                    warm_rebind: true,
                },
            )
        }
        .expect("Metal replay bundle must run cleanly");

        assert!(
            report.overall_ok,
            "Metal replay failed:\n{}",
            report.format_human()
        );
        assert_eq!(report.passed_launches, 1);
        assert_eq!(report.failed_launches, 0);
        assert_eq!(report.blocked_launches, 0);
        let l0 = &report.launches[0];
        assert!(l0.compile.as_ref().unwrap().compile_ok);
        assert!(l0.cold.as_ref().unwrap().exec_ok);
        assert!(l0.warm_rebind.as_ref().unwrap().warm_ok);
        assert!(l0.warm_rebind.as_ref().unwrap().rebind_ok);
        let corr = l0.correctness.as_ref().unwrap();
        assert!(corr.correctness_ok);
        assert_eq!(corr.outputs[0].reference_matched, Some(true));
        assert_eq!(corr.outputs[0].max_abs_err, Some(0.0));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fill_deterministic_bytes_encodes_finite_f16_and_rne_bf16() {
        let f16_bytes = fill_deterministic_bytes("f16", 4096, 12345);
        assert_eq!(f16_bytes.len(), 4096);
        assert_eq!(count_non_finite("f16", &f16_bytes), 0);

        let bf16_bytes = fill_deterministic_bytes("bf16", 4096, 12345);
        assert_eq!(bf16_bytes.len(), 4096);
        assert_eq!(count_non_finite("bf16", &bf16_bytes), 0);

        // Verify RNE ties-to-even for bf16:
        // even LSB + exact midpoint stays even; odd LSB + exact midpoint rounds up.
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f80_8001)), 0x3f81);

        // Verify f16 normal, subnormal, zero, and ties-to-even.
        assert_eq!(f32_to_f16_rne(1.0), 0x3c00);
        assert_eq!(f32_to_f16_rne(-0.5), 0xb800);
        assert_eq!(f32_to_f16_rne(0.0), 0x0000);
        assert_eq!(f32_to_f16_rne(f32::from_bits(0x3f80_1000)), 0x3c00);
        assert_eq!(f32_to_f16_rne(f32::from_bits(0x3f80_3000)), 0x3c02);
    }
}
