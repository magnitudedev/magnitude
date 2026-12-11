//! Cached `SimtBuilder`-emitted hardware micro-probe suite (`HardwareProfile`).
//!
//! Measures real device bandwidth, L2/SLC bandwidth, FP32 vector throughput,
//! legal opened matrix/MMA throughput, SFU `exp2` rate, shader clock, launch
//! overhead, and memory round-trip latency once per `(Identity, HARDWARE_PROBE_REV)`
//! in `ArtifactStore` (~25–30 ms cold, <0.1 ms warm).
//!
//! Invariants (DD 63 / DD 87 / Astra `mr278n #2`):
//! - Opened, probe-qualified features govern **legal ISA** (`target.supported_mmas`);
//!   empirical measured rates **only rank** legal schedules.
//! - Measured values are canonicalized to 3 significant figures (`round_sig3`)
//!   before persistence so `FourLayerCacheKey` never churns on thermal jitter.
//! - Read-only callers (`stored_hardware_profile`) never open a device and return
//!   `None` when calibration is absent (never guessed positive rates).

use std::sync::Arc;
use std::time::Instant;

use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::PtxEmitter;
use seismic_codegen::spirv::SpirvEmitter;
use seismic_codegen::{DirectLaunchAbi, KernelMeta, MmaOperand, PdlPolicy, SimtBuilder, SimtCmp};
use seismic_lang::device::{DeviceProperties, DeviceValues};
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::{ArtifactKey, ArtifactStore, ProgramEntry, ProgramSource};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{TargetContext, TargetPhysics};
use seismic_topology::{BackendName, Contract, Executor, Identity};

use crate::backends::{DevicePrograms, OpenedKind};
use crate::memory::DeviceStores;
use crate::storage::Allocation;

/// Revision of the micro-probe suite. Bump whenever probe kernels or formulas change.
pub const HARDWARE_PROBE_REV: u32 = 6;

/// Provenance-preserving L2 / SLC capacity estimate (`msxbjc`, `mwwpbu #6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum L2Capacity {
    /// Hardware or OS directly reported the exact shared L2/SLC cache size in bytes.
    Reported(u64),
    /// Working-set bandwidth sweep crossed a clear bandwidth knee at `bytes`.
    /// Reported honestly as a working-set knee rather than claiming shared L2
    /// tier attribution without a hardware API report (`mwwpbu #6`).
    WorkingSetKnee(u64),
    /// Working-set bandwidth sweep stayed above the high/low bandwidth midpoint
    /// through the largest tested working set (`bytes`) without crossing a knee.
    LowerBound(u64),
    /// No hardware report and working-set sweep did not observe a distinct
    /// cache bandwidth tier.
    Unknown,
}

impl L2Capacity {
    /// Effective byte budget for cache-aware scheduling, or `None` when unknown.
    pub const fn effective_bytes(self) -> Option<u64> {
        match self {
            Self::Reported(b) | Self::WorkingSetKnee(b) | Self::LowerBound(b) if b > 0 => Some(b),
            _ => None,
        }
    }
}

/// Classify L2/SLC capacity provenance from a hardware report and working-set
/// `(working_set_bytes, measured_bw_gb_s)` sweep samples.
pub fn classify_l2_sweep(
    reported_l2: u64,
    l2_bw_gb_s: f64,
    stream_bw_gb_s: f64,
    samples: &[(u64, f64)],
) -> L2Capacity {
    if reported_l2 > 0 {
        return L2Capacity::Reported(reported_l2);
    }
    if !(l2_bw_gb_s > stream_bw_gb_s * 1.15) {
        return L2Capacity::Unknown;
    }
    let threshold_bw = 0.5 * (l2_bw_gb_s + stream_bw_gb_s);
    let mut last_above: Option<u64> = None;
    let mut crossed_knee = false;
    for &(ws_bytes, ws_bw) in samples {
        if ws_bw >= threshold_bw {
            last_above = Some(ws_bytes);
        } else {
            crossed_knee = true;
            break;
        }
    }
    match (last_above, crossed_knee) {
        (Some(bytes), true) => L2Capacity::WorkingSetKnee(bytes),
        (Some(bytes), false) => L2Capacity::LowerBound(bytes),
        (None, _) => L2Capacity::Unknown,
    }
}

/// Empirically measured hardware rates for one opened device, persisted in
/// `ArtifactStore` under `(Identity, HARDWARE_PROBE_REV)`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HardwareProfile {
    /// Sustained DRAM / unified-memory streaming bandwidth in GB/s (L2-bypassing).
    pub stream_bw_gb_s: f64,
    /// L2 / SLC resident streaming bandwidth in GB/s.
    pub l2_bw_gb_s: f64,
    /// Peak FP32 vector FMA throughput in TFLOP/s (8-way independent chain).
    pub vec_fp32_tflops: f64,
    /// Peak legal opened FP16/BF16 MMA/NAX/CoopMat/SME2 throughput in TFLOP/s when
    /// empirically measured, or `None` (`Unknown`) when no legal MMA tuple is
    /// supported or the MMA probe failed (never silently replaced with
    /// `vec_fp32_tflops`).
    pub tc_tflops: Option<f64>,
    /// Peak legal opened INT8 (`S8 x S8 -> S32`) MMA/NAX/CoopMat throughput in
    /// TOP/s (10^12 ops/s) when empirically measured, or `None` when no legal S8
    /// MMA tuple is supported or the S8 MMA probe failed.
    pub tc_tflops_s8: Option<f64>,
    /// Transcendental SFU (`exp2`) ops per clock per SM/CU/core.
    pub sfu_ops_per_clk: f64,
    /// Measured core / shader clock frequency in GHz.
    pub clock_ghz: f64,
    /// Empty direct-launch overhead in microseconds (median over 64 launches).
    pub launch_overhead_us: f64,
    /// Dependent pointer-chase DRAM / unified-memory round-trip latency in ns.
    pub mem_latency_ns: f64,
    /// Effective L2 / SLC capacity with honest provenance (hardware-reported,
    /// sweep-measured knee, sweep lower bound, or unknown).
    pub l2_capacity: L2Capacity,
    /// Per-core L1 data cache capacity in bytes (OS-queried on CPU, `0` when unknown/GPU).
    pub l1d_bytes: u64,
}

impl HardwareProfile {
    /// Validate that every measured rate is finite and physically positive.
    pub fn validate(&self) -> Result<(), String> {
        if !self.stream_bw_gb_s.is_finite() || self.stream_bw_gb_s <= 0.0 {
            return Err("HardwareProfile::stream_bw_gb_s must be finite and > 0".into());
        }
        if !self.l2_bw_gb_s.is_finite() || self.l2_bw_gb_s <= 0.0 {
            return Err("HardwareProfile::l2_bw_gb_s must be finite and > 0".into());
        }
        if !self.vec_fp32_tflops.is_finite() || self.vec_fp32_tflops <= 0.0 {
            return Err("HardwareProfile::vec_fp32_tflops must be finite and > 0".into());
        }
        if let Some(tc) = self.tc_tflops {
            if !tc.is_finite() || tc <= 0.0 {
                return Err("HardwareProfile::tc_tflops must be finite and > 0 when present".into());
            }
        }
        if let Some(tc_s8) = self.tc_tflops_s8 {
            if !tc_s8.is_finite() || tc_s8 <= 0.0 {
                return Err(
                    "HardwareProfile::tc_tflops_s8 must be finite and > 0 when present".into(),
                );
            }
        }
        if !self.sfu_ops_per_clk.is_finite() || self.sfu_ops_per_clk <= 0.0 {
            return Err("HardwareProfile::sfu_ops_per_clk must be finite and > 0".into());
        }
        if !self.clock_ghz.is_finite() || self.clock_ghz <= 0.0 {
            return Err("HardwareProfile::clock_ghz must be finite and > 0".into());
        }
        if !self.launch_overhead_us.is_finite() || self.launch_overhead_us < 0.0 {
            return Err("HardwareProfile::launch_overhead_us must be finite and >= 0".into());
        }
        if !self.mem_latency_ns.is_finite() || self.mem_latency_ns <= 0.0 {
            return Err("HardwareProfile::mem_latency_ns must be finite and > 0".into());
        }
        Ok(())
    }

    /// Effective compute ceiling in TFLOP/s for roofline/cost consumers:
    /// measured `tc_tflops` when available, otherwise measured `vec_fp32_tflops`.
    pub fn effective_compute_tflops(&self) -> f64 {
        self.tc_tflops
            .map(|tc| tc.max(self.vec_fp32_tflops))
            .unwrap_or(self.vec_fp32_tflops)
            .max(1e-3)
    }

    /// Canonicalize all floating-point rates to 3 significant figures so
    /// downstream cache keys (`FourLayerCacheKey`) stay stable across runs.
    pub fn canonicalize(self) -> Self {
        Self {
            stream_bw_gb_s: round_sig3(self.stream_bw_gb_s).max(0.1),
            l2_bw_gb_s: round_sig3(self.l2_bw_gb_s).max(0.1),
            vec_fp32_tflops: round_sig3(self.vec_fp32_tflops).max(1e-3),
            tc_tflops: self.tc_tflops.map(|v| round_sig3(v).max(1e-3)),
            tc_tflops_s8: self.tc_tflops_s8.map(|v| round_sig3(v).max(1e-3)),
            sfu_ops_per_clk: round_sig3(self.sfu_ops_per_clk).max(0.1),
            clock_ghz: round_sig3(self.clock_ghz).clamp(0.1, 10.0),
            launch_overhead_us: round_sig3(self.launch_overhead_us.max(0.0)),
            mem_latency_ns: round_sig3(self.mem_latency_ns).max(1.0),
            l2_capacity: self.l2_capacity,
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

/// Read-only lookup of a cached [`HardwareProfile`] from `store` without opening
/// the device. Returns `None` if absent or corrupt.
pub fn stored_hardware_profile(
    store: &dyn ArtifactStore,
    identity: &Identity,
) -> Option<HardwareProfile> {
    let key = hardware_profile_key(identity, HARDWARE_PROBE_REV);
    let bytes = store.get(crate::probes::NAMESPACE, &key)?;
    match postcard::from_bytes::<HardwareProfile>(&bytes) {
        Ok(profile) if profile.validate().is_ok() => Some(profile),
        Ok(_) => {
            crate::probes::record_probe_miss();
            tracing::warn!(
                "artifact store: hardware_profile {}/{} failed validation; treating as miss",
                crate::probes::NAMESPACE,
                key.as_str()
            );
            None
        }
        Err(error) => {
            crate::probes::record_probe_miss();
            tracing::warn!(
                "artifact store: hardware_profile {}/{} failed to decode ({error}); treating as miss",
                crate::probes::NAMESPACE,
                key.as_str()
            );
            None
        }
    }
}

/// Persist a canonicalized [`HardwareProfile`] into `store`.
pub fn store_hardware_profile(
    store: &dyn ArtifactStore,
    identity: &Identity,
    profile: HardwareProfile,
) {
    let canonical = profile.canonicalize();
    let key = hardware_profile_key(identity, HARDWARE_PROBE_REV);
    if let Ok(bytes) = postcard::to_allocvec(&canonical) {
        let _ = store.put(crate::probes::NAMESPACE, &key, &bytes);
    }
}

/// Assemble a validated [`TargetPhysics`] from a measured [`HardwareProfile`]
/// and exact hardware-reported structural geometry from `DeviceProperties`,
/// `TargetContext`, and opened `TargetCapabilities` (zero guessed rates).
pub fn target_physics_from_hardware_profile(
    profile: &HardwareProfile,
    props: &DeviceProperties,
    target: &TargetContext,
    caps: TargetCapabilities,
) -> TargetPhysics {
    let values: &dyn DeviceValues = props;
    let num_sms = u32::try_from(values.value("units")).unwrap_or(u32::MAX).max(1);
    let subgroup_width = target.supported_subgroup_sizes[0].max(1);
    let reported_l2 = match props {
        DeviceProperties::Cuda(cuda) => cuda.value("l2_bytes"),
        _ => 0,
    };
    let l2_bytes = if reported_l2 > 0 {
        reported_l2
    } else {
        profile.l2_capacity.effective_bytes().unwrap_or(0)
    };

    let clock_ghz = profile.clock_ghz.max(0.1);
    let tc_tflops = profile.effective_compute_tflops();
    let tc_fma_ops_per_clk =
        ((tc_tflops * 1000.0) / (2.0 * f64::from(num_sms) * clock_ghz)).max(1.0);

    let (has_pdl, dynamic_caching_union_tax, has_opaque_cooperative_tensor, max_warps_per_sm) =
        match caps.backend {
            BackendTarget::Cuda { sm_arch, .. } => {
                let threads_per_unit = match props {
                    DeviceProperties::Cuda(cuda) => {
                        u32::try_from(cuda.value("threads_per_unit"))
                            .unwrap_or(target.max_threads_per_cta)
                            .max(target.max_threads_per_cta)
                    }
                    _ => target.max_threads_per_cta,
                };
                let max_warps = (threads_per_unit / subgroup_width).clamp(1, 64);
                (sm_arch >= 90, false, false, max_warps)
            }
            BackendTarget::Metal { gpu_family, .. } => {
                let max_warps = (target.max_threads_per_cta / subgroup_width).clamp(1, 64);
                (false, true, gpu_family >= 10, max_warps)
            }
            BackendTarget::Vulkan { .. } => {
                let max_warps = (target.max_threads_per_cta / subgroup_width).clamp(1, 64);
                (false, false, false, max_warps)
            }
            BackendTarget::Cpu { .. } => {
                (false, false, false, target.max_ctas_per_sm.max(1))
            }
        };

    let physics = TargetPhysics {
        num_sms,
        l2_bytes,
        stream_bw_gb_s: profile.stream_bw_gb_s.max(0.1),
        vec_fp32_tflops: profile.vec_fp32_tflops.max(1e-3),
        tc_tflops,
        tc_fma_ops_per_clk,
        sfu_ops_per_clk: profile.sfu_ops_per_clk.max(0.1),
        clock_ghz,
        launch_overhead_us: profile.launch_overhead_us.max(0.0),
        has_pdl,
        dynamic_caching_union_tax,
        has_opaque_cooperative_tensor,
        active_operand_bytes: 2,
        mem_latency_ns: profile.mem_latency_ns.max(1.0),
        l2_bw_gb_s: profile.l2_bw_gb_s.max(profile.stream_bw_gb_s).max(0.1),
        max_warps_per_sm,
        max_load_vector_bytes: 16,
    };
    debug_assert!(physics.validate().is_ok());
    physics
}

/// Load a cached [`HardwareProfile`] for `(identity, HARDWARE_PROBE_REV)` or
/// run the micro-probe suite on the freshly opened device, persist it, and
/// assemble [`TargetPhysics`].
pub(crate) fn load_or_probe(
    store: &dyn ArtifactStore,
    identity: &Identity,
    info: &Executor,
    kind: &OpenedKind,
    props: &DeviceProperties,
    programs: &DevicePrograms,
    memory: &DeviceStores,
) -> Result<(HardwareProfile, TargetPhysics), ExecutionError> {
    let (target, caps) = crate::compile_bridge::target_from_opened_parts(info, kind, props, 1);
    if let Some(profile) = stored_hardware_profile(store, identity) {
        let physics = target_physics_from_hardware_profile(&profile, props, &target, caps);
        return Ok((profile, physics));
    }

    crate::probes::record_probe_run();
    let measured = match kind {
        OpenedKind::Cpu(opened) => probe_cpu(opened.executor().workers(), Some(opened.executor()), props),
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(opened) => {
            probe_gpu(kind, programs, memory, props, &target, caps, opened.info().language())?
        }
        OpenedKind::Cuda(_) => {
            probe_gpu_non_metal(kind, programs, memory, props, &target, caps)?
        }
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(_) => {
            probe_gpu_non_metal(kind, programs, memory, props, &target, caps)?
        }
    };
    let canonical = measured.canonicalize();
    store_hardware_profile(store, identity, canonical);
    let physics = target_physics_from_hardware_profile(&canonical, props, &target, caps);
    Ok((canonical, physics))
}

// ---------------------------------------------------------------------------
// SimtBuilder Micro-Probe Kernels (Zero-nvrtc / Zero-glslang)
// ---------------------------------------------------------------------------

fn probe_meta(block_threads: u32, subgroup_size: u32) -> KernelMeta {
    KernelMeta {
        block_threads,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(subgroup_size),
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    }
}

/// Probe 1: 0-work 1-CTA × 1-thread empty kernel for direct-launch overhead.
fn emit_launch_overhead<B: SimtBuilder>(b: &B, subgroup_size: u32) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(1, subgroup_size));
    Ok(())
}

/// Probe 2 & 3: 128-bit `ld_global_v4_u32` streaming read kernel.
/// ABI: `buf_0` = src (`vec4_count * 16` bytes), `buf_1` = tiny sink,
/// `word[0]` = `vec4_count` (u32), `word[1]` = `iters` (u32), `word[2]` = `grid_threads` (u32).
fn emit_stream_bw<B: SimtBuilder>(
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

    let cta_stride = b.const_u32(block_threads);
    b.for_loop_u32(b.const_u32(0), iters, c1, None, |b, it| {
        // For the cache-resident working-set probe (`!streaming`), rotate each
        // CTA across distinct cache lines on every outer iteration so lanes do
        // not simply reread their own private L1 lines (`mwwpbu #6`).
        let rot = if streaming {
            b.const_u32(0)
        } else {
            b.rem_u32(b.mul_u32(it, cta_stride), vec4_count)
        };
        b.for_loop_u32(gid, vec4_count, grid_threads, Some(4), |b, idx| {
            let eff_idx = if streaming {
                idx
            } else {
                let shifted = b.add_u32(idx, rot);
                let in_bounds = b.cmp_u32(SimtCmp::Lt, shifted, vec4_count);
                b.selp_u32(shifted, b.sub_u32(shifted, vec4_count), in_bounds)
            };
            let byte_off = b.shl_u32(eff_idx, c4);
            let win = seismic_codegen::Window16B::from_proven_alignment(src, byte_off, 16, 16)
                .map_err(|e| format!("probe 16B window: {e}"))?;
            let v = b.ld_global_v4_u32(win, streaming);
            let x0 = b.xor_u32(v[0], v[1]);
            let x1 = b.xor_u32(v[2], v[3]);
            let x = b.xor_u32(x0, x1);
            b.assign_u32(acc, b.xor_u32(acc, x));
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

/// Probe 4a: 8-way independent unrolled FP32 FMA register throughput kernel.
/// ABI: `buf_0` = tiny sink, `word[0]` = `iters`.
fn emit_vec_fma<B: SimtBuilder>(
    b: &B,
    block_threads: u32,
    subgroup_size: u32,
) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(block_threads, subgroup_size));
    let dst = b.load_buf_base(0);
    let iters = b.load_param_u32(0);
    let gid = b.add_u32(
        b.mul_u32(b.ctaid_x(), b.const_u32(block_threads)),
        b.tid_x(),
    );

    let a = b.const_f32(1.000_001);
    let c = b.const_f32(0.000_001);
    let mut accs = Vec::with_capacity(8);
    for i in 0..8u32 {
        accs.push(b.alloc_f32(b.const_f32(1.0 + (i as f32) * 0.01)));
    }
    b.for_loop_u32(b.const_u32(0), iters, b.const_u32(1), Some(4), |b, _| {
        for &acc in &accs {
            b.assign_f32(acc, b.fma_f32(acc, a, c));
        }
        Ok(())
    })?;

    let mut sum = accs[0];
    for &acc in &accs[1..] {
        sum = b.add_f32(sum, acc);
    }
    let sink_off = b.shl_u32(gid, b.const_u32(2));
    b.st_global_f32(dst, sink_off, sum);
    Ok(())
}

/// Probe 4b: 1-way dependent FP32 FMA latency chain for shader clock measurement.
/// ABI: `buf_0` = tiny sink, `word[0]` = `iters`.
fn emit_fma_latency<B: SimtBuilder>(b: &B, subgroup_size: u32) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(subgroup_size, subgroup_size));
    let dst = b.load_buf_base(0);
    let iters = b.load_param_u32(0);
    let a = b.const_f32(0.999_999);
    let c = b.const_f32(0.000_001);
    let acc = b.alloc_f32(b.const_f32(1.0));

    b.for_loop_u32(b.const_u32(0), iters, b.const_u32(1), None, |b, _| {
        // 8 serial dependent FMAs per loop iteration amortize loop-branch overhead.
        for _ in 0..8 {
            b.assign_f32(acc, b.fma_f32(acc, a, c));
        }
        Ok(())
    })?;

    let sink_off = b.shl_u32(b.tid_x(), b.const_u32(2));
    b.st_global_f32(dst, sink_off, acc);
    Ok(())
}

/// Probe 4c: 4-way unrolled SFU `exp2_f32` throughput kernel.
/// ABI: `buf_0` = tiny sink, `word[0]` = `iters`.
fn emit_sfu_exp2<B: SimtBuilder>(
    b: &B,
    block_threads: u32,
    subgroup_size: u32,
) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(block_threads, subgroup_size));
    let dst = b.load_buf_base(0);
    let iters = b.load_param_u32(0);
    let gid = b.add_u32(
        b.mul_u32(b.ctaid_x(), b.const_u32(block_threads)),
        b.tid_x(),
    );

    let scale = b.const_f32(0.125);
    let bias = b.const_f32(-0.25);
    let mut accs = Vec::with_capacity(4);
    for i in 0..4u32 {
        accs.push(b.alloc_f32(b.const_f32(0.1 * (i as f32 + 1.0))));
    }
    b.for_loop_u32(b.const_u32(0), iters, b.const_u32(1), Some(4), |b, _| {
        for &acc in &accs {
            let e = b.exp2_f32(acc);
            b.assign_f32(acc, b.fma_f32(e, scale, bias));
        }
        Ok(())
    })?;

    let sum0 = b.add_f32(accs[0], accs[1]);
    let sum1 = b.add_f32(accs[2], accs[3]);
    let sum = b.add_f32(sum0, sum1);
    let sink_off = b.shl_u32(gid, b.const_u32(2));
    b.st_global_f32(dst, sink_off, sum);
    Ok(())
}

/// Probe 5: Legal opened MMA / cooperative-matrix micro-kernel (`mr278n #2`).
/// Strictly emits only a `MmaSpec` already present in `target.supported_mmas`.
/// ABI: `buf_0` = tiny output sink (`m * n * 4` bytes), `word[0]` = `iters`.
fn emit_tc_mma<B: SimtBuilder>(
    b: &B,
    spec: MmaSpec,
    block_threads: u32,
    subgroup_size: u32,
) -> Result<(), String> {
    let elem_bytes: u32 = match spec.a {
        MmaElem::F16 | MmaElem::BF16 => 2,
        MmaElem::S8 => 1,
        _ => return Err("unsupported probe MMA element type".into()),
    };
    let a_row_stride = (spec.k * elem_bytes).max(16).next_multiple_of(16);
    let b_row_stride = (spec.n * elem_bytes).max(16).next_multiple_of(16);
    let a_bytes = (spec.m * a_row_stride).max(64);
    let b_bytes = (spec.k * b_row_stride).max(64);
    let mut meta = probe_meta(block_threads, subgroup_size);
    meta.max_smem_bytes = a_bytes + b_bytes + 64;
    b.set_kernel_meta(meta);

    let dst = b.load_buf_base(0);
    let iters = b.load_param_u32(0);

    let smem_a = b.shared_alloc("probe_a", 16, a_bytes);
    let smem_b = b.shared_alloc("probe_b", 16, b_bytes);
    // Initialize every word of both operand tiles so no lane reads
    // uninitialized shared memory (finite non-zero values matching `spec.a`).
    let init_word = match spec.a {
        MmaElem::F16 => 0x3C00_3C00u32,
        MmaElem::BF16 => 0x3F80_3F80u32,
        MmaElem::S8 => 0x0101_0101u32,
        _ => 0x3C00_3C00u32,
    };
    let a_words = a_bytes.div_ceil(4);
    let b_words = b_bytes.div_ceil(4);
    let c_bt = b.const_u32(block_threads);
    let c_fill = b.const_u32(init_word);
    let c2 = b.const_u32(2);
    b.for_loop_u32(b.tid_x(), b.const_u32(a_words), c_bt, None, |b, wi| {
        let off = b.add_u32(smem_a, b.shl_u32(wi, c2));
        b.st_shared_u32(off, c_fill);
        Ok(())
    })?;
    b.for_loop_u32(b.tid_x(), b.const_u32(b_words), c_bt, None, |b, wi| {
        let off = b.add_u32(smem_b, b.shl_u32(wi, c2));
        b.st_shared_u32(off, c_fill);
        Ok(())
    })?;
    b.barrier_shared();

    let op_a = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: a_row_stride,
        transpose: false,
        elem_dtype: spec.a,
    };
    let op_b = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: b_row_stride,
        transpose: false,
        elem_dtype: spec.b,
    };

    let mut acc = b.mma_zero(spec)?;
    // Unroll 4 MMA steps in-loop to saturate tensor-core issue queue.
    // Note: since `MmaAcc` is opaque, we emit a fixed 16-step sequence per
    // outer iteration via sequential accumulation.
    let _ = iters;
    for _ in 0..64 {
        acc = b.mma_step(spec, &op_a, &op_b, acc, None)?;
    }

    // Every timed workgroup/subgroup writes its accumulated MMA tile to its own
    // non-aliasing output tile `dst[sg_global_id * tile_bytes..]` so drivers
    // cannot dead-code-eliminate the MMA loop and no two CTAs/subgroups race.
    let subgroups_per_cta = (block_threads / subgroup_size).max(1);
    let sg_global_id = if subgroups_per_cta == 1 {
        b.ctaid_x()
    } else {
        let sg_local = if subgroup_size.is_power_of_two() {
            b.shr_u32(b.tid_x(), b.const_u32(subgroup_size.trailing_zeros()))
        } else {
            b.cvt_u64_to_u32(b.div_u64(
                b.cvt_u32_to_u64(b.tid_x()),
                b.const_u64(u64::from(subgroup_size)),
            ))
        };
        b.add_u32(b.mul_u32(b.ctaid_x(), b.const_u32(subgroups_per_cta)), sg_local)
    };
    let tile_bytes = spec.m * spec.n * 4;
    let cta_dst = b.add_base_u64(dst, b.mul_wide_u32(sg_global_id, b.const_u32(tile_bytes)));
    b.mma_store_global_masked(
        spec,
        &acc,
        cta_dst,
        b.const_u32(0),
        b.const_u64(u64::from(spec.n) * 4),
        b.const_u32(spec.m),
        b.const_u32(spec.n),
    )?;
    Ok(())
}

/// Probe 6: Single-thread dependent pointer-chase across DRAM / unified memory.
/// ABI: `buf_0` = cyclic next-byte-offset array (`u32`), `buf_1` = tiny sink,
/// `word[0]` = `steps`.
fn emit_mem_latency<B: SimtBuilder>(b: &B, subgroup_size: u32) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(1, subgroup_size));
    let chain = b.load_buf_base(0);
    let dst = b.load_buf_base(1);
    let steps = b.load_param_u32(0);

    let idx = b.alloc_u32(b.const_u32(0));
    b.for_loop_u32(b.const_u32(0), steps, b.const_u32(1), None, |b, _| {
        let next = b.ld_global_u32(chain, idx, true);
        b.assign_u32(idx, next);
        Ok(())
    })?;
    b.st_global_u32(dst, b.const_u32(0), idx);
    Ok(())
}

/// Pick the best legal probe-safe FP16/BF16 `MmaSpec` from the opened device's
/// probe-qualified `target.supported_mmas` (`mr278n #2`).
fn select_probe_mma(target: &TargetContext) -> Option<MmaSpec> {
    target
        .supported_mmas
        .iter()
        .copied()
        .filter(|m| {
            !m.block_scaled
                && matches!(m.a, MmaElem::F16 | MmaElem::BF16)
                && m.a == m.b
                && m.acc == MmaElem::F32
        })
        .max_by_key(|m| (m.m * m.n * m.k, matches!(m.a, MmaElem::F16) as u32))
}

/// Pick the best legal probe-safe INT8 (`S8 x S8 -> S32`) `MmaSpec` from the
/// opened device's probe-qualified `target.supported_mmas`.
fn select_probe_mma_s8(target: &TargetContext) -> Option<MmaSpec> {
    target
        .supported_mmas
        .iter()
        .copied()
        .filter(|m| {
            !m.block_scaled
                && matches!(m.a, MmaElem::S8)
                && matches!(m.b, MmaElem::S8)
                && matches!(m.acc, MmaElem::S32)
        })
        .max_by_key(|m| m.m * m.n * m.k)
}

// ---------------------------------------------------------------------------
// GPU Micro-Probe Runner (Metal / CUDA / Vulkan)
// ---------------------------------------------------------------------------

struct CompiledProbeSource {
    source: ProgramSource,
    entry: ProgramEntry,
}

fn emit_probe_for_backend(
    backend: BackendTarget,
    symbol: &str,
    abi: DirectLaunchAbi,
    block_threads: u32,
    codegen_floor: crate::compile_bridge::BackendCodegenFloor,
    build_msl: impl FnOnce(&MslEmitter) -> Result<(), String>,
    build_ptx: impl FnOnce(&PtxEmitter) -> Result<(), String>,
    build_spirv: impl FnOnce(&SpirvEmitter) -> Result<(), String>,
) -> Result<CompiledProbeSource, String> {
    let entry_symbol = match backend {
        BackendTarget::Vulkan { .. } => "main".to_string(),
        _ => symbol.to_string(),
    };
    let entry = ProgramEntry {
        symbol: entry_symbol.clone(),
        group_size: Some([block_threads, 1, 1]),
        constants: Vec::new(),
    };
    let text = match backend {
        BackendTarget::Cuda { sm_arch, .. } => {
            let ptx_target = codegen_floor.resolve_ptx_target(sm_arch);
            let emitter = PtxEmitter::new(ptx_target, symbol, abi);
            build_ptx(&emitter)?;
            emitter.try_finish_module()?.ptx
        }
        BackendTarget::Metal { gpu_family, .. } => {
            let version = codegen_floor.resolve_msl_version(gpu_family);
            let emitter = MslEmitter::new(version, symbol, abi);
            build_msl(&emitter)?;
            emitter.try_finish()?
        }
        BackendTarget::Vulkan {
            subgroup_size,
            has_coop_mat,
            has_int_dot,
            has_bf16,
            ..
        } => {
            let spirv_target = codegen_floor.resolve_spirv_target(
                subgroup_size,
                has_coop_mat,
                has_int_dot,
                has_bf16,
            );
            let emitter = SpirvEmitter::new(spirv_target, "main", abi)
                .with_s8_coop_mat_saturating(codegen_floor.vulkan_s8_coop_mat_saturating);
            build_spirv(&emitter)?;
            let module = emitter.try_finish()?;
            crate::compile_bridge::register_spirv_words(&module.words)
        }
        BackendTarget::Cpu { .. } => return Err("CPU uses native probe runner".into()),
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
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        ExecutionError::SubmissionFailed("no candidate probe buffer size succeeded".into())
    }))
}

/// Fill `alloc` with a 256-byte strided cyclic permutation of byte offsets for
/// dependent pointer-chase latency probing.
fn init_pointer_chase_buffer(alloc: &Allocation, bytes: u64) -> Result<(), ExecutionError> {
    const STRIDE: usize = 256;
    let total = (bytes as usize) & !(STRIDE - 1);
    let nodes = total / STRIDE;
    if nodes < 2 {
        return Ok(());
    }
    // Simple deterministic LCG permutation (Sattolo-style cycle via coprime step).
    let mut host = vec![0u8; total];
    let step = (nodes / 3).max(1) | 1;
    let mut step_coprime = step;
    while gcd(step_coprime, nodes) != 1 {
        step_coprime += 1;
    }
    for i in 0..nodes {
        let next = (i + step_coprime) % nodes;
        let next_byte_off = (next * STRIDE) as u32;
        let off = i * STRIDE;
        host[off..off + 4].copy_from_slice(&next_byte_off.to_le_bytes());
    }
    alloc.storage().write(0, &host)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn pack_words(words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Time `reps` back-to-back launches of one formed probe kernel on the opened GPU.
fn time_gpu_probe(
    kind: &OpenedKind,
    programs: &DevicePrograms,
    probe: &CompiledProbeSource,
    buffers: &[&Allocation],
    words: &[u64],
    groups: [u64; 3],
    threads: [u64; 3],
    reps: usize,
) -> Result<f64, ExecutionError> {
    let word_bytes = pack_words(words);
    match (kind, programs) {
        #[cfg(target_os = "macos")]
        (OpenedKind::Metal(opened), DevicePrograms::Metal { metal }) => {
            let formed = metal
                .programs()
                .form(std::slice::from_ref(&probe.source))
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe form: {e}")))?;
            let (pipelines, idx) = formed[0].program(&probe.entry);
            let pipeline = &pipelines[idx];
            let typed: Vec<(&seismic_metal::MetalBuffer, u64)> = buffers
                .iter()
                .map(|a| (crate::backends::metal_buffer(a), 0u64))
                .collect();
            // Warmup 1 launch.
            let mut warm = seismic_metal::DirectBatch::new(opened.service())?;
            warm.encode(&seismic_metal::DirectLaunch {
                pipeline,
                buffers: &typed,
                words: &word_bytes,
                scalar_results: None,
                threadgroups: groups,
                grid: None,
                threads_per_threadgroup: threads,
                threadgroup_bytes: 0,
            })?;
            warm.commit().finish()?;

            // Measured batch (`observed` uses GPU timestamps).
            let mut batch = seismic_metal::DirectBatch::observed(opened.service())?;
            for _ in 0..reps {
                batch.encode(&seismic_metal::DirectLaunch {
                    pipeline,
                    buffers: &typed,
                    words: &word_bytes,
                    scalar_results: None,
                    threadgroups: groups,
                    grid: None,
                    threads_per_threadgroup: threads,
                    threadgroup_bytes: 0,
                })?;
            }
            let sub = batch.commit();
            sub.finish()?;
            sub.device_seconds()
        }
        (OpenedKind::Cuda(opened), DevicePrograms::Cuda { cuda_ptx, .. }) => {
            let formed = cuda_ptx
                .programs()
                .form(std::slice::from_ref(&probe.source))
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe form: {e}")))?;
            let (module, function) = formed[0].program(&probe.entry);
            let typed: Vec<(&seismic_cuda::Buffer, u64)> = buffers
                .iter()
                .map(|a| (crate::backends::cuda_buffer(a), 0u64))
                .collect();
            let launch = seismic_cuda::direct::DirectLaunch {
                module,
                function,
                buffers: &typed,
                words: &word_bytes,
                scalar_results: None,
                grid: groups,
                block: threads,
                shared_bytes: 0,
            };
            let mut warm = seismic_cuda::direct::DirectBatch::unobserved(
                opened.service(),
                seismic_cuda::NativeStream::Compute,
            )?;
            warm.launch(&launch)?;
            warm.commit()?.finish()?;

            let mut batch = seismic_cuda::direct::DirectBatch::new(
                opened.service(),
                seismic_cuda::NativeStream::Compute,
            )?;
            for _ in 0..reps {
                batch.launch(&launch)?;
            }
            let sub = batch.commit()?;
            sub.finish()?;
            sub.device_seconds()
        }
        #[cfg(not(target_os = "macos"))]
        (OpenedKind::Vulkan(opened), DevicePrograms::Vulkan { vulkan_spirv, .. }) => {
            let formed = vulkan_spirv
                .programs()
                .form(std::slice::from_ref(&probe.source))
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe form: {e}")))?;
            let (module, function) = formed[0].program(&probe.entry);
            let typed: Vec<(&seismic_vulkan::Buffer, u64)> = buffers
                .iter()
                .map(|a| (crate::backends::vulkan_buffer(a), 0u64))
                .collect();
            let launch = seismic_vulkan::direct::DirectLaunch {
                module,
                function,
                buffers: &typed,
                words: &word_bytes,
                scalar_results: None,
                groups,
                grid: None,
            };
            let mut warm = seismic_vulkan::direct::DirectBatch::unmeasured(opened.service())?;
            warm.launch(&launch)?;
            warm.commit()?.finish()?;

            let mut batch = seismic_vulkan::direct::DirectBatch::new(opened.service())?;
            for _ in 0..reps {
                batch.launch(&launch)?;
            }
            let sub = batch.commit()?;
            sub.finish()?;
            sub.device_seconds()
        }
        _ => Err(ExecutionError::SubmissionFailed(
            "mismatched OpenedKind and DevicePrograms during hardware probe".into(),
        )),
    }
}

#[cfg(target_os = "macos")]
fn probe_gpu(
    kind: &OpenedKind,
    programs: &DevicePrograms,
    memory: &DeviceStores,
    props: &DeviceProperties,
    target: &TargetContext,
    caps: TargetCapabilities,
    metal_lang: seismic_metal::device_info::LanguageVersion,
) -> Result<HardwareProfile, ExecutionError> {
    probe_gpu_inner(kind, programs, memory, props, target, caps, Some(metal_lang))
}

fn probe_gpu_non_metal(
    kind: &OpenedKind,
    programs: &DevicePrograms,
    memory: &DeviceStores,
    props: &DeviceProperties,
    target: &TargetContext,
    caps: TargetCapabilities,
) -> Result<HardwareProfile, ExecutionError> {
    probe_gpu_inner(
        kind,
        programs,
        memory,
        props,
        target,
        caps,
        #[cfg(target_os = "macos")]
        None,
    )
}

fn probe_gpu_inner(
    kind: &OpenedKind,
    programs: &DevicePrograms,
    memory: &DeviceStores,
    props: &DeviceProperties,
    target: &TargetContext,
    caps: TargetCapabilities,
    #[cfg(target_os = "macos")] metal_lang: Option<seismic_metal::device_info::LanguageVersion>,
) -> Result<HardwareProfile, ExecutionError> {
    let values: &dyn DeviceValues = props;
    let num_sms = u32::try_from(values.value("units")).unwrap_or(1).max(1);
    let subgroup_size = target.supported_subgroup_sizes[0].max(1);
    let block_threads = 256u32.min(target.max_threads_per_cta.max(subgroup_size));
    let reported_l2 = match props {
        DeviceProperties::Cuda(cuda) => cuda.value("l2_bytes"),
        _ => 0,
    };
    let l2_hint = if reported_l2 > 0 {
        reported_l2
    } else {
        (u64::from(num_sms) * 1024 * 1024).clamp(4 * 1024 * 1024, 64 * 1024 * 1024)
    };

    // Allocate one reusable DRAM buffer + one non-aliasing sink buffer sized
    // for all active probe threads and MMA output tiles.
    let desired_stream = (l2_hint.saturating_mul(4)).clamp(16 * 1024 * 1024, 64 * 1024 * 1024);
    let (big_buf, big_bytes) = allocate_probe_buffer(
        kind,
        memory,
        &[desired_stream, 32 * 1024 * 1024, 16 * 1024 * 1024, 4 * 1024 * 1024, 1024 * 1024],
    )?;
    let desired_ctas = u64::from(num_sms).saturating_mul(8).max(32);
    let thread_sink_bytes = desired_ctas
        .saturating_mul(u64::from(block_threads))
        .saturating_mul(4);
    let mma_threads_hint = match caps.backend {
        BackendTarget::Vulkan { .. } => subgroup_size.max(64).next_multiple_of(64),
        _ => subgroup_size,
    };
    let mma_subgroups_hint = u64::from((mma_threads_hint / subgroup_size).max(1));
    let mma_sink_bytes = [select_probe_mma(target), select_probe_mma_s8(target)]
        .into_iter()
        .flatten()
        .map(|spec| {
            desired_ctas
                .saturating_mul(mma_subgroups_hint)
                .saturating_mul(u64::from(spec.m * spec.n * 4))
        })
        .max()
        .unwrap_or(0);
    let desired_sink_bytes = thread_sink_bytes.max(mma_sink_bytes).max(65536);
    let (sink_buf, sink_bytes) = allocate_probe_buffer(
        kind,
        memory,
        &[desired_sink_bytes, 2 * 1024 * 1024, 512 * 1024, 65536, 4096],
    )?;
    let max_thread_ctas = (sink_bytes / (u64::from(block_threads) * 4)).max(1);

    let mut codegen_floor =
        crate::compile_bridge::BackendCodegenFloor::from_opened_kind(kind, props, target, &caps);
    #[cfg(target_os = "macos")]
    if let Some(lang) = metal_lang {
        codegen_floor = codegen_floor.with_metal_msl_version(match lang {
            seismic_metal::device_info::LanguageVersion::V4_0
            | seismic_metal::device_info::LanguageVersion::V4_1 => MslVersion::Metal4_0,
            seismic_metal::device_info::LanguageVersion::V3_2 => MslVersion::Metal3_2,
            _ => MslVersion::Metal3_1,
        });
    }

    // Emit all 7 core probes first and form them in a single batch so Metal/CUDA/Vulkan
    // compile them in parallel on the formation worker pool instead of serially.
    let launch_probe = emit_probe_for_backend(
        caps.backend,
        "seismic_probe_launch",
        DirectLaunchAbi::new(0, 0),
        1,
        codegen_floor,
        |b| emit_launch_overhead(b, subgroup_size),
        |b| emit_launch_overhead(b, subgroup_size),
        |b| emit_launch_overhead(b, subgroup_size),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let stream_ctas = desired_ctas.min(max_thread_ctas);
    let stream_threads = stream_ctas * u64::from(block_threads);
    let stream_vec4s = big_bytes / 16;
    let stream_probe = emit_probe_for_backend(
        caps.backend,
        "seismic_probe_stream_bw",
        DirectLaunchAbi::new(2, 3),
        block_threads,
        codegen_floor,
        |b| emit_stream_bw(b, block_threads, subgroup_size, true),
        |b| emit_stream_bw(b, block_threads, subgroup_size, true),
        |b| emit_stream_bw(b, block_threads, subgroup_size, true),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let l2_ws_bytes = (l2_hint / 4).clamp(64 * 1024, 2 * 1024 * 1024).min(big_bytes);
    let l2_vec4s = (l2_ws_bytes / 16).max(1);
    let l2_iters = 32u64;
    let l2_probe = emit_probe_for_backend(
        caps.backend,
        "seismic_probe_l2_bw",
        DirectLaunchAbi::new(2, 3),
        block_threads,
        codegen_floor,
        |b| emit_stream_bw(b, block_threads, subgroup_size, false),
        |b| emit_stream_bw(b, block_threads, subgroup_size, false),
        |b| emit_stream_bw(b, block_threads, subgroup_size, false),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let fma_ctas = desired_ctas.min(max_thread_ctas);
    let fma_iters = 512u64;
    let fma_probe = emit_probe_for_backend(
        caps.backend,
        "seismic_probe_vec_fma",
        DirectLaunchAbi::new(1, 1),
        block_threads,
        codegen_floor,
        |b| emit_vec_fma(b, block_threads, subgroup_size),
        |b| emit_vec_fma(b, block_threads, subgroup_size),
        |b| emit_vec_fma(b, block_threads, subgroup_size),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let lat_iters = 2048u64;
    let lat_probe = emit_probe_for_backend(
        caps.backend,
        "seismic_probe_fma_lat",
        DirectLaunchAbi::new(1, 1),
        subgroup_size,
        codegen_floor,
        |b| emit_fma_latency(b, subgroup_size),
        |b| emit_fma_latency(b, subgroup_size),
        |b| emit_fma_latency(b, subgroup_size),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let sfu_iters = 256u64;
    let sfu_probe = emit_probe_for_backend(
        caps.backend,
        "seismic_probe_sfu_exp2",
        DirectLaunchAbi::new(1, 1),
        block_threads,
        codegen_floor,
        |b| emit_sfu_exp2(b, block_threads, subgroup_size),
        |b| emit_sfu_exp2(b, block_threads, subgroup_size),
        |b| emit_sfu_exp2(b, block_threads, subgroup_size),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    let chase_steps = 4096u64;
    let chase_probe = emit_probe_for_backend(
        caps.backend,
        "seismic_probe_mem_lat",
        DirectLaunchAbi::new(2, 1),
        1,
        codegen_floor,
        |b| emit_mem_latency(b, subgroup_size),
        |b| emit_mem_latency(b, subgroup_size),
        |b| emit_mem_latency(b, subgroup_size),
    )
    .map_err(ExecutionError::SubmissionFailed)?;

    // Batch-form all 7 core probes in parallel (caches them inside `programs`).
    let core_sources = [
        launch_probe.source.clone(),
        stream_probe.source.clone(),
        l2_probe.source.clone(),
        fma_probe.source.clone(),
        lat_probe.source.clone(),
        sfu_probe.source.clone(),
        chase_probe.source.clone(),
    ];
    match (kind, programs) {
        #[cfg(target_os = "macos")]
        (OpenedKind::Metal(_), DevicePrograms::Metal { metal }) => {
            let _ = metal
                .programs()
                .form(&core_sources)
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe batch form: {e}")))?;
        }
        (OpenedKind::Cuda(_), DevicePrograms::Cuda { cuda_ptx, .. }) => {
            let _ = cuda_ptx
                .programs()
                .form(&core_sources)
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe batch form: {e}")))?;
        }
        #[cfg(not(target_os = "macos"))]
        (OpenedKind::Vulkan(_), DevicePrograms::Vulkan { vulkan_spirv, .. }) => {
            let _ = vulkan_spirv
                .programs()
                .form(&core_sources)
                .map_err(|e| ExecutionError::SubmissionFailed(format!("probe batch form: {e}")))?;
        }
        _ => {}
    }

    // 1. Launch overhead (64 back-to-back empty launches).
    let launch_secs = time_gpu_probe(
        kind,
        programs,
        &launch_probe,
        &[],
        &[],
        [1, 1, 1],
        [1, 1, 1],
        64,
    )?;
    let launch_overhead_us = ((launch_secs / 64.0) * 1e6).clamp(0.1, 100.0);

    // 2. DRAM / unified-memory streaming bandwidth (128-bit streaming loads).
    let stream_secs = time_gpu_probe(
        kind,
        programs,
        &stream_probe,
        &[&big_buf, &sink_buf],
        &[stream_vec4s, 2, stream_threads],
        [stream_ctas, 1, 1],
        [u64::from(block_threads), 1, 1],
        1,
    )?;
    let stream_bw_gb_s = (((big_bytes * 2) as f64) / stream_secs.max(1e-9) / 1e9).clamp(1.0, 20_000.0);

    // 3. L2 / SLC resident bandwidth.
    let l2_secs = time_gpu_probe(
        kind,
        programs,
        &l2_probe,
        &[&big_buf, &sink_buf],
        &[l2_vec4s, l2_iters, stream_threads],
        [stream_ctas, 1, 1],
        [u64::from(block_threads), 1, 1],
        1,
    )?;
    let l2_bw_gb_s = (((l2_vec4s * 16 * l2_iters) as f64) / l2_secs.max(1e-9) / 1e9)
        .max(stream_bw_gb_s)
        .clamp(1.0, 50_000.0);

    // 3b. Working-set L2/SLC capacity sweep when the backend does not report
    // `l2_bytes` directly (e.g. Metal / Vulkan): preserve honest provenance
    // (`Reported` / `Measured` / `LowerBound` / `Unknown`) instead of silently
    // returning `l2_hint` as a measured scalar (`msxbjc`).
    let mut sweep_samples: Vec<(u64, f64)> = Vec::new();
    if reported_l2 == 0 && l2_bw_gb_s > stream_bw_gb_s * 1.15 {
        let threshold_bw = 0.5 * (l2_bw_gb_s + stream_bw_gb_s);
        for ws_bytes in [
            512 * 1024u64,
            1024 * 1024,
            2 * 1024 * 1024,
            4 * 1024 * 1024,
            8 * 1024 * 1024,
            16 * 1024 * 1024,
            32 * 1024 * 1024,
        ] {
            if ws_bytes * 2 > big_bytes {
                break;
            }
            let ws_vec4s = (ws_bytes / 16).max(1);
            let ws_iters = ((8 * 1024 * 1024) / ws_bytes).clamp(2, 16);
            if let Ok(ws_secs) = time_gpu_probe(
                kind,
                programs,
                &l2_probe,
                &[&big_buf, &sink_buf],
                &[ws_vec4s, ws_iters, stream_threads],
                [stream_ctas, 1, 1],
                [u64::from(block_threads), 1, 1],
                1,
            ) {
                let ws_bw = ((ws_vec4s * 16 * ws_iters) as f64) / ws_secs.max(1e-9) / 1e9;
                sweep_samples.push((ws_bytes, ws_bw));
                if ws_bw < threshold_bw {
                    break;
                }
            } else {
                break;
            }
        }
    }
    let l2_capacity = classify_l2_sweep(reported_l2, l2_bw_gb_s, stream_bw_gb_s, &sweep_samples);
    // 4a. Vector FP32 FMA throughput (8-way independent unrolled chain).
    let fma_secs = time_gpu_probe(
        kind,
        programs,
        &fma_probe,
        &[&sink_buf],
        &[fma_iters],
        [fma_ctas, 1, 1],
        [u64::from(block_threads), 1, 1],
        1,
    )?;
    let fma_total_ops = (fma_ctas * u64::from(block_threads) * fma_iters * 8) as f64;
    let vec_fp32_tflops = ((fma_total_ops * 2.0) / fma_secs.max(1e-9) / 1e12).clamp(0.05, 500.0);

    // 4b. Dependent FMA latency chain -> shader clock frequency.
    let lat_secs = time_gpu_probe(
        kind,
        programs,
        &lat_probe,
        &[&sink_buf],
        &[lat_iters],
        [1, 1, 1],
        [u64::from(subgroup_size), 1, 1],
        1,
    )?;
    // 4 cycles/FMA is the standard hardware FP32 FMA pipeline latency across modern GPUs.
    let clock_ghz = (((lat_iters * 8 * 4) as f64) / (lat_secs.max(1e-9) * 1e9)).clamp(0.3, 4.5);

    // 4c. SFU `exp2` throughput -> sfu_ops_per_clk via ratio against measured FMA throughput.
    let sfu_secs = time_gpu_probe(
        kind,
        programs,
        &sfu_probe,
        &[&sink_buf],
        &[sfu_iters],
        [fma_ctas, 1, 1],
        [u64::from(block_threads), 1, 1],
        1,
    )?;
    let sfu_total_ops = (fma_ctas * u64::from(block_threads) * sfu_iters * 4) as f64;
    let sfu_ops_per_clk =
        (sfu_total_ops / (sfu_secs.max(1e-9) * f64::from(num_sms) * clock_ghz * 1e9))
            .clamp(1.0, 256.0);

    // 5. Legal opened MMA / cooperative-matrix throughput (`mr278n #2`, `mb2d5m #3`, `md6q9t #4`).
    // On Vulkan (including dual-wave devices), DirectModule requires subgroup-reading
    // workgroups to be a multiple of the widest hardware subgroup (64).
    // When `max_mma_ctas == 0` (sink buffer too small for 1 CTA's per-subgroup output
    // tiles) or on probe failure, skip and retain `None` (Unknown) — never overflow
    // the sink with `.max(1)` and never substitute `vec_fp32_tflops`.
    let run_mma_probe = |spec: MmaSpec, symbol: &str| -> Option<f64> {
        let mma_threads = match caps.backend {
            BackendTarget::Vulkan { .. } => subgroup_size.max(64).next_multiple_of(64),
            _ => subgroup_size,
        };
        let mma_subgroups_per_cta = u64::from((mma_threads / subgroup_size).max(1));
        let mma_tile_bytes = u64::from(spec.m * spec.n * 4);
        let bytes_per_cta = mma_subgroups_per_cta.saturating_mul(mma_tile_bytes).max(1);
        let max_mma_ctas = sink_bytes / bytes_per_cta;
        if max_mma_ctas == 0 {
            tracing::warn!(
                "HardwareProfile MMA probe `{symbol}` skipped: sink_bytes={sink_bytes} < per_cta_tile_bytes={bytes_per_cta}; retaining None (Unknown)"
            );
            return None;
        }
        let mma_ctas = desired_ctas.min(max_mma_ctas);
        match emit_probe_for_backend(
            caps.backend,
            symbol,
            DirectLaunchAbi::new(1, 1),
            mma_threads,
            codegen_floor,
            |b| emit_tc_mma(b, spec, mma_threads, subgroup_size),
            |b| emit_tc_mma(b, spec, mma_threads, subgroup_size),
            |b| emit_tc_mma(b, spec, mma_threads, subgroup_size),
        ) {
            Ok(tc_probe) => match time_gpu_probe(
                kind,
                programs,
                &tc_probe,
                &[&sink_buf],
                &[1],
                [mma_ctas, 1, 1],
                [u64::from(mma_threads), 1, 1],
                4,
            ) {
                Ok(tc_secs) => {
                    let flops = (mma_ctas
                        * mma_subgroups_per_cta
                        * 4
                        * 64
                        * 2
                        * u64::from(spec.m * spec.n * spec.k))
                        as f64;
                    Some((flops / tc_secs.max(1e-9) / 1e12).clamp(1e-3, 10_000.0))
                }
                Err(err) => {
                    tracing::warn!(
                        "HardwareProfile MMA probe `{symbol}` execution failed ({err}); retaining None (Unknown)"
                    );
                    None
                }
            },
            Err(err) => {
                tracing::warn!(
                    "HardwareProfile MMA probe `{symbol}` emission failed ({err}); retaining None (Unknown)"
                );
                None
            }
        }
    };
    let tc_tflops = select_probe_mma(target).and_then(|spec| run_mma_probe(spec, "seismic_probe_tc_mma"));
    let tc_tflops_s8 =
        select_probe_mma_s8(target).and_then(|spec| run_mma_probe(spec, "seismic_probe_tc_mma_s8"));

    // 6. Dependent pointer-chase DRAM / unified-memory latency.
    init_pointer_chase_buffer(&big_buf, big_bytes)?;
    let chase_secs = time_gpu_probe(
        kind,
        programs,
        &chase_probe,
        &[&big_buf, &sink_buf],
        &[chase_steps],
        [1, 1, 1],
        [1, 1, 1],
        1,
    )?;
    let mem_latency_ns = ((chase_secs * 1e9) / (chase_steps as f64)).clamp(15.0, 2000.0);

    Ok(HardwareProfile {
        stream_bw_gb_s,
        l2_bw_gb_s,
        vec_fp32_tflops,
        tc_tflops,
        tc_tflops_s8,
        sfu_ops_per_clk,
        clock_ghz,
        launch_overhead_us,
        mem_latency_ns,
        l2_capacity,
        l1d_bytes: 0,
    })
}

// ---------------------------------------------------------------------------
// OS CPU Cache Queries (`sysctl` on macOS, `sysfs` on Linux) & Pool Probe
// ---------------------------------------------------------------------------

/// Query real host CPU `(l1d_bytes, l2_or_llc_bytes)` from the OS:
/// - macOS: `sysctlbyname` (`hw.perflevel0.l1dcachesize` / `hw.l1dcachesize`,
///   `hw.perflevel0.l2cachesize` / `hw.l2cachesize`, `hw.l3cachesize`).
/// - Linux: `/sys/devices/system/cpu/cpu0/cache/index*/{level,type,size}`.
fn query_cpu_cache_sizes() -> (Option<u64>, Option<u64>) {
    #[cfg(target_os = "macos")]
    {
        fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
            let mut val: u64 = 0;
            let mut len = std::mem::size_of::<u64>();
            // SAFETY: `val` and `len` are valid stack locals for `sysctlbyname`.
            let rc = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    (&mut val as *mut u64).cast::<libc::c_void>(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && val > 0 {
                Some(val)
            } else {
                None
            }
        }
        let l1d = sysctl_u64(c"hw.perflevel0.l1dcachesize")
            .or_else(|| sysctl_u64(c"hw.l1dcachesize"));
        let llc = sysctl_u64(c"hw.l3cachesize")
            .or_else(|| sysctl_u64(c"hw.perflevel0.l2cachesize"))
            .or_else(|| sysctl_u64(c"hw.l2cachesize"));
        (l1d, llc)
    }
    #[cfg(target_os = "linux")]
    {
        fn parse_sysfs_size(raw: &str) -> Option<u64> {
            let s = raw.trim();
            if let Some(num) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
                num.parse::<u64>().ok().map(|v| v.saturating_mul(1024))
            } else if let Some(num) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
                num.parse::<u64>()
                    .ok()
                    .map(|v| v.saturating_mul(1024 * 1024))
            } else if let Some(num) = s.strip_suffix('G').or_else(|| s.strip_suffix('g')) {
                num.parse::<u64>()
                    .ok()
                    .map(|v| v.saturating_mul(1024 * 1024 * 1024))
            } else {
                s.parse::<u64>().ok()
            }
        }
        let mut l1d: Option<u64> = None;
        let mut l2: Option<u64> = None;
        let mut l3: Option<u64> = None;
        let base = std::path::Path::new("/sys/devices/system/cpu/cpu0/cache");
        if let Ok(entries) = std::fs::read_dir(base) {
            for entry in entries.flatten() {
                let p = entry.path();
                let Ok(level_s) = std::fs::read_to_string(p.join("level")) else {
                    continue;
                };
                let Ok(level) = level_s.trim().parse::<u32>() else {
                    continue;
                };
                let cache_type = std::fs::read_to_string(p.join("type")).unwrap_or_default();
                let Ok(size_s) = std::fs::read_to_string(p.join("size")) else {
                    continue;
                };
                let Some(bytes) = parse_sysfs_size(&size_s) else {
                    continue;
                };
                if bytes == 0 {
                    continue;
                }
                match (level, cache_type.trim()) {
                    (1, "Data") => l1d = Some(bytes),
                    (2, _) => l2 = Some(l2.map_or(bytes, |prev| prev.max(bytes))),
                    (3, _) => l3 = Some(l3.map_or(bytes, |prev| prev.max(bytes))),
                    _ => {}
                }
            }
        }
        (l1d, l3.or(l2))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        (None, None)
    }
}

/// Minimal empty-grid `seismic_cpu::NativeSteps` workload used to time real
/// CPU backend grid-dispatch round-trip latency on the live worker pool.
struct CpuLaunchProbeSteps {
    workers: usize,
}

impl seismic_cpu::NativeSteps for CpuLaunchProbeSteps {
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
        std::hint::black_box(item);
    }
}

// ---------------------------------------------------------------------------
// Native CPU Micro-Probe Runner (~15 ms cold, zero `cc` subprocess overhead)
// ---------------------------------------------------------------------------

fn probe_cpu(
    workers: usize,
    executor: Option<&seismic_cpu::Executor>,
    _props: &DeviceProperties,
) -> HardwareProfile {
    let workers = workers.max(1);
    let (os_l1d, os_llc) = query_cpu_cache_sizes();
    let l1d_bytes = os_l1d.unwrap_or(32 * 1024);
    let l2_capacity = match os_llc {
        Some(bytes) if bytes > 0 => L2Capacity::Reported(bytes),
        _ => L2Capacity::Unknown,
    };

    // 1. Real CPU backend grid-dispatch round-trip overhead (64 dispatches on
    // the live `seismic_cpu::Executor` worker pool when available).
    let launch_iters = 64usize;
    let launch_overhead_us = if let Some(exec) = executor {
        let steps = CpuLaunchProbeSteps { workers };
        // Warm up 2 pool round-trips before timing.
        for _ in 0..2 {
            let _ = exec.run_native(&steps, || 0.0);
        }
        let t0 = Instant::now();
        for _ in 0..launch_iters {
            let _ = exec.run_native(&steps, || 0.0);
        }
        (t0.elapsed().as_secs_f64() / (launch_iters as f64) * 1e6).max(0.1)
    } else if workers > 1 {
        let start = std::sync::Arc::new(std::sync::Barrier::new(workers));
        let done = std::sync::Arc::new(std::sync::Barrier::new(workers));
        std::thread::scope(|s| {
            for _ in 1..workers {
                let start = std::sync::Arc::clone(&start);
                let done = std::sync::Arc::clone(&done);
                s.spawn(move || {
                    for _ in 0..=launch_iters {
                        start.wait();
                        std::hint::black_box(0u64);
                        done.wait();
                    }
                });
            }
            start.wait();
            std::hint::black_box(0u64);
            done.wait();
            let t0 = Instant::now();
            for _ in 0..launch_iters {
                start.wait();
                std::hint::black_box(0u64);
                done.wait();
            }
            (t0.elapsed().as_secs_f64() / (launch_iters as f64) * 1e6).max(0.1)
        })
    } else {
        0.1
    };

    // 2. Streaming DRAM read bandwidth across worker threads (16 MiB buffer).
    let stream_bytes = 16usize * 1024 * 1024;
    let buf: Vec<u64> = (0..(stream_bytes / 8)).map(|i| i as u64).collect();
    let t0 = Instant::now();
    let chunk = (buf.len() / workers).max(1);
    std::thread::scope(|s| {
        for slice in buf.chunks(chunk) {
            s.spawn(move || {
                let mut acc = 0u64;
                for &v in slice {
                    acc = acc.wrapping_add(v);
                }
                std::hint::black_box(acc);
            });
        }
    });
    let stream_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let stream_bw_gb_s = ((stream_bytes as f64) / stream_secs / 1e9).clamp(5.0, 2000.0);

    // 3. L2 resident bandwidth (256 KiB slice iterated 64x per thread).
    let l2_elems = (256 * 1024 / 8).min(buf.len());
    let l2_slice = &buf[..l2_elems];
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(move || {
                let mut acc = 0u64;
                for _ in 0..32 {
                    for &v in l2_slice {
                        acc = acc.wrapping_add(v);
                    }
                }
                std::hint::black_box(acc);
            });
        }
    });
    let l2_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let l2_bw_gb_s = (((workers * l2_elems * 8 * 32) as f64) / l2_secs / 1e9)
        .max(stream_bw_gb_s)
        .clamp(10.0, 10_000.0);

    // 4a. Vector FP32 FMA throughput (8-way independent chain across workers).
    let fma_iters = 65_536u64;
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(move || {
                let mut a = [1.0f32; 8];
                let m = std::hint::black_box(1.000_001f32);
                let c = std::hint::black_box(0.000_001f32);
                for _ in 0..fma_iters {
                    for v in &mut a {
                        *v = v.mul_add(m, c);
                    }
                }
                std::hint::black_box(a);
            });
        }
    });
    let fma_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let vec_fp32_tflops =
        (((workers as u64 * fma_iters * 8 * 2) as f64) / fma_secs / 1e12).clamp(0.01, 50.0);

    // 4b. Dependent FMA latency chain -> clock_ghz.
    let lat_iters = 16_384u64;
    let t0 = Instant::now();
    let mut dep = std::hint::black_box(1.0f32);
    let m = std::hint::black_box(0.999_999f32);
    let c = std::hint::black_box(0.000_001f32);
    for _ in 0..lat_iters {
        dep = dep.mul_add(m, c);
        dep = dep.mul_add(m, c);
        dep = dep.mul_add(m, c);
        dep = dep.mul_add(m, c);
    }
    std::hint::black_box(dep);
    let lat_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let clock_ghz = (((lat_iters * 4 * 4) as f64) / (lat_secs * 1e9)).clamp(0.5, 6.5);

    // 4c. SFU `exp2` rate.
    let sfu_iters = 16_384u64;
    let t0 = Instant::now();
    let mut e0 = std::hint::black_box(0.25f32);
    for _ in 0..sfu_iters {
        e0 = e0.exp2().mul_add(0.125, -0.25);
    }
    std::hint::black_box(e0);
    let sfu_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let sfu_ops_per_clk = ((sfu_iters as f64) / (sfu_secs * clock_ghz * 1e9)).clamp(0.5, 64.0);

    // 6. Pointer-chase latency across 16 MiB with 256 B stride.
    const STRIDE_U32: usize = 64; // 256 bytes / 4
    let nodes = (stream_bytes / 256).max(2);
    let mut chain = vec![0u32; nodes * STRIDE_U32];
    let mut step = (nodes / 3).max(1) | 1;
    while gcd(step, nodes) != 1 {
        step += 1;
    }
    for i in 0..nodes {
        let next = (i + step) % nodes;
        chain[i * STRIDE_U32] = (next * STRIDE_U32) as u32;
    }
    let chase_steps = 8192u64;
    let t0 = Instant::now();
    let mut idx = 0usize;
    for _ in 0..chase_steps {
        idx = chain[idx] as usize;
    }
    std::hint::black_box(idx);
    let mem_latency_ns = (t0.elapsed().as_secs_f64() * 1e9 / chase_steps as f64).clamp(10.0, 500.0);

    HardwareProfile {
        stream_bw_gb_s,
        l2_bw_gb_s,
        vec_fp32_tflops,
        tc_tflops: None,
        tc_tflops_s8: None,
        sfu_ops_per_clk,
        clock_ghz,
        launch_overhead_us,
        mem_latency_ns,
        l2_capacity,
        l1d_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_native_target::MemoryStore;

    struct TestCpuQueries;
    impl seismic_lang::device::cpu::Queries for TestCpuQueries {
        fn worker_cores(&self) -> Option<u64> {
            Some(4)
        }
        fn bf16_tiles(&self) -> Option<bool> {
            Some(false)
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

    #[test]
    fn hardware_profile_store_roundtrip_and_corrupt_miss() {
        let store = MemoryStore::default();
        let identity = Identity {
            physical: seismic_topology::PhysicalIdentity::Registry(1),
            backend: BackendName::Cpu,
            driver: "test-driver".into(),
        };
        assert!(stored_hardware_profile(&store, &identity).is_none());

        let profile = HardwareProfile {
            stream_bw_gb_s: 123.45,
            l2_bw_gb_s: 456.78,
            vec_fp32_tflops: 1.234,
            tc_tflops: Some(2.345),
            tc_tflops_s8: Some(4.567),
            sfu_ops_per_clk: 8.12,
            clock_ghz: 3.456,
            launch_overhead_us: 1.234,
            mem_latency_ns: 89.4,
            l2_capacity: L2Capacity::Reported(16 * 1024 * 1024),
            l1d_bytes: 64 * 1024,
        };
        store_hardware_profile(&store, &identity, profile);
        let loaded = stored_hardware_profile(&store, &identity).expect("stored profile loads");
        assert_eq!(loaded, profile.canonicalize());
        assert_eq!(loaded.stream_bw_gb_s, 123.0);
        assert_eq!(loaded.l2_bw_gb_s, 457.0);
        assert_eq!(loaded.tc_tflops, Some(2.35));
        assert_eq!(loaded.tc_tflops_s8, Some(4.57));
        assert_eq!(loaded.l1d_bytes, 64 * 1024);

        // Unknown tc_tflops (None) must validate and round-trip cleanly without substituting vec_fp32_tflops.
        let unknown_tc = HardwareProfile {
            tc_tflops: None,
            tc_tflops_s8: None,
            ..profile
        };
        assert!(unknown_tc.validate().is_ok());
        store_hardware_profile(&store, &identity, unknown_tc);
        let loaded_unknown = stored_hardware_profile(&store, &identity).expect("unknown tc loads");
        assert_eq!(loaded_unknown.tc_tflops, None);
        assert_eq!(loaded_unknown.tc_tflops_s8, None);

        // Corrupt bytes -> treated as miss (returns None).
        let key = hardware_profile_key(&identity, HARDWARE_PROBE_REV);
        let _ = store.put(crate::probes::NAMESPACE, &key, b"corrupt-bytes");
        assert!(stored_hardware_profile(&store, &identity).is_none());
    }

    #[test]
    fn classify_l2_sweep_preserves_honest_provenance() {
        // 1. Hardware-reported L2 always wins.
        assert_eq!(
            classify_l2_sweep(48 * 1024 * 1024, 1200.0, 400.0, &[]),
            L2Capacity::Reported(48 * 1024 * 1024)
        );
        // 2. Clear knee crossed between 4 MiB and 8 MiB -> WorkingSetKnee(4 MiB).
        let samples_knee = [
            (1024 * 1024, 1100.0),
            (2 * 1024 * 1024, 1050.0),
            (4 * 1024 * 1024, 980.0),
            (8 * 1024 * 1024, 420.0),
        ];
        assert_eq!(
            classify_l2_sweep(0, 1200.0, 400.0, &samples_knee),
            L2Capacity::WorkingSetKnee(4 * 1024 * 1024)
        );
        // 3. Sweep stays above midpoint through 32 MiB without crossing knee -> LowerBound(32 MiB).
        let samples_high = [
            (8 * 1024 * 1024, 1150.0),
            (16 * 1024 * 1024, 1100.0),
            (32 * 1024 * 1024, 1020.0),
        ];
        assert_eq!(
            classify_l2_sweep(0, 1200.0, 400.0, &samples_high),
            L2Capacity::LowerBound(32 * 1024 * 1024)
        );
        // 4. Flat bandwidth (no distinct L2 tier) -> Unknown.
        assert_eq!(
            classify_l2_sweep(0, 410.0, 400.0, &samples_high),
            L2Capacity::Unknown
        );
    }

    #[test]
    fn cpu_probe_produces_valid_hardware_profile() {
        let props = DeviceProperties::Cpu(
            seismic_lang::device::cpu::describe(&TestCpuQueries, &Default::default())
                .expect("cpu describe"),
        );
        let profile = probe_cpu(2, None, &props).canonicalize();
        assert!(profile.validate().is_ok(), "CPU profile invalid: {profile:?}");
        assert!(profile.l1d_bytes > 0, "CPU profile should report L1D bytes");
    }

    #[test]
    fn tc_mma_s8_16x8x32_probe_emits_valid_sm120_ptx_with_16b_b_stride() {
        let spec = MmaSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let backend = BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        };
        let probe = emit_probe_for_backend(
            backend,
            "seismic_probe_tc_mma_s8",
            DirectLaunchAbi::new(1, 1),
            32,
            crate::compile_bridge::BackendCodegenFloor::default()
                .with_cuda_driver_max_ptx(8, 7),
            |b| emit_tc_mma(b, spec, 32, 32),
            |b| emit_tc_mma(b, spec, 32, 32),
            |b| emit_tc_mma(b, spec, 32, 32),
        )
        .expect("16x8x32 S8 MMA probe must emit valid sm_120 PTX");
        assert!(
            probe.source.text.contains("mma.sync.aligned.m16n8k32"),
            "expected m16n8k32 PTX instruction in probe:\n{}",
            probe.source.text
        );
    }
}
