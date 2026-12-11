//! Thin live-silicon CUDA execution bridge (`seismic-exec`) for the 4-layer
//! Seismic compiler (`seismic-loop-ir` -> `seismic-operand` -> `seismic-schedule`
//! -> `seismic-codegen`).
//!
//! Responsibilities:
//! - Compiles emitted PTX from `seismic_codegen::ptx::PtxEmitter` directly via
//!   `ptxas -O3 -arch=<sm>` (or `cuModuleLoadDataEx` JIT fallback) with zero
//!   unnecessary intermediaries.
//! - Applies zero-SMEM `MAX_L1` carveout (`CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 0`),
//!   optional persisting L2 cache policy (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE` +
//!   `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`), and CUDA Graph capture/replay
//!   for multi-kernel `StepGraph`s.
//! - Measures GPU execution exclusively via `cuEventRecord` + `cuEventElapsedTime`,
//!   keeping PTX emission / `ptxas` assembly / module load strictly separated in
//!   [`CompileTiming`] and never polluting `RetirementReceipt::observed_wall_ns()`.
//! - Verifies numerical parity against the independent `seismic-loop-ir`
//!   interpreter and checks leading/trailing output sentinel guards for zero OOB writes.

pub mod abi;
pub mod cpu_runner;
pub mod driver;
pub mod floor;
pub mod metal_runner;
pub mod runner;
pub mod vulkan_runner;

use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_loop_ir::ValId;
use seismic_schedule::{BoundVariant, StepNode};

pub use abi::{
    resolve_sym_expr, BindArgs, BoundTensorMap, CarveoutPolicy, GpuBuffer, KernelArgStorage,
    L2PersistPolicy, LaunchPlan, PtxModule, PtxParam, PtxSignature, ResolvedKernelArgs,
    RetainedAllocation,
};
pub use cpu_runner::{CpuDeviceInfo, CpuDirectRunner};
pub use driver::{
    CudaContext, CudaDeviceInfo, CudaDriver, CudaEvent, CudaGraphExec, CudaModule, CudaStream,
    DeviceBuffer, HostMappedU64,
};
pub use floor::{
    build_execution_report, parse_ptxas_stats, CompileTiming, CompulsoryStepWork, ExecutionReport,
    FloorAuditTrigger, FloorAxis, FloorLedger, HardwareFloorSpec, LittlesLawCheck, MemoryTopology,
    PoolWorkLedger, PoolWorkTotals, PtxasStats, RateCeilingKind, ResourcePoolDescriptor,
    ResourcePoolId, ResourceWorkAudit, SharingScope, StorageInstanceDescriptor, StorageInstanceId,
    ThreeFactorFloorReport, TrafficTotals, WorkEvidenceKind,
    NON_COMPULSORY_TRAFFIC_EXCESS_THRESHOLD, OVERLAP_FACTOR2_THRESHOLD,
};
#[cfg(target_os = "macos")]
pub use metal_runner::{
    MetalBindArgs, MetalDirectRunner, MetalGraphDispatch, MetalLoadedKernel, UmaPageAlignedBuffer,
};
pub use metal_runner::{apple_silicon_floor_spec, MetalDeviceInfo};
pub use runner::{compile_ptx_with_ptxas, CapturedStepGraph, CudaDirectRunner, LoadedKernel};
pub use vulkan_runner::{
    pack_direct_launch_arg_words, vulkan_floor_spec, VulkanBuffer, VulkanDeviceInfo,
    VulkanDirectRunner, VulkanLoadedKernel, VulkanPushConstants, VulkanRecordedDispatch,
};

mod sealed {
    pub trait Sealed {}
}

/// Sealed plain-old-data marker trait for host/device typed buffer transfers.
///
/// # Safety
/// Implemented exclusively for primitive numeric types that contain no padding
/// bytes and for which every bit pattern is a valid value.
pub unsafe trait ExecPod: Copy + Default + sealed::Sealed + 'static {}

macro_rules! impl_exec_pod {
    ($($t:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            unsafe impl ExecPod for $t {}
        )*
    };
}

impl_exec_pod!(u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64);

/// Typed errors from live-silicon compilation, ABI binding, execution, or parity checks.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecError {
    DriverUnavailable(String),
    PtxasUnavailable(String),
    CudaDriver {
        op: &'static str,
        code: i32,
        desc: String,
    },
    MetalDriver {
        op: &'static str,
        desc: String,
    },
    VulkanDriver {
        op: &'static str,
        code: i32,
        desc: String,
    },
    Compile(String),
    Abi(String),
    InvalidConfig(String),
    ParityMismatch(String),
    SentinelCorrupted(String),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverUnavailable(m) => write!(f, "CUDA driver unavailable: {m}"),
            Self::PtxasUnavailable(m) => write!(f, "ptxas unavailable: {m}"),
            Self::CudaDriver { op, code, desc } => {
                write!(f, "CUDA driver error in `{op}` (code {code}): {desc}")
            }
            Self::MetalDriver { op, desc } => {
                write!(f, "Metal driver error in `{op}`: {desc}")
            }
            Self::VulkanDriver { op, code, desc } => {
                write!(f, "Vulkan driver error in `{op}` (code {code}): {desc}")
            }
            Self::Compile(m) => write!(f, "compile error: {m}"),
            Self::Abi(m) => write!(f, "ABI error: {m}"),
            Self::InvalidConfig(m) => write!(f, "invalid config: {m}"),
            Self::ParityMismatch(m) => write!(f, "parity mismatch: {m}"),
            Self::SentinelCorrupted(m) => write!(f, "output sentinel corrupted (OOB write): {m}"),
        }
    }
}

impl std::error::Error for ExecError {}

/// Distinct bit-exact sentinel value used to guard leading/trailing output bands
/// against out-of-bounds kernel stores.
pub const F32_SENTINEL_BITS: u32 = 0xDEADBEEF;

/// Host-side guarded `f32` buffer layout with `guard_elems` leading and trailing
/// sentinel elements surrounding the payload region.
#[derive(Clone, Debug)]
pub struct GuardedF32Buffer {
    pub guard_elems: usize,
    pub payload_elems: usize,
    pub data: Vec<f32>,
}

impl GuardedF32Buffer {
    pub fn new(payload_elems: usize, guard_elems: usize) -> Self {
        let sentinel = f32::from_bits(F32_SENTINEL_BITS);
        let mut data = vec![sentinel; guard_elems + payload_elems + guard_elems];
        for v in &mut data[guard_elems..guard_elems + payload_elems] {
            *v = 0.0;
        }
        Self {
            guard_elems,
            payload_elems,
            data,
        }
    }

    pub fn payload_byte_offset(&self) -> u64 {
        (self.guard_elems * std::mem::size_of::<f32>()) as u64
    }

    pub fn total_elems(&self) -> usize {
        self.data.len()
    }

    /// Verify every leading and trailing sentinel element still holds exact
    /// [`F32_SENTINEL_BITS`], and return the payload slice.
    pub fn verify_and_payload<'a>(&self, downloaded: &'a [f32]) -> Result<&'a [f32], ExecError> {
        if downloaded.len() != self.data.len() {
            return Err(ExecError::SentinelCorrupted(format!(
                "downloaded length {} != guarded length {}",
                downloaded.len(),
                self.data.len()
            )));
        }
        for (i, &val) in downloaded.iter().enumerate().take(self.guard_elems) {
            let bits = val.to_bits();
            if bits != F32_SENTINEL_BITS {
                return Err(ExecError::SentinelCorrupted(format!(
                    "leading guard[{i}] overwritten: expected 0x{F32_SENTINEL_BITS:08X}, got 0x{bits:08X}"
                )));
            }
        }
        let tail_start = self.guard_elems + self.payload_elems;
        for (offset, &val) in downloaded[tail_start..].iter().enumerate() {
            let bits = val.to_bits();
            if bits != F32_SENTINEL_BITS {
                return Err(ExecError::SentinelCorrupted(format!(
                    "trailing guard[{offset}] overwritten: expected 0x{F32_SENTINEL_BITS:08X}, got 0x{bits:08X}"
                )));
            }
        }
        Ok(&downloaded[self.guard_elems..tail_start])
    }
}

/// Compare GPU `actual` outputs element-by-element against `expected` (from the
/// independent `seismic-loop-ir` interpreter) with absolute + relative tolerance.
pub fn verify_f32_parity(
    actual: &[f32],
    expected: &[f32],
    atol: f32,
    rtol: f32,
) -> Result<f32, ExecError> {
    if actual.len() != expected.len() {
        return Err(ExecError::ParityMismatch(format!(
            "output length mismatch: gpu={} vs reference={}",
            actual.len(),
            expected.len()
        )));
    }
    let mut max_abs_err = 0.0f32;
    for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        if got.is_nan() || want.is_nan() {
            return Err(ExecError::ParityMismatch(format!(
                "NaN at element {idx}: gpu={got}, reference={want}"
            )));
        }
        let err = (got - want).abs();
        let tol = atol + rtol * want.abs();
        if err > tol {
            return Err(ExecError::ParityMismatch(format!(
                "element {idx} mismatch: gpu={got}, reference={want}, abs_err={err}, tol={tol}"
            )));
        }
        if err > max_abs_err {
            max_abs_err = err;
        }
    }
    Ok(max_abs_err)
}

/// Lower the single `StepNode::Kernel` inside a `BoundVariant` to PTX, compile
/// and execute it on `runner` with GPU event timing, and construct a real
/// [`ExecutionReport`] (`RetirementReceipt` + `FloorLedger` + separated `CompileTiming`).
#[allow(clippy::too_many_arguments)]
pub fn execute_bound_kernel(
    runner: &CudaDirectRunner,
    bound: &BoundVariant<'_>,
    kernel_node_idx: usize,
    kernel_name: &str,
    arch: PtxArch,
    lowering_ctx: &LoweringContext,
    scalar_params: &HashMap<ValId, i64>,
    bind_args: &BindArgs,
    l2_persist: Option<L2PersistPolicy>,
    traffic: TrafficTotals,
    flops: u64,
    warmup: u32,
    iters: u32,
    forbid_spills: bool,
) -> Result<(ExecutionReport, String), ExecError> {
    let nodes = bound.artifact().step_graph().nodes();
    let kernel = match nodes.get(kernel_node_idx) {
        Some(StepNode::Kernel(k)) => k,
        other => {
            return Err(ExecError::InvalidConfig(format!(
                "StepNode[{kernel_node_idx}] is not a Kernel: {other:?}"
            )));
        }
    };

    let t_emit = Instant::now();
    let emitter = PtxEmitter::new(arch, kernel_name, lowering_ctx.direct_launch_abi());
    lower_scheduled_kernel(&emitter, kernel, lowering_ctx)
        .map_err(|e| ExecError::Compile(format!("PTX lowering failed: {e}")))?;
    let module = emitter.finish_module();
    let ptx_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

    let plan = LaunchPlan::from_scheduled_kernel(kernel, bound, scalar_params, l2_persist)?;
    let (loaded, compile_timing) = runner.load_ptx(
        &module,
        ptx_emit_ns,
        Some(arch.target_str()),
        plan.carveout,
        forbid_spills,
    )?;

    let gpu_ns = runner.launch_timed(&loaded, &plan, bind_args, warmup, iters)?;
    let report = build_execution_report(
        bound,
        runner.floor_spec(),
        traffic,
        flops,
        gpu_ns,
        loaded.stats,
        compile_timing,
        0,
        0,
    );
    Ok((report, module.ptx))
}
