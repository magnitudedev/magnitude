//! The Metal backend (spec §2.3, §4, §11, §12.3, §24.1 R9).
//!
//! Owns exactly: Metal target discovery and profile parts, the Metal
//! capability registrations (`metal.subgroup`, `metal.matrix`) with their
//! semantic intrinsic lowerings and resource rules, native compilation of
//! core-owned closed kernels, and the device service and executor the
//! core-owned executable schedule drives.
//!
//! There is no schedule mirror, fallback, retry, or source accommodation.
//! Device-wide legality lives in `MetalDeviceInfo`/`TargetLimits`; concrete
//! pipeline width, launch domain, and static threadgroup storage enter
//! planning only through authoritative native reflection. Every command the
//! executor runs is derived once from the frozen plan's `ExecutableStep`
//! tree.
//!
//! Metal exists on macOS only; the crate is empty elsewhere.
#![cfg(target_os = "macos")]
#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

pub mod model;

pub mod device;
pub mod direct;
pub mod executor;
pub mod intrinsic;
pub mod profile;
pub mod device_info;
pub mod toolchain;
pub mod topology;

mod command;
mod compile;
mod registry_entry;
mod render;
mod services;
mod timing;

#[cfg(test)]
mod test_support;

use objc2_metal::MTLComputePipelineState;
use seismic_ir::physical_target::IntrinsicIdentityBuilder;
use seismic_lang::registry::BackendName;
use seismic_native_target::{
    DeviceDescription, NativeArtifactMetrics, NativeCompilationError, NativeKernelDescription,
    NativeKernelIdentity, NativeKernelReflection, NativeLaunchDomain, NativeNumericalModeIdentity,
    NativeResourceUsage, NativeResources,
};
use sha2::{Digest, Sha256};
use std::time::Instant;

pub use command::Pipeline;
pub use compile::NativeCandidate;
pub use device::{quiesce_for_process_exit, DeviceHandle, MetalBuffer, MetalDevice, WritableMetalBuffer};
pub use direct::{
    host_seconds, DirectBatch, DirectLaunch, DirectPipeline, DirectSubmission, LaunchTimestamps,
    SharedEvent, DIRECT_BUFFER_SLOTS, DIRECT_WORD_BYTES_LIMIT,
};
pub use executor::MetalExecutor;

/// The programs of one opened Metal device: the one way this backend forms
/// a program ([`seismic_native_target::Programs`]).
pub type MetalPrograms =
    std::sync::Arc<dyn seismic_native_target::Programs<toolchain::MetalToolchain>>;
pub use device_info::MetalDeviceInfo;
use seismic_ir::metal::MetalIntrinsic;

/// Revision of this backend's implementation: every change to a lowering,
/// an emission rule, a resource rule, or an execution-service rule changes
/// this string and with it every cache identity (§15.1).
pub const BACKEND_REVISION: &str = "seismic-metal-v11";

/// Run `work`, which calls into Metal or Foundation, and release what
/// those calls autoreleased when it returns.
///
/// Metal and Foundation hand back objects they have autoreleased: they
/// live until the calling thread's innermost autorelease pool is drained.
/// No thread of this process has a pool of its own (it has no run loop),
/// so without one here they live until the thread exits, and the thread
/// that submits serving's work never does. Measured on an M4 Max
/// (2026-10-09): a submission (command buffer, encoder, commit, wait) left
/// 180 bytes each on a thread with no pool, growing without bound, and
/// none with one; a program compile left 22 KiB. Every entry of this
/// backend that calls into Metal or Foundation therefore runs in a pool.
/// Objects the work returns retained outlive the pool.
pub(crate) fn pooled<R>(work: impl FnOnce() -> R) -> R {
    objc2::rc::autoreleasepool(|_| work())
}

/// Format an Objective-C exception caught across FFI (`objc2::exception::catch`).
fn format_exception(
    exception: Option<objc2::rc::Retained<objc2::exception::Exception>>,
) -> String {
    match exception {
        Some(exception) => {
            let reason = exception.to_string();
            if reason != "unknown exception" {
                reason
            } else {
                format!("{exception:?}")
            }
        }
        None => "nil Objective-C exception".into(),
    }
}

/// Run `work`, which calls into Metal or Foundation, inside an autorelease pool
/// while catching any Objective-C exception before it can unwind across FFI into
/// Rust (where Rust's runtime aborts on foreign exceptions with SIGABRT). Rust
/// panics still unwind unchanged.
pub(crate) fn try_pooled<R>(work: impl FnOnce() -> R) -> Result<R, String> {
    pooled(|| {
        objc2::exception::catch(std::panic::AssertUnwindSafe(work)).map_err(format_exception)
    })
}

/// Metal requires `setThreadgroupMemoryLength:atIndex:` lengths to be
/// multiples of 16 bytes.
pub(crate) const THREADGROUP_MEMORY_ALIGNMENT: u64 = 16;

/// Round a threadgroup memory byte length up to Metal's required 16-byte
/// multiple (`0` stays `0`). Returns `None` on `u64` overflow.
pub(crate) fn checked_threadgroup_memory_bytes(bytes: u64) -> Option<u64> {
    bytes.checked_next_multiple_of(THREADGROUP_MEMORY_ALIGNMENT)
}

/// Maximum dynamic threadgroup memory bytes available for a pipeline whose
/// static threadgroup memory is `static_local` on a device with
/// `max_workgroup_bytes`. Rounded down to a multiple of
/// [`THREADGROUP_MEMORY_ALIGNMENT`] so any request `<= max_dynamic_local_bytes`
/// stays within `max_workgroup_bytes` after [`checked_threadgroup_memory_bytes`]
/// rounds it up at launch.
pub(crate) fn checked_max_dynamic_local_bytes(
    max_workgroup_bytes: u64,
    static_local: u64,
) -> Option<u64> {
    let remaining = max_workgroup_bytes.checked_sub(static_local)?;
    Some(remaining - (remaining % THREADGROUP_MEMORY_ALIGNMENT))
}

/// Bind dynamic threadgroup memory on `encoder` at `index`, rounding `bytes`
/// up to Metal's required 16-byte multiple. No-op when `bytes == 0`.
pub(crate) unsafe fn set_threadgroup_memory_length(
    encoder: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    bytes: u64,
    index: usize,
) {
    use objc2_metal::MTLComputeCommandEncoder;
    if bytes != 0 {
        let aligned = checked_threadgroup_memory_bytes(bytes)
            .expect("validated threadgroup memory length fits u64");
        let aligned = usize::try_from(aligned)
            .expect("validated threadgroup memory length fits usize");
        unsafe { encoder.setThreadgroupMemoryLength_atIndex(aligned, index) };
    }
}

/// The Metal backend.
#[derive(Debug)]
pub struct Metal;

/// Metal has only independent compute dispatches; cooperative mode is
/// unrepresentable in compiled commands for this backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MetalLaunchMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MetalNumericalMode;

impl seismic_ir::physical_target::PhysicalDialect for Metal {
    type LaunchDescriptor = MetalLaunchMode;
    fn ordinary_launch() -> Self::LaunchDescriptor {
        MetalLaunchMode
    }

    const NAME: BackendName = BackendName::Metal;

    type Intrinsic = MetalIntrinsic;
    type DeviceInfo = MetalDeviceInfo;

    fn write_intrinsic_identity(
        intrinsic: &MetalIntrinsic,
        identity: &mut IntrinsicIdentityBuilder,
    ) {
        intrinsic::write_identity(intrinsic, identity)
    }

    fn intrinsic_addressable_resources(
        _intrinsic: &Self::Intrinsic,
    ) -> Vec<seismic_ir::kernel::ops::AddressableResourceHandle> {
        Vec::new()
    }

    fn intrinsic_numerics(
        _specs: &Self::DeviceInfo,
        signature: &seismic_lang::registry::IntrinsicSignature,
        intrinsic: &Self::Intrinsic,
    ) -> seismic_ir::physical_target::IntrinsicNumericalSemantics {
        intrinsic::numerical_semantics(signature, intrinsic)
    }
}

impl seismic_native_target::TargetFamily for Metal {
    type KernelAbi = profile::MetalKernelAbi;
    type NativeNumericalMode = MetalNumericalMode;
    type NativeProperties = ();
}

pub struct MetalNativeCompiler;
static METAL_NATIVE_COMPILER: MetalNativeCompiler = MetalNativeCompiler;

pub fn native_compiler() -> &'static MetalNativeCompiler {
    &METAL_NATIVE_COMPILER
}

pub(crate) fn native_launch_constraints(
    _target: &DeviceDescription<Metal>,
    arena: &mut seismic_lang::expr::ExprArena,
    launch: &seismic_ir::schedule::Launch<Metal>,
    _locals: &seismic_ir::storage::LaunchLocalLayout,
    kernel: &seismic_ir::kernel::Kernel<Metal>,
    native: &seismic_native_target::NativeKernelDescription<Metal>,
) -> Vec<seismic_lang::expr::BoolExpr> {
    fn contains_matrix(
        kernel: &seismic_ir::kernel::Kernel<Metal>,
        block: seismic_ir::kernel::BlockId,
    ) -> bool {
        kernel.block(block).ops.iter().any(|op| match op {
            seismic_ir::kernel::ops::Op::Intrinsic { op, .. } => {
                matches!(op, MetalIntrinsic::Matrix { .. })
            }
            seismic_ir::kernel::ops::Op::Branch {
                then, otherwise, ..
            } => contains_matrix(kernel, *then) || contains_matrix(kernel, *otherwise),
            seismic_ir::kernel::ops::Op::Repeat { body, .. } => contains_matrix(kernel, *body),
            _ => false,
        })
    }

    if !contains_matrix(kernel, kernel.root()) {
        return Vec::new();
    }
    let width =
        arena.nat(u64::from(native.launch.subgroup_width.expect(
            "Metal matrix pipeline closed without a reflected SIMD width",
        )));
    let one = arena.nat(1);
    vec![
        arena.nat_cmp(seismic_lang::expr::CmpOp::Eq, launch.workgroup[0], width),
        arena.nat_cmp(seismic_lang::expr::CmpOp::Eq, launch.workgroup[1], one),
        arena.nat_cmp(seismic_lang::expr::CmpOp::Eq, launch.workgroup[2], one),
        arena.nat_cmp(seismic_lang::expr::CmpOp::Eq, launch.grid[1], one),
        arena.nat_cmp(seismic_lang::expr::CmpOp::Eq, launch.grid[2], one),
    ]
}

impl seismic_native_target::NativeCompiler<Metal> for MetalNativeCompiler {
    type Context = MetalPrograms;
    type Candidate = NativeCandidate;
    type Handle = Pipeline;
    fn form(
        &self,
        context: &Self::Context,
        _target: &DeviceDescription<Metal>,
        kernel: &seismic_ir::kernel::Kernel<Metal>,
        layout: &seismic_ir::physical_target::KernelEmissionLayout,
    ) -> Result<Self::Candidate, NativeCompilationError> {
        pooled(|| compile::form_kernel(context, kernel, layout))
    }
    fn reflect(
        &self,
        target: &DeviceDescription<Metal>,
        kernel: &seismic_ir::kernel::Kernel<Metal>,
        _layout: &seismic_ir::physical_target::KernelEmissionLayout,
        candidate: Self::Candidate,
    ) -> Result<NativeKernelReflection<Metal, Self::Handle>, NativeCompilationError> {
        let reflection_started = Instant::now();
        let pipeline_threads = u64::try_from(
            candidate.pipeline().state.maxTotalThreadsPerThreadgroup(),
        )
        .map_err(|_| {
            NativeCompilationError::MalformedToolchainOutput(
                "Metal pipeline thread limit exceeds u64".into(),
            )
        })?;
        let static_local = u64::try_from(candidate.pipeline().state.staticThreadgroupMemoryLength())
            .map_err(|_| {
                NativeCompilationError::MalformedToolchainOutput(
                    "Metal pipeline static threadgroup memory exceeds u64".into(),
                )
            })?;
        if pipeline_threads == 0 {
            return Err(NativeCompilationError::MalformedToolchainOutput(
                "Metal pipeline reflects an empty threadgroup domain".into(),
            ));
        }
        let subgroup_width = u32::try_from(candidate.pipeline().state.threadExecutionWidth())
            .map_err(|_| {
                NativeCompilationError::MalformedToolchainOutput(
                    "Metal pipeline SIMD width exceeds u32".into(),
                )
            })?;
        if subgroup_width == 0 {
            return Err(NativeCompilationError::MalformedToolchainOutput(
                "Metal pipeline reflects a zero SIMD width".into(),
            ));
        }
        let numerical_identity = NativeNumericalModeIdentity {
            fingerprint: Sha256::digest(b"seismic-metal-precise-no-fast-math-v1").into(),
        };
        let description = NativeKernelDescription {
            identity: NativeKernelIdentity {
                compatibility: target.compatibility_identity().clone(),
                artifact_digest: candidate.artifact_digest,
            },
            abi: target.kernel_abi_layout(kernel),
            launch: NativeLaunchDomain {
                modes: vec![MetalLaunchMode],
                subgroup_width: Some(subgroup_width),
                cluster: seismic_native_target::NativeClusterDomain::NotApplicable,
                max_grid: target.limits().max_grid,
                max_workgroup_size: target.limits().max_workgroup_size,
                max_workgroup_threads: pipeline_threads,
                max_dynamic_local_bytes: checked_max_dynamic_local_bytes(
                    target.limits().max_workgroup_bytes,
                    static_local,
                )
                .ok_or_else(|| {
                    NativeCompilationError::MalformedToolchainOutput(
                        "Metal pipeline static threadgroup memory exceeds the device limit".into(),
                    )
                })?,
            },
            resources: NativeResources {
                registers_per_participant: NativeResourceUsage::NotApplicable,
                spill_bytes_per_participant: NativeResourceUsage::NotApplicable,
                static_local_bytes: NativeResourceUsage::Exact(static_local),
            },
            numerics: MetalNumericalMode,
            numerical_identity,
            properties: (),
        };
        let metrics = NativeArtifactMetrics {
            compilation_ns: candidate
                .compilation_ns
                .checked_add(
                    u64::try_from(reflection_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                )
                .unwrap_or(u64::MAX),
            // Metal does not expose a pipeline binary. This is the exact
            // accepted MSL source artifact size whose digest identifies
            // the native candidate.
            code_bytes: candidate.source_bytes,
            metadata_bytes: candidate.metadata_bytes,
        };
        Ok(NativeKernelReflection::new(
            candidate.into_handle(),
            description,
            metrics,
        ))
    }
}

impl seismic_ir::identity::CanonicalIdentity for MetalLaunchMode {
    fn encode_identity(&self, out: &mut seismic_ir::identity::StructureDigest) {
        out.bytes(b"ordinary");
    }
}

#[cfg(test)]
mod plane_tests;

#[cfg(test)]
mod intrinsic_plane_tests;

#[cfg(test)]
mod exception_tests {
    use super::try_pooled;
    use objc2::rc::Retained;
    use objc2::runtime::NSObject;

    #[test]
    fn try_pooled_catches_objc_exception_without_aborting() {
        let obj = NSObject::new();
        let error = try_pooled(|| {
            // SAFETY: `NSObject` does not implement `copy`, so the Objective-C
            // runtime throws `NSInvalidArgumentException` (`unrecognized selector`).
            let _: Retained<NSObject> = unsafe { objc2::msg_send![&obj, copy] };
        })
        .expect_err("unrecognized selector must be caught as an Objective-C exception");
        assert!(
            error.contains("unrecognized selector"),
            "unexpected exception message: {error}"
        );
    }

    #[test]
    fn try_pooled_propagates_rust_panics() {
        let outcome = std::panic::catch_unwind(|| {
            let _ = try_pooled(|| -> () { panic!("rust invariant") });
        });
        assert!(outcome.is_err(), "Rust panics must not be swallowed by try_pooled");
    }
}

#[cfg(test)]
mod threadgroup_memory_tests {
    use super::{
        checked_max_dynamic_local_bytes, checked_threadgroup_memory_bytes,
        THREADGROUP_MEMORY_ALIGNMENT,
    };

    #[test]
    fn rounds_up_to_16_byte_multiple_and_detects_overflow() {
        assert_eq!(checked_threadgroup_memory_bytes(0), Some(0));
        assert_eq!(checked_threadgroup_memory_bytes(1), Some(16));
        assert_eq!(checked_threadgroup_memory_bytes(15), Some(16));
        assert_eq!(checked_threadgroup_memory_bytes(16), Some(16));
        assert_eq!(checked_threadgroup_memory_bytes(17), Some(32));
        assert_eq!(checked_threadgroup_memory_bytes(31), Some(32));
        assert_eq!(checked_threadgroup_memory_bytes(32), Some(32));
        let max_aligned = u64::MAX - (u64::MAX % 16);
        assert_eq!(checked_threadgroup_memory_bytes(max_aligned), Some(max_aligned));
        assert_eq!(checked_threadgroup_memory_bytes(max_aligned + 1), None);
        assert_eq!(checked_threadgroup_memory_bytes(u64::MAX), None);
    }

    #[test]
    fn max_dynamic_local_bytes_rounds_down_so_launch_alignment_stays_in_budget() {
        let max_workgroup = 32_768;
        assert_eq!(checked_max_dynamic_local_bytes(max_workgroup, 0), Some(32_768));
        assert_eq!(checked_max_dynamic_local_bytes(max_workgroup, 1), Some(32_752));
        assert_eq!(checked_max_dynamic_local_bytes(max_workgroup, 15), Some(32_752));
        assert_eq!(checked_max_dynamic_local_bytes(max_workgroup, 16), Some(32_752));
        assert_eq!(checked_max_dynamic_local_bytes(max_workgroup, 20), Some(32_736));
        assert_eq!(checked_max_dynamic_local_bytes(max_workgroup, 32_760), Some(0));
        assert_eq!(checked_max_dynamic_local_bytes(max_workgroup, 32_768), Some(0));
        assert_eq!(checked_max_dynamic_local_bytes(max_workgroup, 32_769), None);

        for static_local in [0, 1, 7, 15, 16, 17, 20, 32_753, 32_760, 32_768] {
            let cap = checked_max_dynamic_local_bytes(max_workgroup, static_local).unwrap();
            assert_eq!(cap % THREADGROUP_MEMORY_ALIGNMENT, 0);
            assert!(
                static_local + checked_threadgroup_memory_bytes(cap).unwrap() <= max_workgroup
            );
            assert!(
                static_local + checked_threadgroup_memory_bytes(cap + 1).unwrap() > max_workgroup
            );
        }
    }
}
