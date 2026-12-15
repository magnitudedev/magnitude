//! Zero-intermediary Apple Metal direct execution runner (`MetalDirectRunner`).
//!
//! Responsibilities:
//! - Uses the single production [`seismic_codegen::DirectLaunchAbi`] shared
//!   with `seismic-runtime`: `buf_0..buf_{N-1}` at `[[buffer(0..N)]]` and
//!   packed `seismic_words` at `[[buffer(N)]]` when `word_count > 0`.
//! - Compiles emitted MSL directly into a live `MTLLibrary` +
//!   `MTLComputePipelineState` via `device.newLibraryWithSource` (zero
//!   `MTLIOCommandQueue`, zero `MTLFence`, zero `air.*` intrinsics).
//! - Allocates zero-copy `16 KiB` page-aligned `MTLStorageModeShared` +
//!   `MTLResourceHazardTrackingModeUntracked` UMA buffers via
//!   `newBufferWithBytesNoCopy`.
//! - Encodes dispatches into a single `MTLDispatchType::Concurrent` compute
//!   command encoder with explicit `memoryBarrierWithScope(MTLBarrierScope::Buffers)`
//!   between dependent dispatches.
//! - Measures pure GPU-side execution time exclusively via
//!   `commandBuffer.GPUStartTime()` / `commandBuffer.GPUEndTime()`, keeping
//!   MSL emission, library compilation, and pipeline creation strictly separated
//!   in [`CompileTiming`].

use crate::support::floor::HardwareFloorSpec;

/// Unmeasured Apple Silicon hardware floor specification for [`crate::support::FloorLedger`]
/// (zero hardcoded SKU-name tables; pass an explicitly measured `HardwareFloorSpec`
/// or accept `ExecutionGap::Unknown`).
pub fn apple_silicon_floor_spec(device_name: &str) -> HardwareFloorSpec {
    HardwareFloorSpec::unmeasured(device_name)
}

/// Reflected Metal device capabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub has_unified_memory: bool,
    pub max_threads_per_threadgroup: usize,
    pub recommended_max_working_set_bytes: u64,
    /// Highest Metal Shading Language version accepted by this device's compiler
    /// (`Metal3_1` / `Metal3_2` / `Metal4_0`).
    pub language_version: seismic_codegen::msl::MslVersion,
    /// `true` when the live device supports Apple10+ Metal 4.0 NAX
    /// (`MTLGPUFamilyApple10` + `MTLLanguageVersion4_0` `mpp::tensor_ops::matmul2d`).
    pub metal4_nax: bool,
}

impl MetalDeviceInfo {
    /// Preferred MSL target version gated strictly by probed hardware capability
    /// and compiler language version (`Metal3_1` / `Metal3_2` / `Metal4_0`).
    pub const fn preferred_msl_version(&self) -> seismic_codegen::msl::MslVersion {
        if self.metal4_nax && matches!(self.language_version, seismic_codegen::msl::MslVersion::Metal4_0) {
            seismic_codegen::msl::MslVersion::Metal4_0
        } else {
            self.language_version
        }
    }
}

// ============================================================================
// Live macOS Metal Implementation
// ============================================================================

#[cfg(target_os = "macos")]
mod live {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::time::Instant;

    use objc2::rc::{autoreleasepool, Retained};
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
        MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLGPUFamily,
        MTLLanguageVersion, MTLLibrary, MTLResourceOptions, MTLSize,
    };
    use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
    use seismic_codegen::msl::{
        align_up_uma_page, check_uma_page_aligned, MslEmitter, MslVersion,
        METAL_UMA_PAGE_ALIGN_BYTES,
    };
    use seismic_codegen::DirectLaunchAbi;
    use seismic_loop_ir::ValId;
    use seismic_schedule::{BoundVariant, StepNode};

    use super::{apple_silicon_floor_spec, MetalDeviceInfo};
    use crate::support::abi::LaunchPlan;
    use crate::support::floor::{
        build_execution_report_from_bound, CompileTiming, ExecutionReport, HardwareFloorSpec,
        PtxasStats, TrafficTotals,
    };
    use crate::support::vulkan_runner::{
        emit_dram_stream_read_probe, emit_fma_compute_probe, emit_null_launch_probe,
        COMPUTE_PROBE_ADD_F16X2_BITS, COMPUTE_PROBE_GRID_X, COMPUTE_PROBE_ITERS,
        COMPUTE_PROBE_MUL_F16X2_BITS, COMPUTE_PROBE_THREADS_PER_BLOCK, COMPUTE_PROBE_TOTAL_FLOPS,
        COMPUTE_PROBE_TOTAL_THREADS, DRAM_PROBE_BYTES, DRAM_PROBE_THREADS_PER_BLOCK,
        DRAM_PROBE_VECS_PER_THREAD,
    };
    use crate::support::{ExecError, ExecPod};

    struct AlignedAllocation {
        raw_ptr: NonNull<u8>,
    }

    // SAFETY: `raw_ptr` is an exclusively owned `posix_memalign` allocation
    // freed once when Objective-C invokes the Metal no-copy deallocator block
    // (or immediately if `newBufferWithBytesNoCopy` returns `None`).
    unsafe impl Send for AlignedAllocation {}

    impl Drop for AlignedAllocation {
        fn drop(&mut self) {
            unsafe {
                libc::free(self.raw_ptr.as_ptr().cast::<c_void>());
            }
        }
    }

    /// Build a Metal no-copy buffer deallocator block that retains `owner`
    /// until Objective-C deallocates the `MTLBuffer` itself (after every
    /// in-flight `MTLCommandBuffer` retaining it has released its reference).
    fn no_copy_deallocator(
        owner: AlignedAllocation,
    ) -> block2::RcBlock<dyn Fn(NonNull<c_void>, usize)> {
        let owner = std::sync::Mutex::new(Some(owner));
        block2::RcBlock::new(move |_pointer: NonNull<c_void>, _length: usize| {
            drop(
                owner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take(),
            );
        })
    }

    /// Zero-copy `16 KiB` page-aligned `MTLStorageModeShared` +
    /// `MTLResourceHazardTrackingModeUntracked` UMA buffer.
    ///
    /// Backing memory is allocated with `posix_memalign(16384)` and wrapped via
    /// `newBufferWithBytesNoCopy_length_options_deallocator` with a final
    /// `block2::RcBlock` deallocator so CPU and GPU share the exact same
    /// physical UMA pages with zero copies and the pages are freed only when
    /// Objective-C deallocates the `MTLBuffer` itself.
    pub struct UmaPageAlignedBuffer {
        mtl: Retained<ProtocolObject<dyn MTLBuffer>>,
        raw_ptr: NonNull<u8>,
        aligned_bytes: usize,
        logical_bytes: usize,
    }

    impl UmaPageAlignedBuffer {
        pub fn alloc_zeroed(
            device: &ProtocolObject<dyn MTLDevice>,
            logical_bytes: usize,
        ) -> Result<Self, ExecError> {
            let aligned_bytes = align_up_uma_page(logical_bytes.max(1));
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                libc::posix_memalign(&mut ptr, METAL_UMA_PAGE_ALIGN_BYTES, aligned_bytes)
            };
            if rc != 0 || ptr.is_null() {
                return Err(ExecError::MetalDriver {
                    op: "posix_memalign(16KiB)",
                    desc: format!("allocation of {aligned_bytes} bytes failed (errno {rc})"),
                });
            }
            unsafe {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, aligned_bytes);
            }
            if let Err(msg) = check_uma_page_aligned(ptr as usize, aligned_bytes) {
                unsafe { libc::free(ptr) };
                return Err(ExecError::InvalidConfig(msg));
            }
            let raw_ptr = NonNull::new(ptr.cast::<u8>()).expect("checked non-null");
            let non_null_void = NonNull::new(ptr).expect("checked non-null");
            let deallocator = no_copy_deallocator(AlignedAllocation { raw_ptr });

            // Untracked shared UMA buffer: explicit memoryBarrierWithScope governs ordering.
            let options = MTLResourceOptions::StorageModeShared
                | MTLResourceOptions::HazardTrackingModeUntracked;
            let mtl = autoreleasepool(|_| unsafe {
                device.newBufferWithBytesNoCopy_length_options_deallocator(
                    non_null_void,
                    aligned_bytes,
                    options,
                    Some(&deallocator),
                )
            });
            let Some(mtl) = mtl else {
                // `deallocator` drops here and frees `raw_ptr` exactly once.
                return Err(ExecError::MetalDriver {
                    op: "newBufferWithBytesNoCopy",
                    desc: format!("Metal rejected {aligned_bytes}-byte UMA buffer"),
                });
            };
            Ok(Self {
                mtl,
                raw_ptr,
                aligned_bytes,
                logical_bytes,
            })
        }

        pub fn from_slice<T: ExecPod>(
            device: &ProtocolObject<dyn MTLDevice>,
            data: &[T],
        ) -> Result<Self, ExecError> {
            let byte_len = std::mem::size_of_val(data);
            let mut buf = Self::alloc_zeroed(device, byte_len)?;
            buf.write_slice(data)?;
            Ok(buf)
        }

        pub fn addr(&self) -> usize {
            self.raw_ptr.as_ptr() as usize
        }

        pub fn aligned_bytes(&self) -> usize {
            self.aligned_bytes
        }

        pub fn logical_bytes(&self) -> usize {
            self.logical_bytes
        }

        pub fn mtl_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
            &self.mtl
        }

        pub fn write_slice<T: ExecPod>(&mut self, data: &[T]) -> Result<(), ExecError> {
            let byte_len = std::mem::size_of_val(data);
            if byte_len > self.logical_bytes {
                return Err(ExecError::InvalidConfig(format!(
                    "write of {byte_len} bytes exceeds logical UMA buffer capacity {}",
                    self.logical_bytes
                )));
            }
            if byte_len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().cast::<u8>(),
                        self.raw_ptr.as_ptr(),
                        byte_len,
                    );
                }
            }
            Ok(())
        }

        pub fn read_vec<T: ExecPod>(&self, count: usize) -> Result<Vec<T>, ExecError> {
            let byte_len = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
                ExecError::InvalidConfig("read_vec byte size overflow".into())
            })?;
            if byte_len > self.logical_bytes {
                return Err(ExecError::InvalidConfig(format!(
                    "read of {byte_len} bytes exceeds logical UMA buffer capacity {}",
                    self.logical_bytes
                )));
            }
            let mut out = vec![T::default(); count];
            if byte_len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.raw_ptr.as_ptr(),
                        out.as_mut_ptr().cast::<u8>(),
                        byte_len,
                    );
                }
            }
            Ok(out)
        }
    }

    /// Compiled Metal compute pipeline + production [`DirectLaunchAbi`].
    pub struct MetalLoadedKernel {
        pub pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pub entry_name: String,
        pub abi: DirectLaunchAbi,
        pub max_total_threads_per_threadgroup: usize,
        pub thread_execution_width: usize,
    }

    /// Buffer and scalar arguments bound to an MSL kernel's `[[buffer(slot)]]` table.
    #[derive(Default)]
    pub struct MetalBindArgs<'a> {
        pub buffers: HashMap<usize, (&'a UmaPageAlignedBuffer, usize)>,
        pub u32_params: HashMap<usize, u32>,
        pub u64_params: HashMap<usize, u64>,
        pub f32_params: HashMap<usize, f32>,
    }

    impl<'a> MetalBindArgs<'a> {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn with_buffer(mut self, ordinal: usize, buf: &'a UmaPageAlignedBuffer) -> Self {
            self.buffers.insert(ordinal, (buf, 0));
            self
        }

        pub fn with_buffer_offset(
            mut self,
            ordinal: usize,
            buf: &'a UmaPageAlignedBuffer,
            byte_offset: usize,
        ) -> Self {
            self.buffers.insert(ordinal, (buf, byte_offset));
            self
        }

        pub fn with_u32(mut self, word_idx: usize, value: u32) -> Self {
            self.u32_params.insert(word_idx, value);
            self
        }

        pub fn with_u64(mut self, word_idx: usize, value: u64) -> Self {
            self.u64_params.insert(word_idx, value);
            self
        }

        pub fn with_f32(mut self, word_idx: usize, value: f32) -> Self {
            self.f32_params.insert(word_idx, value);
            self
        }
    }

    /// One dispatch in a multi-kernel `MTLDispatchType::Concurrent` encoder graph.
    pub struct MetalGraphDispatch<'a> {
        pub kernel: &'a MetalLoadedKernel,
        pub plan: &'a LaunchPlan,
        pub args: &'a MetalBindArgs<'a>,
        /// Insert `memoryBarrierWithScope(MTLBarrierScope::Buffers)` before this
        /// dispatch when it consumes buffers written by an earlier dispatch.
        pub barrier_before: bool,
    }

    /// Zero-intermediary live Metal direct execution runner.
    pub struct MetalDirectRunner {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        info: MetalDeviceInfo,
    }

    impl MetalDirectRunner {
        /// Open the system default Apple Metal device and create a single command queue.
        pub fn open() -> Result<Self, ExecError> {
            let Some(device) = MTLCreateSystemDefaultDevice() else {
                return Err(ExecError::DriverUnavailable(
                    "MTLCreateSystemDefaultDevice returned nil".into(),
                ));
            };
            let Some(queue) = device.newCommandQueue() else {
                return Err(ExecError::MetalDriver {
                    op: "newCommandQueue",
                    desc: "failed to create MTLCommandQueue".into(),
                });
            };
            let name = autoreleasepool(|_| device.name().to_string());
            let max_tg = device.maxThreadsPerThreadgroup();
            let metal4_nax = probe_metal4_nax(&*device);
            let language_version = probe_max_msl_version(&*device, metal4_nax);
            let info = MetalDeviceInfo {
                name,
                has_unified_memory: device.hasUnifiedMemory(),
                max_threads_per_threadgroup: max_tg.width,
                recommended_max_working_set_bytes: device.recommendedMaxWorkingSetSize(),
                language_version,
                metal4_nax,
            };
            Ok(Self {
                device,
                queue,
                info,
            })
        }

        pub fn device_info(&self) -> &MetalDeviceInfo {
            &self.info
        }

        pub fn floor_spec(&self) -> HardwareFloorSpec {
            apple_silicon_floor_spec(&self.info.name)
        }

        pub fn alloc_uma_zeroed(&self, logical_bytes: usize) -> Result<UmaPageAlignedBuffer, ExecError> {
            UmaPageAlignedBuffer::alloc_zeroed(&*self.device, logical_bytes)
        }

        pub fn upload_uma_slice<T: ExecPod>(&self, data: &[T]) -> Result<UmaPageAlignedBuffer, ExecError> {
            UmaPageAlignedBuffer::from_slice(&*self.device, data)
        }

        /// Compile emitted MSL source directly via `device.newLibraryWithSource`
        /// and build a `MTLComputePipelineState`, strictly separating compile
        /// time in [`CompileTiming`].
        pub fn compile_msl(
            &self,
            entry_name: &str,
            msl: &str,
            abi: DirectLaunchAbi,
            msl_emit_ns: f64,
            version: MslVersion,
        ) -> Result<(MetalLoadedKernel, CompileTiming), ExecError> {
            if msl.contains("air.") || msl.contains("__metal_simdgroup_async_copy_2d") {
                return Err(ExecError::Compile(
                    "forbidden undocumented `air.*` intrinsic detected in MSL source".into(),
                ));
            }

            let t_lib = Instant::now();
            let library = autoreleasepool(|_| {
                let options = MTLCompileOptions::new();
                let lang = match version {
                    MslVersion::Metal3_1 => MTLLanguageVersion::Version3_1,
                    MslVersion::Metal3_2 => MTLLanguageVersion::Version3_2,
                    MslVersion::Metal4_0 => MTLLanguageVersion::Version4_0,
                };
                options.setLanguageVersion(lang);
                self.device
                    .newLibraryWithSource_options_error(&NSString::from_str(msl), Some(&options))
                    .map_err(|e| {
                        ExecError::Compile(format!(
                            "Metal newLibraryWithSource failed for `{entry_name}`: {e}"
                        ))
                    })
            })?;
            let lib_compile_ns = t_lib.elapsed().as_secs_f64() * 1e9;

            let t_pipe = Instant::now();
            let pipeline = autoreleasepool(|_| {
                let func = library
                    .newFunctionWithName(&NSString::from_str(entry_name))
                    .ok_or_else(|| {
                        ExecError::Compile(format!(
                            "MTLLibrary missing kernel function `{entry_name}`"
                        ))
                    })?;
                self.device
                    .newComputePipelineStateWithFunction_error(&func)
                    .map_err(|e| {
                        ExecError::Compile(format!(
                            "newComputePipelineStateWithFunction failed for `{entry_name}`: {e}"
                        ))
                    })
            })?;
            let pipe_build_ns = t_pipe.elapsed().as_secs_f64() * 1e9;

            let max_total_threads_per_threadgroup = pipeline.maxTotalThreadsPerThreadgroup();
            let thread_execution_width = pipeline.threadExecutionWidth();

            let loaded = MetalLoadedKernel {
                pipeline,
                entry_name: entry_name.to_string(),
                abi,
                max_total_threads_per_threadgroup,
                thread_execution_width,
            };
            let timing = CompileTiming {
                ptx_emit_ns: msl_emit_ns,
                ptxas_ns: lib_compile_ns,
                module_load_ns: pipe_build_ns,
            };
            Ok((loaded, timing))
        }

        /// Encode and execute a single kernel `warmup` + `iters` times inside a
        /// single `MTLDispatchType::Concurrent` untracked compute command encoder,
        /// returning mean GPU-side nanoseconds from `GPUStartTime()` / `GPUEndTime()`.
        pub fn dispatch_timed(
            &self,
            kernel: &MetalLoadedKernel,
            plan: &LaunchPlan,
            args: &MetalBindArgs<'_>,
            warmup: u32,
            iters: u32,
        ) -> Result<f64, ExecError> {
            if iters == 0 {
                return Err(ExecError::InvalidConfig("iters must be >= 1".into()));
            }
            if plan.grid.contains(&0) {
                return Ok(0.0);
            }
            if warmup > 0 {
                let _ = self.submit_repeated_concurrent(kernel, plan, args, warmup)?;
            }
            let total_gpu_ns = self.submit_repeated_concurrent(kernel, plan, args, iters)?;
            Ok(total_gpu_ns / f64::from(iters))
        }

        /// Encode a multi-kernel graph into ONE `MTLDispatchType::Concurrent`
        /// compute command encoder with `memoryBarrierWithScope(MTLBarrierScope::Buffers)`
        /// between dependent dispatches, returning mean GPU-side nanoseconds.
        pub fn dispatch_graph_timed(
            &self,
            ops: &[MetalGraphDispatch<'_>],
            warmup: u32,
            iters: u32,
        ) -> Result<f64, ExecError> {
            if ops.is_empty() {
                return Err(ExecError::InvalidConfig(
                    "dispatch_graph_timed requires at least 1 op".into(),
                ));
            }
            if iters == 0 {
                return Err(ExecError::InvalidConfig("iters must be >= 1".into()));
            }
            if warmup > 0 {
                let _ = self.submit_graph_concurrent(ops, warmup)?;
            }
            let total_gpu_ns = self.submit_graph_concurrent(ops, iters)?;
            Ok(total_gpu_ns / f64::from(iters))
        }

        fn submit_repeated_concurrent(
            &self,
            kernel: &MetalLoadedKernel,
            plan: &LaunchPlan,
            args: &MetalBindArgs<'_>,
            count: u32,
        ) -> Result<f64, ExecError> {
            let op = MetalGraphDispatch {
                kernel,
                plan,
                args,
                barrier_before: false,
            };
            self.submit_graph_concurrent(std::slice::from_ref(&op), count)
        }

        fn submit_graph_concurrent(
            &self,
            ops: &[MetalGraphDispatch<'_>],
            repeats: u32,
        ) -> Result<f64, ExecError> {
            if ops.iter().all(|op| op.plan.grid.contains(&0)) {
                return Ok(0.0);
            }
            autoreleasepool(|_| {
                let cmd_buf = self.queue.commandBufferWithUnretainedReferences().ok_or_else(|| {
                    ExecError::MetalDriver {
                        op: "commandBufferWithUnretainedReferences",
                        desc: "failed to allocate MTLCommandBuffer".into(),
                    }
                })?;
                struct ComputeEncoderGuard(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>);

                impl Drop for ComputeEncoderGuard {
                    fn drop(&mut self) {
                        self.0.endEncoding();
                    }
                }

                let encoder = ComputeEncoderGuard(
                    cmd_buf
                        .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                        .ok_or_else(|| ExecError::MetalDriver {
                            op: "computeCommandEncoderWithDispatchType(Concurrent)",
                            desc: "failed to open concurrent compute encoder".into(),
                        })?,
                );

                for rep in 0..repeats {
                    if rep > 0 {
                        // Separate repeated iterations on shared output buffers.
                        encoder.0.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    }
                    for (op_idx, op) in ops.iter().enumerate() {
                        if op.barrier_before && (op_idx > 0 || rep > 0) {
                            encoder.0.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                        }
                        encode_one_dispatch(&*encoder.0, op.kernel, op.plan, op.args)?;
                    }
                }
                drop(encoder);
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();

                let status = cmd_buf.status();
                if status != MTLCommandBufferStatus::Completed {
                    let err_desc = cmd_buf
                        .error()
                        .map(|e| e.to_string())
                        .unwrap_or_else(|| format!("status={status:?}"));
                    return Err(ExecError::MetalDriver {
                        op: "waitUntilCompleted",
                        desc: format!("Metal command buffer failed: {err_desc}"),
                    });
                }

                let start_s = cmd_buf.GPUStartTime();
                let end_s = cmd_buf.GPUEndTime();
                if !(end_s >= start_s && start_s.is_finite() && end_s.is_finite()) {
                    return Err(ExecError::MetalDriver {
                        op: "GPUStartTime/GPUEndTime",
                        desc: format!(
                            "invalid GPU timestamps: start={start_s}s, end={end_s}s"
                        ),
                    });
                }
                Ok((end_s - start_s) * 1e9)
            })
        }

        /// Measure the live Apple Metal GPU's null-dispatch launch floor and
        /// 256 MiB streaming DRAM read bandwidth (exceeding SLC, or honoring
        /// explicit `SEISMIC_PEAK_HBM_GB_S`) to construct a zero-SKU-table
        /// [`HardwareFloorSpec`].
        pub fn probe_live_hardware_floor(&self) -> Result<HardwareFloorSpec, ExecError> {
            let probe_msl_version = self.info.preferred_msl_version();
            // 1. Measure actual null-dispatch launch floor inside a concurrent encoder.
            let null_abi = DirectLaunchAbi::new(0, 0);
            let null_emitter = MslEmitter::new(probe_msl_version, "null_launch_probe", null_abi);
            emit_null_launch_probe(&null_emitter);
            let null_msl = null_emitter.try_finish().map_err(ExecError::Compile)?;
            let (null_loaded, _) = self.compile_msl(
                "null_launch_probe",
                &null_msl,
                null_abi,
                0.0,
                probe_msl_version,
            )?;
            let null_plan = LaunchPlan::direct([1, 1, 1], [1, 1, 1], 0, None)?;
            let null_args = MetalBindArgs::new();
            let measured_launch_floor_ns =
                self.dispatch_timed(&null_loaded, &null_plan, &null_args, 20, 200)?;
            if !(measured_launch_floor_ns > 0.0 && measured_launch_floor_ns.is_finite()) {
                return Err(ExecError::MetalDriver {
                    op: "probe_live_hardware_floor(null_launch)",
                    desc: format!(
                        "invalid null-dispatch launch latency: {measured_launch_floor_ns} ns"
                    ),
                });
            }

            // 2. Measure live FP16 FMA compute ceiling via 8-accumulator fma_f16x2 micro-probe.
            let compute_abi = DirectLaunchAbi::new(1, 3);
            let compute_emitter =
                MslEmitter::new(probe_msl_version, "fma_compute_probe", compute_abi);
            emit_fma_compute_probe(&compute_emitter)?;
            let compute_msl = compute_emitter.try_finish().map_err(ExecError::Compile)?;
            let (compute_loaded, _) = self.compile_msl(
                "fma_compute_probe",
                &compute_msl,
                compute_abi,
                0.0,
                probe_msl_version,
            )?;
            let d_compute_sink = self.alloc_uma_zeroed(COMPUTE_PROBE_TOTAL_THREADS * 4)?;
            let compute_plan = LaunchPlan::direct(
                [COMPUTE_PROBE_GRID_X, 1, 1],
                [COMPUTE_PROBE_THREADS_PER_BLOCK, 1, 1],
                0,
                None,
            )?;
            let compute_args = MetalBindArgs::new()
                .with_buffer(0, &d_compute_sink)
                .with_u32(0, COMPUTE_PROBE_ITERS)
                .with_u32(1, COMPUTE_PROBE_MUL_F16X2_BITS)
                .with_u32(2, COMPUTE_PROBE_ADD_F16X2_BITS);
            let compute_ns =
                self.dispatch_timed(&compute_loaded, &compute_plan, &compute_args, 3, 10)?;
            if !(compute_ns > 0.0 && compute_ns.is_finite()) {
                return Err(ExecError::MetalDriver {
                    op: "probe_live_hardware_floor(compute_probe)",
                    desc: format!("invalid compute probe GPU time: {compute_ns} ns"),
                });
            }
            let compute_sink_host: Vec<f32> =
                d_compute_sink.read_vec(COMPUTE_PROBE_TOTAL_THREADS)?;
            if !compute_sink_host.iter().all(|&v| v > 0.0 && v.is_finite()) {
                return Err(ExecError::ParityMismatch(
                    "Metal FMA compute probe sink contained non-positive or non-finite value"
                        .into(),
                ));
            }
            let measured_tflops = (COMPUTE_PROBE_TOTAL_FLOPS as f64) / (compute_ns * 1_000.0);

            if let Ok(raw) = std::env::var("SEISMIC_PEAK_HBM_GB_S") {
                if let Ok(bw) = raw.trim().parse::<f64>() {
                    if bw > 0.0 && bw.is_finite() {
                        return Ok(HardwareFloorSpec {
                            device_name: self.info.name.clone(),
                            peak_hbm_gb_s: Some(bw),
                            peak_compute_tflops: Some(measured_tflops),
                            io_floor_ns: None,
                            launch_floor_ns: Some(measured_launch_floor_ns),
                        });
                    }
                }
            }

            // 2. Measure live 256 MiB streaming DRAM read ceiling via 128-bit v4.u32 loads.
            let probe_abi = DirectLaunchAbi::new(2, 0);
            let probe_emitter =
                MslEmitter::new(probe_msl_version, "dram_stream_read_probe", probe_abi);
            let grid_x = emit_dram_stream_read_probe(&probe_emitter)?;
            let probe_msl = probe_emitter.try_finish().map_err(ExecError::Compile)?;
            let (probe_loaded, _) = self.compile_msl(
                "dram_stream_read_probe",
                &probe_msl,
                probe_abi,
                0.0,
                probe_msl_version,
            )?;

            let src_init = vec![1u32; DRAM_PROBE_BYTES / 4];
            let d_src = self.upload_uma_slice(&src_init)?;
            let d_sink = self.alloc_uma_zeroed((grid_x as usize) * 4)?;

            let plan = LaunchPlan::direct(
                [grid_x, 1, 1],
                [DRAM_PROBE_THREADS_PER_BLOCK, 1, 1],
                DRAM_PROBE_THREADS_PER_BLOCK * 4,
                None,
            )?;
            let args = MetalBindArgs::new()
                .with_buffer(0, &d_src)
                .with_buffer(1, &d_sink);
            let probe_ns = self.dispatch_timed(&probe_loaded, &plan, &args, 5, 25)?;
            if !(probe_ns > 0.0 && probe_ns.is_finite()) {
                return Err(ExecError::MetalDriver {
                    op: "probe_live_hardware_floor(dram_probe)",
                    desc: format!("invalid DRAM probe GPU time: {probe_ns} ns"),
                });
            }

            let sink_host: Vec<u32> = d_sink.read_vec(grid_x as usize)?;
            let expected_cta_sum = DRAM_PROBE_THREADS_PER_BLOCK * DRAM_PROBE_VECS_PER_THREAD * 4;
            if !sink_host.iter().all(|&v| v == expected_cta_sum && v != 0) {
                return Err(ExecError::ParityMismatch(format!(
                    "Metal DRAM bandwidth probe sink mismatch (expected every CTA to reduce to {expected_cta_sum})"
                )));
            }

            let measured_gb_s = (DRAM_PROBE_BYTES as f64) / probe_ns;
            Ok(HardwareFloorSpec {
                device_name: self.info.name.clone(),
                peak_hbm_gb_s: Some(measured_gb_s),
                peak_compute_tflops: Some(measured_tflops),
                io_floor_ns: None,
                launch_floor_ns: Some(measured_launch_floor_ns),
            })
        }

        /// Lower the `StepNode::Kernel` at `kernel_node_idx` in `bound` directly
        /// to MSL, compile it on the live Metal GPU, time execution via
        /// `GPUStartTime()` / `GPUEndTime()`, and return an [`ExecutionReport`].
        #[allow(clippy::too_many_arguments)]
        pub fn execute_bound_kernel(
            &self,
            bound: &BoundVariant<'_>,
            kernel_node_idx: usize,
            kernel_name: &str,
            version: MslVersion,
            lowering_ctx: &LoweringContext,
            scalar_params: &HashMap<ValId, i64>,
            bind_args: &MetalBindArgs<'_>,
            traffic: TrafficTotals,
            flops: u64,
            warmup: u32,
            iters: u32,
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
            let abi = lowering_ctx.direct_launch_abi();
            let emitter = MslEmitter::new(version, kernel_name, abi);
            lower_scheduled_kernel(&emitter, kernel, lowering_ctx)
                .map_err(|e| ExecError::Compile(format!("MSL lowering failed: {e}")))?;
            let msl = emitter.try_finish().map_err(ExecError::Compile)?;
            let msl_emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

            let plan = LaunchPlan::from_scheduled_kernel(kernel, bound, scalar_params, None)?;
            let (loaded, compile_timing) =
                self.compile_msl(kernel_name, &msl, abi, msl_emit_ns, version)?;
            let gpu_ns = self.dispatch_timed(&loaded, &plan, bind_args, warmup, iters)?;

            let report = build_execution_report_from_bound(
                bound,
                self.floor_spec(),
                traffic,
                flops,
                gpu_ns,
                PtxasStats::default(),
                compile_timing,
                0,
                0,
            );
            Ok((report, msl))
        }
    }

    /// Probe the highest Metal Shading Language version (`Metal4_0` -> `Metal3_2` -> `Metal3_1`)
    /// accepted by the live Metal compiler on this device.
    fn probe_max_msl_version(
        device: &ProtocolObject<dyn MTLDevice>,
        metal4_nax: bool,
    ) -> MslVersion {
        if metal4_nax {
            return MslVersion::Metal4_0;
        }
        const LANG_PROBE_MSL: &str =
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void seismic_lang_probe() {}\n";
        let accepts_3_2 = autoreleasepool(|_| {
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version3_2);
            device
                .newLibraryWithSource_options_error(
                    &NSString::from_str(LANG_PROBE_MSL),
                    Some(&options),
                )
                .is_ok()
        });
        if accepts_3_2 {
            MslVersion::Metal3_2
        } else {
            MslVersion::Metal3_1
        }
    }

    /// Probe whether the live Metal device supports Apple10+ Metal 4.0 NAX
    /// (`MTLGPUFamilyApple10` + `MTLLanguageVersion4_0` `mpp::tensor_ops::matmul2d`).
    fn probe_metal4_nax(device: &ProtocolObject<dyn MTLDevice>) -> bool {
        if !device.supportsFamily(MTLGPUFamily::Apple10) {
            return false;
        }
        const NAX_PROBE_MSL: &str = "\
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
kernel void seismic_nax_probe(device half* a [[buffer(0)]], device half* b [[buffer(1)]], device float* c [[buffer(2)]]) {
    auto ta = metal::tensor<device half, metal::dextents<int32_t, 2>, metal::tensor_inline>(a, metal::dextents<int32_t, 2>(16, 16));
    auto tb = metal::tensor<device half, metal::dextents<int32_t, 2>, metal::tensor_inline>(b, metal::dextents<int32_t, 2>(16, 16));
    auto tc = metal::tensor<device float, metal::dextents<int32_t, 2>, metal::tensor_inline>(c, metal::dextents<int32_t, 2>(16, 16));
    constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(16, 16, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<d, metal::execution_simdgroups<1>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) { acc[i] = 0.0f; } }
    op.run(ta, tb, acc);
    acc.store(tc);
}
";
        autoreleasepool(|_| {
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version4_0);
            let library = match device.newLibraryWithSource_options_error(
                &NSString::from_str(NAX_PROBE_MSL),
                Some(&options),
            ) {
                Ok(lib) => lib,
                Err(e) => {
                    eprintln!("[metal_runner] Apple10 NAX probe compile failed: {e}");
                    return false;
                }
            };
            let Some(func) = library.newFunctionWithName(&NSString::from_str("seismic_nax_probe"))
            else {
                return false;
            };
            match device.newComputePipelineStateWithFunction_error(&func) {
                Ok(_) => true,
                Err(e) => {
                    eprintln!("[metal_runner] Apple10 NAX probe pipeline failed: {e}");
                    false
                }
            }
        })
    }

    fn encode_one_dispatch(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        kernel: &MetalLoadedKernel,
        plan: &LaunchPlan,
        args: &MetalBindArgs<'_>,
    ) -> Result<(), ExecError> {
        if plan.grid.contains(&0) {
            return Ok(());
        }
        let total_threads = (plan.block[0] as usize)
            .saturating_mul(plan.block[1] as usize)
            .saturating_mul(plan.block[2] as usize);
        if total_threads > kernel.max_total_threads_per_threadgroup {
            return Err(ExecError::InvalidConfig(format!(
                "threadgroup size {total_threads} exceeds Metal pipeline max {}",
                kernel.max_total_threads_per_threadgroup
            )));
        }

        encoder.setComputePipelineState(&*kernel.pipeline);
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = kernel.abi;
        for ordinal in 0..buffer_count {
            let (buf, offset) = args.buffers.get(&ordinal).ok_or_else(|| {
                ExecError::Abi(format!(
                    "MSL kernel `{}` requires buffer ordinal `buf_{ordinal}` (slot {ordinal}) which was not bound",
                    kernel.entry_name
                ))
            })?;
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(buf.mtl_buffer()), *offset, ordinal);
            }
        }
        if word_count > 0 {
            let mut words = vec![0u64; word_count];
            for (&idx, &v) in &args.u32_params {
                if idx >= word_count {
                    return Err(ExecError::Abi(format!(
                        "MSL kernel `{}` u32 word_idx {idx} out of bounds for DirectLaunchAbi word_count={word_count}",
                        kernel.entry_name
                    )));
                }
                words[idx] = u64::from(v);
            }
            for (&idx, &v) in &args.u64_params {
                if idx >= word_count {
                    return Err(ExecError::Abi(format!(
                        "MSL kernel `{}` u64 word_idx {idx} out of bounds for DirectLaunchAbi word_count={word_count}",
                        kernel.entry_name
                    )));
                }
                words[idx] = v;
            }
            for (&idx, &v) in &args.f32_params {
                if idx >= word_count {
                    return Err(ExecError::Abi(format!(
                        "MSL kernel `{}` f32 word_idx {idx} out of bounds for DirectLaunchAbi word_count={word_count}",
                        kernel.entry_name
                    )));
                }
                words[idx] = u64::from(v.to_bits());
            }
            let ptr = NonNull::new(words.as_ptr() as *mut c_void)
                .expect("non-empty Vec<u64> has non-null pointer");
            unsafe {
                encoder.setBytes_length_atIndex(
                    ptr,
                    words.len() * std::mem::size_of::<u64>(),
                    buffer_count,
                );
            }
        }

        let threadgroups = MTLSize {
            width: plan.grid[0] as usize,
            height: plan.grid[1] as usize,
            depth: plan.grid[2] as usize,
        };
        let threads_per_tg = MTLSize {
            width: plan.block[0] as usize,
            height: plan.block[1] as usize,
            depth: plan.block[2] as usize,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
        Ok(())
    }
}

#[cfg(target_os = "macos")]
pub use live::{
    MetalBindArgs, MetalDirectRunner, MetalGraphDispatch, MetalLoadedKernel, UmaPageAlignedBuffer,
};

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::support::ExecError;

    #[test]
    fn uma_buffer_enforces_logical_bounds_and_releases_via_mtl_deallocator() {
        let Ok(runner) = MetalDirectRunner::open() else {
            return;
        };
        let mut buf = runner
            .alloc_uma_zeroed(4)
            .expect("alloc 4-byte logical UMA buffer");
        assert_eq!(buf.logical_bytes(), 4);
        assert!(buf.aligned_bytes() >= 16_384);

        buf.write_slice(&[0x1234_5678u32])
            .expect("4-byte write fits logical capacity");
        assert_eq!(
            buf.read_vec::<u32>(1).expect("4-byte read fits logical capacity"),
            vec![0x1234_5678u32]
        );

        let write_err = buf
            .write_slice(&[1u32, 2u32])
            .expect_err("8-byte write must reject against 4-byte logical capacity");
        assert!(matches!(write_err, ExecError::InvalidConfig(_)));

        let read_err = buf
            .read_vec::<u32>(2)
            .expect_err("8-byte read must reject against 4-byte logical capacity");
        assert!(matches!(read_err, ExecError::InvalidConfig(_)));
    }
}
