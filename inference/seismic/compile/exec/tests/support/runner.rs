//! Zero-intermediary live CUDA execution runner (`CudaDirectRunner`).
//!
//! Compiles PTX emitted by `seismic_codegen::ptx::PtxEmitter` directly via
//! `ptxas -O3 -arch=<sm>` (or `cuModuleLoadDataEx` JIT fallback), applies
//! zero-SMEM `MAX_L1` carveout and optional persisting L2 policy, supports
//! CUDA Graph capture/replay for multi-kernel `StepGraph`s, and measures GPU
//! execution exclusively via `cuEventRecord` + `cuEventElapsedTime`.

use std::ffi::{c_int, c_uint, CString};
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::support::abi::{
    BindArgs, BoundTensorMap, CarveoutPolicy, GpuBuffer, L2PersistPolicy, LaunchPlan, PtxModule,
    PtxSignature, RetainedAllocation,
};
use crate::support::driver::{
    CUtensorMapDataType, CUtensorMapL2promotion, CUtensorMapSwizzle, CuStreamAttrValue,
    CudaContext, CudaDeviceInfo, CudaEvent, CudaGraphExec, CudaModule, CudaStream, DeviceBuffer,
    Handle, HostMappedU64, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    CU_LIMIT_PERSISTING_L2_CACHE_SIZE, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
};
use crate::support::floor::{parse_ptxas_stats, CompileTiming, HardwareFloorSpec, PtxasStats};
use crate::support::{ExecError, ExecPod};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Compile PTX text into a SASS cubin via `ptxas -v -O3 -arch=<arch>`.
///
/// Returns `(cubin_bytes, ptxas_stats, ptxas_elapsed_ns)`. Fails closed if
/// `ptxas` returns a non-zero exit status.
pub fn compile_ptx_with_ptxas(
    ptx: &str,
    arch: &str,
    forbid_spills: bool,
) -> Result<(Vec<u8>, PtxasStats, f64), ExecError> {
    let unique = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();
    let ptx_path = tmp_dir.join(format!("seismic_exec_{pid}_{unique}.ptx"));
    let cubin_path = tmp_dir.join(format!("seismic_exec_{pid}_{unique}.cubin"));

    std::fs::write(&ptx_path, ptx)
        .map_err(|e| ExecError::Compile(format!("failed to write temp PTX: {e}")))?;

    let t0 = Instant::now();
    let output = Command::new("ptxas")
        .args(["-v", "-O3", &format!("-arch={arch}"), "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output();
    let ptxas_ns = t0.elapsed().as_secs_f64() * 1e9;

    let _ = std::fs::remove_file(&ptx_path);

    let output = match output {
        Ok(o) => o,
        Err(e) => {
            let _ = std::fs::remove_file(&cubin_path);
            return Err(ExecError::PtxasUnavailable(format!(
                "failed to invoke `ptxas`: {e}"
            )));
        }
    };

    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let _ = std::fs::remove_file(&cubin_path);
        return Err(ExecError::Compile(format!(
            "ptxas -arch={arch} failed (status {}):\n{stderr}",
            output.status
        )));
    }

    let stats = parse_ptxas_stats(&stderr);
    if forbid_spills && stats.total_spill_bytes() > 0 {
        let _ = std::fs::remove_file(&cubin_path);
        return Err(ExecError::Compile(format!(
            "ptxas reported non-zero register spills ({} store B, {} load B):\n{stderr}",
            stats.spill_store_bytes, stats.spill_load_bytes
        )));
    }

    let cubin = std::fs::read(&cubin_path)
        .map_err(|e| ExecError::Compile(format!("failed to read cubin output: {e}")))?;
    let _ = std::fs::remove_file(&cubin_path);

    Ok((cubin, stats, ptxas_ns))
}

/// A compiled and loaded CUDA kernel with parsed ABI signature and reflected
/// hardware resource counts.
pub struct LoadedKernel {
    module: Arc<CudaModule>,
    pub(crate) function: Handle,
    pub signature: PtxSignature,
    pub carveout: CarveoutPolicy,
    pub stats: PtxasStats,
}

unsafe impl Send for LoadedKernel {}
unsafe impl Sync for LoadedKernel {}

/// An instantiated CUDA Graph capturing a multi-kernel `StepGraph`.
///
/// Retains `Arc<CudaModule>` handles and every bound GPU buffer allocation for
/// every captured kernel so `CUmodule` and device memory resources remain alive
/// until after `exec` (`CUgraphExec`) is destroyed.
pub struct CapturedStepGraph {
    pub(crate) exec: CudaGraphExec,
    pub kernel_count: usize,
    _modules: Vec<Arc<CudaModule>>,
    _allocations: Vec<RetainedAllocation>,
}

/// Queue-owned submission epoch tracker for [`CudaDirectRunner`].
///
/// Serializes `(retain at epoch + stream enqueue)` against `(record fence at epoch)`
/// so concurrent `launch_async` / `synchronize` / `launch_timed` calls retire only
/// the fenced prefix `epoch <= completed_epoch` and never drop newer submissions.
#[derive(Default)]
struct StreamQueue {
    last_epoch: u64,
    completed_epoch: u64,
    in_flight: Vec<(u64, RetainedAllocation)>,
}

impl StreamQueue {
    fn next_epoch(&mut self) -> u64 {
        self.last_epoch = self
            .last_epoch
            .checked_add(1)
            .expect("CudaDirectRunner stream submission epoch overflow");
        self.last_epoch
    }

    fn retain_allocation(&mut self, epoch: u64, alloc: RetainedAllocation) {
        if let Some(existing) = self
            .in_flight
            .iter_mut()
            .find(|(_, existing)| Arc::ptr_eq(existing, &alloc))
        {
            existing.0 = existing.0.max(epoch);
        } else {
            self.in_flight.push((epoch, alloc));
        }
    }

    fn retain_launch(&mut self, epoch: u64, kernel: &LoadedKernel, args: &BindArgs) {
        self.retain_allocation(epoch, Arc::clone(&kernel.module) as RetainedAllocation);
        for alloc in args.retained_allocations() {
            self.retain_allocation(epoch, alloc);
        }
    }

    fn retire_up_to(&mut self, completed_epoch: u64) -> Vec<RetainedAllocation> {
        if completed_epoch > self.completed_epoch {
            self.completed_epoch = completed_epoch;
        }
        let cutoff = self.completed_epoch;
        let mut retired = Vec::new();
        let mut i = 0;
        while i < self.in_flight.len() {
            if self.in_flight[i].0 <= cutoff {
                retired.push(self.in_flight.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
        retired
    }

    fn quarantine_all(&mut self) {
        let leaked = std::mem::take(&mut self.in_flight);
        std::mem::forget(leaked);
    }
}

/// Zero-intermediary live CUDA execution runner.
pub struct CudaDirectRunner {
    ctx: Arc<CudaContext>,
    stream: CudaStream,
    /// Queue-owned submission epoch lock serializing stream enqueues and
    /// fence recordings so `CudaModule` and GPU buffer allocations remain
    /// retained until a fence at or after their submission epoch completes.
    queue: Mutex<StreamQueue>,
}

impl Drop for CudaDirectRunner {
    fn drop(&mut self) {
        let queue = self.queue.get_mut().unwrap_or_else(|e| e.into_inner());
        if self.stream.synchronize().is_ok() {
            queue.in_flight.clear();
        } else if !queue.in_flight.is_empty() {
            // Stream synchronization failed (e.g. sticky device error or lost
            // context); GPU work may still reference retained modules or device
            // buffers. Quarantine them instead of running `cuMemFree` /
            // `cuModuleUnload` on potentially active device resources.
            queue.quarantine_all();
        }
    }
}

impl CudaDirectRunner {
    /// Open CUDA device `ordinal` (typically `0`) and create a non-blocking stream.
    pub fn open(ordinal: i32) -> Result<Self, ExecError> {
        let ctx = CudaContext::retain(ordinal)?;
        let stream = CudaStream::new(&ctx)?;
        Ok(Self {
            ctx,
            stream,
            queue: Mutex::new(StreamQueue::default()),
        })
    }

    fn retire_epoch(&self, completed_epoch: u64) {
        let retired = {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.retire_up_to(completed_epoch)
        };
        drop(retired);
    }

    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.ctx.info
    }

    pub fn floor_spec(&self) -> HardwareFloorSpec {
        HardwareFloorSpec::unmeasured(self.ctx.info.name.clone())
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Compile an emitted [`PtxModule`] via `ptxas -O3 -arch=<target>` (falling
    /// back to driver JIT via `cuModuleLoadDataEx` if `ptxas` is not in PATH),
    /// load the `CUfunction`, apply [`CarveoutPolicy`], and reflect actual
    /// register/SMEM/spill counts.
    pub fn load_ptx(
        &self,
        emitted: &PtxModule,
        ptx_emit_ns: f64,
        arch_override: Option<&str>,
        carveout: CarveoutPolicy,
        forbid_spills: bool,
    ) -> Result<(LoadedKernel, CompileTiming), ExecError> {
        let signature = emitted.signature.clone();
        let ptx = emitted.ptx.as_str();
        let arch = arch_override
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| self.ctx.info.ptxas_arch());

        let (image, mut stats, ptxas_ns) = match compile_ptx_with_ptxas(ptx, &arch, forbid_spills) {
            Ok(ok) => ok,
            Err(ExecError::PtxasUnavailable(_)) => {
                // Fall back to CUDA driver JIT (requires NUL-terminated PTX).
                let c_ptx = CString::new(ptx).map_err(|_| {
                    ExecError::Compile("PTX source contains interior NUL byte".into())
                })?;
                (c_ptx.into_bytes_with_nul(), PtxasStats::default(), 0.0)
            }
            Err(other) => return Err(other),
        };

        let t_load = Instant::now();
        let module = CudaModule::load(&self.ctx, &image)?;
        let function = module.function(&signature.entry_name)?;

        // Opt into >48 KiB dynamic shared memory when PtxEmitter promoted SMEM
        // into `.extern .shared __seismic_dyn_smem[]`.
        if signature.dynamic_smem_bytes > 0 {
            self.ctx.driver.check(
                unsafe {
                    (self.ctx.driver.cu_func_set_attribute)(
                        function,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        signature.dynamic_smem_bytes as c_int,
                    )
                },
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )?;
        }

        // Zero-SMEM decode kernels request MAX_L1 carveout = 0.
        if carveout == CarveoutPolicy::MaxL1 {
            self.ctx.driver.check(
                unsafe {
                    (self.ctx.driver.cu_func_set_attribute)(
                        function,
                        CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        carveout.cuda_carveout_value() as c_int,
                    )
                },
                "cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)",
            )?;
        }

        // Reflect actual driver-reported regs / static SMEM / local bytes if not set by ptxas.
        let mut regs: c_int = 0;
        if unsafe { (self.ctx.driver.cu_func_get_attribute)(&mut regs, CU_FUNC_ATTRIBUTE_NUM_REGS, function) } == 0
            && regs > 0
            && stats.registers_per_thread.is_none()
        {
            stats.registers_per_thread = Some(regs as u32);
        }
        let mut smem: c_int = 0;
        if unsafe { (self.ctx.driver.cu_func_get_attribute)(&mut smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function) } == 0
            && smem >= 0
            && stats.static_smem_bytes.is_none()
        {
            stats.static_smem_bytes = Some(smem as u32);
        }
        let mut local_bytes: c_int = 0;
        if unsafe { (self.ctx.driver.cu_func_get_attribute)(&mut local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function) } == 0
            && local_bytes > 0
            && forbid_spills
            && stats.total_spill_bytes() == 0
        {
            return Err(ExecError::Compile(format!(
                "driver reported non-zero local memory ({local_bytes} B/thread) on `{}`",
                signature.entry_name
            )));
        }

        let module_load_ns = t_load.elapsed().as_secs_f64() * 1e9;
        let timing = CompileTiming {
            ptx_emit_ns,
            ptxas_ns,
            module_load_ns,
        };
        Ok((
            LoadedKernel {
                module: Arc::new(module),
                function,
                signature,
                carveout,
                stats,
            },
            timing,
        ))
    }

    /// Allocate a device buffer of `bytes` bytes.
    pub fn alloc_device_bytes(&self, bytes: usize) -> Result<DeviceBuffer, ExecError> {
        DeviceBuffer::alloc(&self.ctx, bytes)
    }

    /// Upload a typed slice of plain-old-data elements to a newly allocated device buffer.
    pub fn upload_slice<T: ExecPod>(&self, data: &[T]) -> Result<DeviceBuffer, ExecError> {
        let bytes = std::mem::size_of_val(data);
        let buf = DeviceBuffer::alloc(&self.ctx, bytes)?;
        if bytes > 0 {
            let raw = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes) };
            buf.copy_from_host(raw)?;
        }
        Ok(buf)
    }

    /// Download `len` typed elements from a device buffer into a host `Vec<T>`.
    pub fn download_vec<T: ExecPod>(
        &self,
        buf: &DeviceBuffer,
        len: usize,
    ) -> Result<Vec<T>, ExecError> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| ExecError::InvalidConfig("download_vec byte size overflow".into()))?;
        if bytes > buf.bytes() {
            return Err(ExecError::InvalidConfig(format!(
                "DtoH copy of {bytes} bytes exceeds logical device buffer size {}",
                buf.bytes()
            )));
        }
        let mut out = vec![T::default(); len];
        if bytes > 0 {
            let raw =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes) };
            buf.copy_to_host(raw)?;
        }
        Ok(out)
    }

    /// Allocate zero-copy host-mapped `u64` slots for real host-device protocol signaling.
    pub fn alloc_host_mapped_u64(&self, len: usize) -> Result<HostMappedU64, ExecError> {
        HostMappedU64::alloc_zeroed(&self.ctx, len)
    }

    /// Encode a 2D tiled TMA descriptor (`CUtensorMap`) on the runner's context
    /// targeting `buf` at `byte_offset`, retaining `buf`'s backing allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tensor_map_2d(
        &self,
        data_type: CUtensorMapDataType,
        buf: &impl GpuBuffer,
        byte_offset: u64,
        global_dim: [u64; 2],
        global_stride_bytes: u64,
        box_dim: [u32; 2],
        swizzle: CUtensorMapSwizzle,
        l2_promotion: CUtensorMapL2promotion,
    ) -> Result<BoundTensorMap, ExecError> {
        self.ctx.encode_tensor_map_2d(
            data_type,
            buf,
            byte_offset,
            global_dim,
            global_stride_bytes,
            box_dim,
            swizzle,
            l2_promotion,
        )
    }

    /// Apply persisting L2 set-aside (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`) and
    /// stream access policy window (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`).
    pub fn apply_l2_persist(&self, policy: &L2PersistPolicy) -> Result<(), ExecError> {
        self.ctx.make_current()?;
        if self.ctx.info.max_persisting_l2_bytes == 0 {
            return Ok(());
        }
        let clamped = policy
            .set_aside_bytes
            .min(self.ctx.info.max_persisting_l2_bytes);
        if clamped > 0 {
            self.ctx.driver.check(
                unsafe { (self.ctx.driver.cu_ctx_set_limit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped) },
                "cuCtxSetLimit(PERSISTING_L2_CACHE_SIZE)",
            )?;
        }
        if let Some(set_attr) = self.ctx.driver.cu_stream_set_attribute {
            let val = CuStreamAttrValue::access_policy(policy);
            self.ctx.driver.check(
                unsafe { set_attr(self.stream.handle, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) },
                "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)",
            )?;
        }
        Ok(())
    }

    /// Clear the stream's persisting L2 access policy window.
    pub fn reset_l2_persist(&self) -> Result<(), ExecError> {
        self.ctx.make_current()?;
        if let Some(set_attr) = self.ctx.driver.cu_stream_set_attribute {
            let val = CuStreamAttrValue::clear_access_policy();
            self.ctx.driver.check(
                unsafe { set_attr(self.stream.handle, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) },
                "cuStreamSetAttribute(clear ACCESS_POLICY_WINDOW)",
            )?;
        }
        Ok(())
    }

    fn launch_on_stream_raw(
        &self,
        kernel: &LoadedKernel,
        plan: &LaunchPlan,
        args: &BindArgs,
    ) -> Result<(), ExecError> {
        if plan.grid.contains(&0) {
            return Ok(());
        }
        self.ctx.make_current()?;
        let mut resolved = args.resolve(&kernel.signature)?;
        let mut param_ptrs = resolved.as_param_ptrs();
        let params_ptr = if param_ptrs.is_empty() {
            ptr::null_mut()
        } else {
            param_ptrs.as_mut_ptr()
        };
        let dynamic_smem_bytes = plan
            .dynamic_smem_bytes
            .max(kernel.signature.dynamic_smem_bytes);
        self.ctx.driver.check(
            unsafe {
                (self.ctx.driver.cu_launch_kernel)(
                    kernel.function,
                    plan.grid[0] as c_uint,
                    plan.grid[1] as c_uint,
                    plan.grid[2] as c_uint,
                    plan.block[0] as c_uint,
                    plan.block[1] as c_uint,
                    plan.block[2] as c_uint,
                    dynamic_smem_bytes as c_uint,
                    self.stream.handle,
                    params_ptr,
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    /// Enqueue a single kernel launch on `self.stream` without synchronizing.
    ///
    /// Serializes retention at a fresh submission epoch with `cuLaunchKernel`
    /// under `self.queue`, preventing GPU use-after-free if the caller drops
    /// handles or another thread calls [`Self::synchronize`] concurrently.
    pub fn launch_async(
        &self,
        kernel: &LoadedKernel,
        plan: &LaunchPlan,
        args: &BindArgs,
    ) -> Result<(), ExecError> {
        if plan.grid.contains(&0) {
            return Ok(());
        }
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let epoch = queue.next_epoch();
        queue.retain_launch(epoch, kernel, args);
        self.launch_on_stream_raw(kernel, plan, args)
    }

    /// Synchronize the runner's stream up to a recorded fence and release only
    /// the in-flight kernel/buffer retentions whose submission epoch is at or
    /// before that fence.
    pub fn synchronize(&self) -> Result<(), ExecError> {
        let fence = CudaEvent::new(&self.ctx)?;
        let target_epoch = {
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            fence.record(&self.stream)?;
            queue.last_epoch
        };
        fence.synchronize()?;
        self.retire_epoch(target_epoch);
        Ok(())
    }

    /// Launch `kernel` on GPU and measure pure GPU-side execution time in
    /// nanoseconds using `cuEventRecord` + `cuEventElapsedTime` (never host
    /// wall-clock polling).
    pub fn launch_timed(
        &self,
        kernel: &LoadedKernel,
        plan: &LaunchPlan,
        args: &BindArgs,
        warmup: u32,
        iters: u32,
    ) -> Result<f64, ExecError> {
        if iters == 0 {
            return Err(ExecError::InvalidConfig("iters must be >= 1".into()));
        }
        if plan.grid.contains(&0) {
            return Ok(0.0);
        }
        if let Some(ref policy) = plan.l2_persist {
            self.apply_l2_persist(policy)?;
        }
        let start = CudaEvent::new(&self.ctx)?;
        let stop = CudaEvent::new(&self.ctx)?;

        // Hold `self.queue` across the warmup/timed enqueue burst and `stop.record`
        // so concurrent `launch_async` calls cannot interleave into the timed window
        // and only submissions up to `target_epoch` are retired once `stop` completes.
        let target_epoch = {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let epoch = queue.next_epoch();
            queue.retain_launch(epoch, kernel, args);

            for _ in 0..warmup {
                self.launch_on_stream_raw(kernel, plan, args)?;
            }
            self.stream.synchronize()?;

            start.record(&self.stream)?;
            for _ in 0..iters {
                self.launch_on_stream_raw(kernel, plan, args)?;
            }
            stop.record(&self.stream)?;
            epoch
        };
        stop.synchronize()?;
        self.retire_epoch(target_epoch);
        let total_ns = stop.elapsed_ns_since(&start)?;

        if plan.l2_persist.is_some() {
            let _ = self.reset_l2_persist();
        }
        Ok(total_ns / f64::from(iters))
    }

    /// Capture a multi-kernel `StepGraph` sequence into an executable CUDA Graph
    /// (`cuStreamBeginCapture_v2` -> launches -> `cuStreamEndCapture` ->
    /// `cuGraphInstantiateWithFlags`).
    pub fn capture_step_graph(
        &self,
        launches: &[(&LoadedKernel, &LaunchPlan, &BindArgs)],
    ) -> Result<CapturedStepGraph, ExecError> {
        if launches.is_empty() {
            return Err(ExecError::InvalidConfig(
                "cannot capture an empty StepGraph".into(),
            ));
        }
        self.ctx.make_current()?;
        let begin_capture = self
            .ctx
            .driver
            .cu_stream_begin_capture
            .ok_or_else(|| ExecError::DriverUnavailable("cuStreamBeginCapture_v2 unavailable".into()))?;
        let end_capture = self
            .ctx
            .driver
            .cu_stream_end_capture
            .ok_or_else(|| ExecError::DriverUnavailable("cuStreamEndCapture unavailable".into()))?;
        let instantiate = self
            .ctx
            .driver
            .cu_graph_instantiate_with_flags
            .ok_or_else(|| {
                ExecError::DriverUnavailable("cuGraphInstantiateWithFlags unavailable".into())
            })?;
        let graph_destroy = self
            .ctx
            .driver
            .cu_graph_destroy
            .ok_or_else(|| ExecError::DriverUnavailable("cuGraphDestroy unavailable".into()))?;

        self.ctx.driver.check(
            unsafe { begin_capture(self.stream.handle, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture_v2",
        )?;

        let mut launch_err = None;
        for &(kernel, plan, args) in launches {
            if let Err(e) = self.launch_on_stream_raw(kernel, plan, args) {
                launch_err = Some(e);
                break;
            }
        }

        let mut raw_graph: Handle = ptr::null_mut();
        let end_rc = unsafe { end_capture(self.stream.handle, &mut raw_graph) };
        if let Some(e) = launch_err {
            if !raw_graph.is_null() {
                let _ = unsafe { graph_destroy(raw_graph) };
            }
            return Err(e);
        }
        self.ctx.driver.check(end_rc, "cuStreamEndCapture")?;

        let mut raw_exec: Handle = ptr::null_mut();
        let inst_rc = unsafe { instantiate(&mut raw_exec, raw_graph, 0) };
        let _ = unsafe { graph_destroy(raw_graph) };
        self.ctx
            .driver
            .check(inst_rc, "cuGraphInstantiateWithFlags")?;

        let mut modules: Vec<Arc<CudaModule>> = Vec::with_capacity(launches.len());
        let mut allocations: Vec<RetainedAllocation> = Vec::new();
        for &(kernel, _, args) in launches {
            if !modules.iter().any(|m| Arc::ptr_eq(m, &kernel.module)) {
                modules.push(Arc::clone(&kernel.module));
            }
            for alloc in args.retained_allocations() {
                if !allocations.iter().any(|existing| Arc::ptr_eq(existing, &alloc)) {
                    allocations.push(alloc);
                }
            }
        }

        // SAFETY: `raw_exec` was just created by `cuGraphInstantiateWithFlags`
        // on `self.ctx` and ownership transfers exclusively to `CudaGraphExec`.
        let exec = unsafe { CudaGraphExec::from_raw(&self.ctx, raw_exec) };

        Ok(CapturedStepGraph {
            exec,
            kernel_count: launches.len(),
            _modules: modules,
            _allocations: allocations,
        })
    }

    /// Replay a captured CUDA Graph and measure GPU-side per-replay elapsed time
    /// in nanoseconds via `cuEventRecord` + `cuEventElapsedTime`.
    pub fn replay_graph_timed(
        &self,
        graph: &CapturedStepGraph,
        warmup: u32,
        iters: u32,
    ) -> Result<f64, ExecError> {
        if iters == 0 {
            return Err(ExecError::InvalidConfig("iters must be >= 1".into()));
        }
        let graph_launch = self
            .ctx
            .driver
            .cu_graph_launch
            .ok_or_else(|| ExecError::DriverUnavailable("cuGraphLaunch unavailable".into()))?;
        self.ctx.make_current()?;

        let start = CudaEvent::new(&self.ctx)?;
        let stop = CudaEvent::new(&self.ctx)?;

        for _ in 0..warmup {
            self.ctx.driver.check(
                unsafe { graph_launch(graph.exec.handle, self.stream.handle) },
                "cuGraphLaunch(warmup)",
            )?;
        }
        self.stream.synchronize()?;

        start.record(&self.stream)?;
        for _ in 0..iters {
            self.ctx.driver.check(
                unsafe { graph_launch(graph.exec.handle, self.stream.handle) },
                "cuGraphLaunch",
            )?;
        }
        stop.record(&self.stream)?;
        stop.synchronize()?;
        let total_ns = stop.elapsed_ns_since(&start)?;
        Ok(total_ns / f64::from(iters))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_queue_retires_only_fenced_epoch_prefix() {
        let mut queue = StreamQueue::default();

        let alloc_a = Arc::new(1u32);
        let alloc_b = Arc::new(2u32);
        let alloc_shared = Arc::new(3u32);

        let weak_a = Arc::downgrade(&alloc_a);
        let weak_b = Arc::downgrade(&alloc_b);
        let weak_shared = Arc::downgrade(&alloc_shared);

        let e1 = queue.next_epoch();
        queue.retain_allocation(e1, alloc_a as RetainedAllocation);
        queue.retain_allocation(e1, Arc::clone(&alloc_shared) as RetainedAllocation);

        // Concurrent submission at e2 re-uses `alloc_shared` and adds `alloc_b`.
        let e2 = queue.next_epoch();
        queue.retain_allocation(e2, alloc_b as RetainedAllocation);
        queue.retain_allocation(e2, alloc_shared as RetainedAllocation);

        // Fence at e1 completes: ONLY `alloc_a` is retired; `alloc_b` and
        // re-retained `alloc_shared` stay alive for e2.
        let retired_1 = queue.retire_up_to(e1);
        assert_eq!(retired_1.len(), 1);
        drop(retired_1);
        assert!(weak_a.upgrade().is_none(), "epoch-1-only alloc must retire");
        assert!(weak_b.upgrade().is_some(), "epoch-2 alloc must stay retained");
        assert!(
            weak_shared.upgrade().is_some(),
            "alloc re-retained at epoch 2 must not retire at epoch 1"
        );

        // Fence at e2 completes: remaining allocations retire cleanly.
        let retired_2 = queue.retire_up_to(e2);
        assert_eq!(retired_2.len(), 2);
        drop(retired_2);
        assert!(weak_b.upgrade().is_none());
        assert!(weak_shared.upgrade().is_none());
        assert!(queue.in_flight.is_empty());
    }

    #[test]
    fn stream_queue_quarantine_keeps_allocations_alive_on_sync_failure() {
        let mut queue = StreamQueue::default();
        let alloc = Arc::new(42u32);
        let weak = Arc::downgrade(&alloc);

        let e1 = queue.next_epoch();
        queue.retain_allocation(e1, alloc as RetainedAllocation);

        queue.quarantine_all();
        assert!(queue.in_flight.is_empty());
        assert!(
            weak.upgrade().is_some(),
            "quarantined allocation must remain alive rather than running Drop"
        );
    }
}
