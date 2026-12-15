//! Formation and execution of explicitly authored CUDA C++ native
//! implementations: NVRTC to CUBIN for the opened device, launched on the
//! device's stream. It does not construct compiler kernels or plans.

use crate::buffer::Buffer;
use crate::driver::{self, DriverError, Event, Handle, JitError, Module};
use crate::executor::{Device, PooledEvent};
use crate::nvrtc::NvrtcError;
use crate::peer::{BatchOpKind, PeerFunction};
use seismic_native_target::direct_launch::{DirectLaunchRequest, LaunchGrid, ValidatedLaunch};
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::graph_cost::GraphCensus;
use seismic_native_target::{NativeCompilationError, ProgramStatistic, StatisticValue};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

// cuFuncGetAttribute / cuFuncSetAttribute keys.
const MAX_THREADS_PER_BLOCK: i32 = 0;
const SHARED_SIZE_BYTES: i32 = 1;
const LOCAL_SIZE_BYTES: i32 = 3;
const NUM_REGS: i32 = 4;
const MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

/// The kernel functions of one CUDA program, loaded on one device.
pub struct DirectModule {
    /// Keeps the functions' module loaded.
    module: Arc<Module>,
    functions: Vec<DirectFunction>,
    /// The bytes of the CUBIN the module was loaded from.
    image_bytes: u64,
    /// How a replayed launch of this module depends on the launch before
    /// it: programmatic when the source declares
    /// `SEISMIC_PROGRAMMATIC_DEPENDENCY` (every kernel waits for its
    /// predecessor itself) and the driver supports typed edges.
    edge: driver::Edge,
}

/// The global a source defines through `SEISMIC_PROGRAMMATIC_DEPENDENCY`.
const PROGRAMMATIC_DECLARATION: &str = "seismic_programmatic_dependency";

/// Immutable attributes of one loaded function. The dynamic shared request
/// belongs to each invocation, separately from this static allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionResources {
    pub registers_per_thread: u32,
    pub local_bytes_per_thread: u64,
    pub max_threads_per_block: u64,
    pub static_shared_bytes: u64,
}

struct DirectFunction {
    raw: Handle,
    resources: FunctionResources,
    /// What the driver reports the function uses: its registers, local
    /// (spill and stack) and static shared bytes, and the block size those
    /// admit.
    statistics: Vec<ProgramStatistic>,
    /// Largest dynamic shared size currently admitted by the function
    /// attribute; raised on demand.
    dynamic_shared_limit: AtomicU64,
    /// Serializes slow-path raises of `dynamic_shared_limit` so concurrent
    /// callers never downgrade the driver attribute.
    dynamic_shared_raise: Mutex<()>,
}

// Loaded functions are immutable driver objects owned by `module`.
unsafe impl Send for DirectModule {}
unsafe impl Sync for DirectModule {}

pub(crate) fn formation_error(error: NvrtcError) -> NativeCompilationError {
    match error {
        NvrtcError::Unavailable(reason) => NativeCompilationError::ToolchainUnavailable(reason),
        NvrtcError::UnsupportedArchitecture {
            architecture,
            supported,
        } => NativeCompilationError::UnsupportedArchitecture {
            architecture: format!("sm_{architecture}"),
            supported: supported
                .into_iter()
                .map(|architecture| format!("sm_{architecture}"))
                .collect(),
        },
        NvrtcError::Compilation { log } => NativeCompilationError::ToolchainFailure(log),
        call @ NvrtcError::Call { .. } => {
            NativeCompilationError::ToolchainFailure(call.to_string())
        }
    }
}

fn jit_error(error: JitError) -> NativeCompilationError {
    NativeCompilationError::ToolchainFailure(jit_report(error))
}

/// What a JIT failure reports: the driver's error and its log.
pub(crate) fn jit_report(error: JitError) -> String {
    match error {
        JitError::Toolchain { error, log } => format!("{error}\n{log}"),
        JitError::Driver(error) => error.to_string(),
        JitError::MalformedImage(message) => message,
    }
}

fn driver_failure(error: DriverError) -> NativeCompilationError {
    NativeCompilationError::ToolchainFailure(error.to_string())
}

fn submission(error: DriverError) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else {
        ExecutionError::SubmissionFailed(error.to_string())
    }
}

impl DirectModule {
    /// Whether a replayed launch of this module may start once the launch
    /// before it has triggered, not completed (programmatic dependent
    /// launch): how a graph node of it depends on the one before.
    pub fn programmatic(&self) -> bool {
        self.edge == driver::Edge::Programmatic
    }

    /// Load a CUBIN image and each named kernel of it, in order.
    pub(crate) fn load(
        device: &Device,
        image: &[u8],
        kernels: &[&str],
    ) -> Result<Self, NativeCompilationError> {
        let context = device.context();
        if kernels.is_empty() {
            return Err(NativeCompilationError::MalformedToolchainOutput(
                "native module has no kernels".into(),
            ));
        }
        let (module, raw_functions) = driver::load_module(context, image, kernels).map_err(jit_error)?;
        let mut functions = Vec::with_capacity(raw_functions.len());
        for raw in raw_functions {
            let attribute = |key| {
                driver::function_attribute(context, raw, key)
                    .map_err(driver_failure)
                    .map(|value| {
                        u64::try_from(value).expect("the driver reports a non-negative function attribute")
                    })
            };
            let resources = FunctionResources {
                registers_per_thread: u32::try_from(attribute(NUM_REGS)?)
                    .expect("the driver returns a non-negative signed int"),
                local_bytes_per_thread: attribute(LOCAL_SIZE_BYTES)?,
                max_threads_per_block: attribute(MAX_THREADS_PER_BLOCK)?,
                static_shared_bytes: attribute(SHARED_SIZE_BYTES)?,
            };
            let statistic = |name: &str, description: &str, value| ProgramStatistic {
                name: name.into(),
                description: description.into(),
                value: StatisticValue::Uint(value),
            };
            let statistics = vec![
                statistic("registers", "CU_FUNC_ATTRIBUTE_NUM_REGS: registers of one thread", u64::from(resources.registers_per_thread)),
                statistic(
                    "local bytes",
                    "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: local memory of one thread (spills and stack)",
                    resources.local_bytes_per_thread,
                ),
                statistic("static shared bytes", "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: static shared memory of one block", resources.static_shared_bytes),
                statistic(
                    "max threads per block",
                    "CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: the most threads a block may have, given its registers",
                    resources.max_threads_per_block,
                ),
            ];
            functions.push(DirectFunction {
                raw,
                resources,
                statistics,
                dynamic_shared_limit: AtomicU64::new(attribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)?),
                dynamic_shared_raise: Mutex::new(()),
            });
        }
        let edge = if device.compute_capability().major >= 9
            && context.driver.graph_add_dependencies.is_some()
            && driver::module_defines(&module, PROGRAMMATIC_DECLARATION).map_err(driver_failure)?
        {
            driver::Edge::Programmatic
        } else {
            driver::Edge::Complete
        };
        Ok(Self {
            module: Arc::new(module),
            functions,
            image_bytes: u64::try_from(image.len()).expect("a CUBIN's size fits u64"),
            edge,
        })
    }

    /// The context the module is loaded in.
    pub(crate) fn context(&self) -> &Arc<driver::Context> {
        &self.module.context
    }

    /// The driver's handle of kernel `function`.
    pub(crate) fn function(&self, function: usize) -> Handle {
        self.functions[function].raw
    }

    /// The bytes of the CUBIN the module was loaded from.
    pub fn image_bytes(&self) -> u64 {
        self.image_bytes
    }

    pub fn resources(&self, function: usize) -> FunctionResources {
        self.functions[function].resources
    }

    pub fn max_threads_per_block(&self, function: usize) -> u64 {
        self.resources(function).max_threads_per_block
    }

    pub fn static_shared_bytes(&self, function: usize) -> u64 {
        self.resources(function).static_shared_bytes
    }

    /// What the driver reports `function` uses.
    pub fn statistics(&self, function: usize) -> &[ProgramStatistic] {
        &self.functions[function].statistics
    }

    /// The blocks of `function` one multiprocessor holds at once with
    /// `threads` threads and `shared_bytes` dynamic shared bytes each.
    pub fn active_blocks(
        &self,
        device: &Device,
        function: usize,
        threads: u64,
        shared_bytes: u64,
    ) -> Result<u64, ExecutionError> {
        let function = &self.functions[function];
        function.admit_shared(device, shared_bytes)?;
        let threads = u32::try_from(threads).map_err(|_| {
            ExecutionError::SubmissionFailed("native block size exceeds driver ABI".into())
        })?;
        driver::occupancy_max_active_blocks(device.context(), function.raw, threads, shared_bytes)
            .map(u64::from)
            .map_err(submission)
    }
}

impl DirectFunction {
    /// Raises the function's dynamic shared-memory limit to `bytes` when it
    /// is lower.
    fn admit_shared(&self, device: &Device, bytes: u64) -> Result<(), ExecutionError> {
        if bytes <= self.dynamic_shared_limit.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self
            .dynamic_shared_raise
            .lock()
            .expect("dynamic shared limit lock is never poisoned");
        if bytes <= self.dynamic_shared_limit.load(Ordering::Acquire) {
            return Ok(());
        }
        let value = i32::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("dynamic shared size exceeds driver ABI".into())
        })?;
        driver::set_function_attribute(device.context(), self.raw, MAX_DYNAMIC_SHARED_SIZE_BYTES, value)
            .map_err(submission)?;
        self.dynamic_shared_limit.fetch_max(bytes, Ordering::AcqRel);
        Ok(())
    }
}


/// One direct launch as issued.
pub struct DirectLaunch<'a> {
    pub module: &'a DirectModule,
    pub function: usize,
    /// Buffer arguments in ABI order, as `(buffer, byte offset)`.
    pub buffers: &'a [(&'a Buffer, u64)],
    /// The argument words, passed by value as one struct parameter.
    pub words: &'a [u8],
    /// Scalar-result slots, passed after the words; a null pointer for an
    /// entry without scalar results.
    pub scalar_results: Option<(&'a Buffer, u64)>,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub shared_bytes: u64,
}

impl DirectLaunch<'_> {
    /// Whether the launch does no device work: an empty grid or block.
    pub fn is_empty(&self) -> bool {
        self.grid.contains(&0) || self.block.contains(&0)
    }
}

static NEXT_HOST_WORD_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_STAMPS_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_DAG_BUILDER_ID: AtomicU64 = AtomicU64::new(1);

/// Opaque token identifying a node previously added to a
/// [`DirectGraphBuilder`] for wiring explicit CUDA graph DAG dependencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DagToken {
    builder_id: u64,
    id: driver::DagNodeId,
}

/// Quarantine for CUDA `GraphExec` executables and loaded module owners whose
/// submission ended without a completion fence or synchronization, ensuring
/// `cuGraphExecDestroy` and `cuModuleUnload` never tear down resources still
/// in flight on the GPU.
static QUARANTINED_OWNERS: Mutex<Vec<Arc<dyn std::any::Any + Send + Sync>>> =
    Mutex::new(Vec::new());

pub(crate) fn quarantine_owners(
    owners: impl IntoIterator<Item = Arc<dyn std::any::Any + Send + Sync>>,
) {
    let mut iter = owners.into_iter().peekable();
    if iter.peek().is_none() {
        return;
    }
    let mut q = QUARANTINED_OWNERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    q.extend(iter);
}

fn quarantine_execs(execs: Vec<Arc<GraphExecOwner>>) {
    quarantine_owners(
        execs
            .into_iter()
            .map(|exec| exec as Arc<dyn std::any::Any + Send + Sync>),
    );
}

/// A non-empty launch checked against its function and in driver form.
#[derive(Clone, PartialEq, Eq)]
struct FormedLaunch {
    function: Handle,
    grid: [u32; 3],
    block: [u32; 3],
    shared_bytes: u32,
    /// Monotonic allocation identities of `buffers` in ABI order, preventing
    /// ABA address reuse from skipping `cuGraphExecKernelNodeSetParams`.
    buffer_ids: Vec<u64>,
    /// Buffer addresses in ABI order.
    buffers: Vec<u64>,
    /// Monotonic allocation identity of `scalar_results`, or 0 when absent.
    scalar_result_id: u64,
    /// Scalar-result address, or 0 for an entry without scalar results.
    scalar_results: u64,
    words: Vec<u8>,
    edge: driver::Edge,
}

// A formed launch's function is a loaded, immutable driver object
// (`DirectModule`), the rest plain values.
unsafe impl Send for FormedLaunch {}
unsafe impl Sync for FormedLaunch {}

impl FormedLaunch {
    /// The launch as a node's parameters. Raises the function's dynamic
    /// shared-memory limit when the launch needs more. A launch that does
    /// not run (`enabled` false) may do no device work: an empty axis of its
    /// grid is formed as one block, which the driver requires of any node.
    fn form(device: &Device, launch: &DirectLaunch<'_>, enabled: bool) -> Result<Self, ExecutionError> {
        let function = &launch.module.functions[launch.function];
        let grid = match enabled {
            true => launch.grid,
            false => launch.grid.map(|blocks| blocks.max(1)),
        };
        let block = match enabled {
            true => launch.block,
            false => launch.block.map(|threads| threads.max(1)),
        };
        // The prefix declares at least one word, so an entry without words
        // still passes one zeroed word.
        let words_bytes = if launch.words.is_empty() {
            8u64
        } else {
            launch.words.len() as u64
        };
        let param_bytes = (launch.buffers.len() as u64)
            .checked_add(1)
            .and_then(|pointers| pointers.checked_mul(8))
            .and_then(|pointer_bytes| pointer_bytes.checked_add(words_bytes))
            .ok_or_else(|| {
                ExecutionError::SubmissionFailed("native launch parameter size overflowed".into())
            })?;
        let ValidatedLaunch::Active {
            grid: Some(grid),
            group: Some(block),
        } = device
            .launch_contract(function.resources.max_threads_per_block)
            .validate(&DirectLaunchRequest {
                buffer_slots: 0,
                grid: LaunchGrid::Direct(grid),
                group: Some(block),
                static_shared_bytes: function.resources.static_shared_bytes,
                dynamic_shared_bytes: launch.shared_bytes,
                param_bytes,
            })?
        else {
            return Err(ExecutionError::SubmissionFailed(
                "native launch has an empty grid or block".into(),
            ));
        };
        function.admit_shared(device, launch.shared_bytes)?;
        let buffer_ids = launch
            .buffers
            .iter()
            .map(|(buffer, _)| buffer.identity())
            .collect();
        let buffers = launch
            .buffers
            .iter()
            .map(|(buffer, offset)| buffer.pointer() + offset)
            .collect();
        let scalar_result_id = launch
            .scalar_results
            .map_or(0, |(buffer, _)| buffer.identity());
        let scalar_results = launch
            .scalar_results
            .map_or(0, |(buffer, offset)| buffer.pointer() + offset);
        let words = if launch.words.is_empty() {
            vec![0; 8]
        } else {
            launch.words.to_vec()
        };
        let shared_bytes = u32::try_from(launch.shared_bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("native launch geometry exceeds driver ABI".into())
        })?;
        Ok(Self {
            function: function.raw,
            grid,
            block,
            shared_bytes,
            buffer_ids,
            buffers,
            scalar_result_id,
            scalar_results,
            words,
            edge: launch.module.edge,
        })
    }

    /// Zero-allocation exact equality check between an already-formed launch
    /// and a candidate enabled [`DirectLaunch`]. Returns `true` iff
    /// `FormedLaunch::form(device, launch, true)` would succeed and produce a
    /// value equal to `self` on every field.
    fn matches_launch(&self, launch: &DirectLaunch<'_>) -> bool {
        const EMPTY_WORDS: [u8; 8] = [0; 8];
        let function = &launch.module.functions[launch.function];
        if self.function != function.raw
            || self.edge != launch.module.edge
            || self.grid.map(u64::from) != launch.grid
            || self.block.map(u64::from) != launch.block
            || u64::from(self.shared_bytes) != launch.shared_bytes
        {
            return false;
        }
        let (scalar_result_id, scalar_results) = launch
            .scalar_results
            .map_or((0, 0), |(buffer, offset)| (buffer.identity(), buffer.pointer() + offset));
        if self.scalar_result_id != scalar_result_id || self.scalar_results != scalar_results {
            return false;
        }
        let expected_words = if launch.words.is_empty() {
            &EMPTY_WORDS[..]
        } else {
            launch.words
        };
        if self.words.as_slice() != expected_words {
            return false;
        }
        if self.buffers.len() != launch.buffers.len() || self.buffer_ids.len() != launch.buffers.len() {
            return false;
        }
        self.buffer_ids
            .iter()
            .zip(&self.buffers)
            .zip(launch.buffers)
            .all(|((&id, &ptr), &(buffer, offset))| {
                id == buffer.identity() && ptr == buffer.pointer() + offset
            })
    }

    /// The launch as a graph's kernel node, its arguments `parameters`
    /// ([`Self::parameters`]).
    fn node(&self, parameters: &mut [*mut c_void]) -> driver::KernelNodeParams {
        driver::KernelNodeParams {
            function: self.function,
            grid: self.grid,
            block: self.block,
            shared_bytes: self.shared_bytes,
            parameters: parameters.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kernel: std::ptr::null_mut(),
            context: std::ptr::null_mut(),
        }
    }

    /// The kernel parameter array, pointing into `self`: buffers, the words
    /// struct (by value) and the scalar-result address.
    fn parameters(&mut self) -> Vec<*mut c_void> {
        let mut parameters: Vec<*mut c_void> = Vec::with_capacity(self.buffers.len() + 2);
        parameters.extend(
            self.buffers
                .iter_mut()
                .map(|pointer| (pointer as *mut u64).cast::<c_void>()),
        );
        parameters.push(self.words.as_mut_ptr().cast());
        parameters.push((&mut self.scalar_results as *mut u64).cast());
        parameters
    }
}

/// One kernel node of a [`DirectGraph`]: its safe initial placeholder launch
/// recorded at instantiation, its launch as currently bound, and whether it
/// runs. Disabling a node restores `placeholder` into the executable so a
/// retired dynamic allocation never remains referenced inside `CUgraphExec`.
struct GraphNode {
    placeholder: FormedLaunch,
    placeholder_module: Arc<Module>,
    launch: FormedLaunch,
    module: Arc<Module>,
    enabled: bool,
}

/// The marks of a [`DirectGraph`] that has at least one mark node: the event
/// they record at rest, and any sampled run's events currently bound to them.
struct GraphMarks {
    /// What its marks record at rest.
    rest: Arc<Event>,
    /// The events a sampled run set on its marks, in order; empty where they
    /// record `rest` ([`DirectGraph::sample`]).
    sampled: Vec<Arc<Event>>,
}

impl GraphMarks {
    fn new(rest: Arc<Event>) -> Self {
        Self {
            rest,
            sampled: Vec::new(),
        }
    }
}

/// An external CUDA operation embedded directly inside a [`DirectGraph`] (or
/// issued on a [`DirectBatch`] stream in the direct fallback path), used to
/// inline cross-device collective barriers, staging copies, reductions, and
/// device-side readout into a single whole-step graph.
///
/// Construction is `unsafe` because the caller must uphold valid device/mapped
/// addresses, exact kernel ABI parameter layout, and backing/module lifetimes
/// outliving GPU completion.
#[derive(Clone)]
pub struct DirectExternalOp {
    inner: DirectExternalOpInner,
}

#[derive(Clone)]
enum DirectExternalOpInner {
    /// A batched stream memory operation node (`cuGraphAddBatchMemOpNode` /
    /// `cuStreamBatchMemOp_v2`).
    BatchMemOp(Vec<(BatchOpKind, u64, u32)>),
    /// An external PTX/CUDA kernel launch (`cuGraphAddKernelNode_v2` /
    /// `cuLaunchKernel`), with packed argument bytes, per-parameter byte
    /// offsets into `param_bytes`, and an owning handle (e.g. `Arc<PeerModule>`)
    /// keeping the kernel's backing module alive.
    Kernel {
        function: PeerFunction,
        _owner: Arc<dyn std::any::Any + Send + Sync>,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        param_bytes: Vec<u8>,
        param_offsets: Vec<usize>,
        host_gated: bool,
    },
    /// A Copy-Engine device-to-host memcpy node (`cuGraphAddMemcpyNode` /
    /// `cuMemcpyDtoHAsync_v2`).
    MemcpyDtoH {
        dst_host: usize,
        src_dev: u64,
        bytes: usize,
    },
    /// A Copy-Engine host-to-device memcpy node (`cuGraphAddMemcpyNode` /
    /// `cuMemcpyHtoDAsync_v2`).
    MemcpyHtoD {
        dst_dev: u64,
        src_host: usize,
        bytes: usize,
    },
}

impl std::fmt::Debug for DirectExternalOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                f.debug_tuple("DirectExternalOp::BatchMemOp").field(ops).finish()
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => f
                .debug_struct("DirectExternalOp::Kernel")
                .field("function", function)
                .field("grid", grid)
                .field("block", block)
                .field("shared_bytes", shared_bytes)
                .field("param_bytes_len", &param_bytes.len())
                .field("param_offsets", param_offsets)
                .finish(),
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => f
                .debug_struct("DirectExternalOp::MemcpyDtoH")
                .field("dst_host", dst_host)
                .field("src_dev", src_dev)
                .field("bytes", bytes)
                .finish(),
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => f
                .debug_struct("DirectExternalOp::MemcpyHtoD")
                .field("dst_dev", dst_dev)
                .field("src_host", src_host)
                .field("bytes", bytes)
                .finish(),
        }
    }
}

impl PartialEq for DirectExternalOp {
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (DirectExternalOpInner::BatchMemOp(a), DirectExternalOpInner::BatchMemOp(b)) => a == b,
            (
                DirectExternalOpInner::Kernel {
                    function: fa,
                    grid: ga,
                    block: ba,
                    shared_bytes: sa,
                    param_bytes: pba,
                    param_offsets: poa,
                    ..
                },
                DirectExternalOpInner::Kernel {
                    function: fb,
                    grid: gb,
                    block: bb,
                    shared_bytes: sb,
                    param_bytes: pbb,
                    param_offsets: pob,
                    ..
                },
            ) => fa == fb && ga == gb && ba == bb && sa == sb && pba == pbb && poa == pob,
            (
                DirectExternalOpInner::MemcpyDtoH {
                    dst_host: da,
                    src_dev: sa,
                    bytes: ba,
                },
                DirectExternalOpInner::MemcpyDtoH {
                    dst_host: db,
                    src_dev: sb,
                    bytes: bb,
                },
            ) => da == db && sa == sb && ba == bb,
            (
                DirectExternalOpInner::MemcpyHtoD {
                    dst_dev: da,
                    src_host: sa,
                    bytes: ba,
                },
                DirectExternalOpInner::MemcpyHtoD {
                    dst_dev: db,
                    src_host: sb,
                    bytes: bb,
                },
            ) => da == db && sa == sb && ba == bb,
            _ => false,
        }
    }
}

impl Eq for DirectExternalOp {}

impl DirectExternalOp {
    /// Construct a batched stream memory operation (`cuGraphAddBatchMemOpNode`
    /// / `cuStreamBatchMemOp_v2`).
    ///
    /// # Safety
    /// Every `(kind, addr, val)` must name a valid, 4-byte-aligned
    /// device-mapped or device memory address belonging to the target CUDA
    /// context whose backing allocation outlives GPU completion of any graph
    /// or batch executing this op.
    pub unsafe fn batch_mem_op(ops: Vec<(BatchOpKind, u64, u32)>) -> Self {
        Self {
            inner: DirectExternalOpInner::BatchMemOp(ops),
        }
    }

    /// Construct an external PTX/CUDA kernel launch (`cuGraphAddKernelNode_v2`
    /// / `cuLaunchKernel`).
    ///
    /// # Safety
    /// - `function` must be a valid `CUfunction` loaded in the target CUDA
    ///   context, and `owner` (typically `Arc<PeerModule>`) must keep its
    ///   backing `CUmodule` alive for as long as `owner` is held.
    /// - `param_bytes` and `param_offsets` must match the exact parameter
    ///   count, alignment, and byte widths expected by `function`'s PTX ABI,
    ///   with every pointer parameter naming valid device/mapped memory that
    ///   outlives GPU completion.
    /// - `grid`, `block`, and `shared_bytes` must be valid launch dimensions
    ///   for `function` on the target device.
    pub unsafe fn kernel(
        function: PeerFunction,
        owner: Arc<dyn std::any::Any + Send + Sync>,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        param_bytes: Vec<u8>,
        param_offsets: Vec<usize>,
    ) -> Self {
        Self {
            inner: DirectExternalOpInner::Kernel {
                function,
                _owner: owner,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                host_gated: false,
            },
        }
    }

    /// Construct a host-gated external CUDA kernel op (e.g. a device-side
    /// `start_gate` spin-wait kernel that parks the stream until the host
    /// signals), preserving [`DirectGraph::is_host_gated`] and `MemoryGate`
    /// exclusion provenance.
    ///
    /// # Safety
    /// Same safety contract as [`Self::kernel`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn host_gated_kernel(
        function: PeerFunction,
        owner: Arc<dyn std::any::Any + Send + Sync>,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        param_bytes: Vec<u8>,
        param_offsets: Vec<usize>,
    ) -> Self {
        Self {
            inner: DirectExternalOpInner::Kernel {
                function,
                _owner: owner,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                host_gated: true,
            },
        }
    }

    /// Construct a device-to-host memcpy operation (`cuGraphAddMemcpyNode` /
    /// `cuMemcpyDtoHAsync_v2`).
    ///
    /// # Safety
    /// `dst_host` must point to at least `bytes` writable bytes of pinned host
    /// memory and `src_dev` must point to at least `bytes` readable device
    /// bytes; both allocations must outlive GPU completion of any graph or
    /// batch executing this op (`bytes > 0` for graph nodes).
    pub unsafe fn memcpy_dtoh(dst_host: *mut u8, src_dev: u64, bytes: usize) -> Self {
        Self {
            inner: DirectExternalOpInner::MemcpyDtoH {
                dst_host: dst_host as usize,
                src_dev,
                bytes,
            },
        }
    }

    /// Construct a host-to-device memcpy operation (`cuGraphAddMemcpyNode` /
    /// `cuMemcpyHtoDAsync_v2`).
    ///
    /// # Safety
    /// `dst_dev` must point to at least `bytes` writable device bytes and
    /// `src_host` must point to at least `bytes` readable bytes of pinned host
    /// memory; both allocations must outlive GPU completion of any graph or
    /// batch executing this op (`bytes > 0` for graph nodes).
    pub unsafe fn memcpy_htod(dst_dev: u64, src_host: *const u8, bytes: usize) -> Self {
        Self {
            inner: DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host: src_host as usize,
                bytes,
            },
        }
    }

    /// True iff this external op parks the compute stream waiting on a host or
    /// cross-rank signal (`BatchMemOp` wait or host-gated spin kernel).
    pub fn is_host_gated(&self) -> bool {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => ops.iter().any(|&(kind, _, _)| kind.is_wait()),
            DirectExternalOpInner::Kernel { host_gated, .. } => *host_gated,
            DirectExternalOpInner::MemcpyDtoH { .. } | DirectExternalOpInner::MemcpyHtoD { .. } => {
                false
            }
        }
    }

    /// Access the embedded stream memory operations if this op is a `BatchMemOp`.
    pub fn as_batch_mem_ops(&self) -> Option<&[(BatchOpKind, u64, u32)]> {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => Some(ops.as_slice()),
            _ => None,
        }
    }

    /// Issue this external op directly onto a [`crate::peer::PeerStream`]
    /// belonging to `ctx` (useful for standalone collective verification).
    ///
    /// # Safety
    /// - `ctx` and `stream` must belong to the same CUDA context for which this
    ///   [`DirectExternalOp`] was constructed.
    /// - Every device or device-mapped address referenced by this op must
    ///   remain valid and allocated until `stream` completes execution.
    pub unsafe fn launch_on_peer_stream(
        &self,
        ctx: &crate::peer::PeerContext,
        stream: &crate::peer::PeerStream,
    ) -> Result<(), crate::peer::DriverError> {
        stream.submit(self.is_host_gated(), |mut guard| match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                stream.enqueue_memory_ops(ops, |kind| {
                    if kind.is_wait() {
                        guard.as_mut().expect("wait permit").issued();
                    }
                })
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                let mut params: Vec<*mut c_void> = param_offsets
                    .iter()
                    .map(|&off| unsafe { param_bytes.as_ptr().add(off) as *mut c_void })
                    .collect();
                // SAFETY: `DirectExternalOp::kernel` caller upheld ABI, module
                // ownership, and buffer lifetimes.
                unsafe {
                    ctx.launch_kernel(
                        function,
                        *grid,
                        *block,
                        *shared_bytes,
                        stream,
                        &mut params,
                    )
                }
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => unsafe { ctx.memcpy_dtoh_async(*dst_host as *mut u8, *src_dev, *bytes, stream) },
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => unsafe { ctx.memcpy_htod_async(*dst_dev, *src_host as *const u8, *bytes, stream) },
        })
    }

    /// Append this external op as a node to a [`crate::peer::PeerGraph`].
    ///
    /// # Safety
    /// Same requirements as [`Self::launch_on_peer_stream`]; every address
    /// referenced by this op must outlive all replays of the instantiated graph.
    pub unsafe fn add_to_peer_graph(
        &self,
        graph: &mut crate::peer::PeerGraph,
    ) -> Result<(), crate::peer::DriverError> {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                if !ops.is_empty() {
                    graph.add_batch_mem_op_node(ops)?;
                }
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                let mut params: Vec<*mut c_void> = param_offsets
                    .iter()
                    .map(|&off| unsafe { param_bytes.as_ptr().add(off) as *mut c_void })
                    .collect();
                unsafe {
                    graph.add_kernel_node(function, *grid, *block, *shared_bytes, &mut params)?;
                }
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                if *bytes > 0 {
                    unsafe {
                        graph.add_memcpy_dtoh_node(*dst_host as *mut u8, *src_dev, *bytes)?;
                    }
                }
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                if *bytes > 0 {
                    unsafe {
                        graph.add_memcpy_htod_node(*dst_dev, *src_host as *const u8, *bytes)?;
                    }
                }
            }
        }
        graph.host_gated |= self.is_host_gated();
        Ok(())
    }

    /// Structural tag `(kind_tag, subcount)` included in a graph's layout key
    /// so graphs with different external-op structures never collide.
    /// Structural key for `Replays` graph-caching: `(kind_tag, subcount, fn_identity)`.
    ///
    /// For `Kernel` nodes, `fn_identity` carries the exact `CUfunction` handle so
    /// two submissions with different kernels (even with the same parameter count)
    /// NEVER share a `CUgraphExec` or mutate `CUfunction` in place via
    /// `cuGraphExecKernelNodeSetParams`.
    pub fn structure_key(&self) -> (u64, u64, u64) {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => (1, ops.len() as u64, 0),
            DirectExternalOpInner::Kernel {
                function,
                param_offsets,
                ..
            } => (2, param_offsets.len() as u64, function.raw() as usize as u64),
            DirectExternalOpInner::MemcpyDtoH { .. } => (3, 1, 0),
            DirectExternalOpInner::MemcpyHtoD { .. } => (4, 1, 0),
        }
    }

    /// Append exact parameter binding words to `into` for `Replays` exact-match
    /// caching (so steady-state decode with fixed addresses does zero updates).
    pub fn encode_binding_words(&self, into: &mut Vec<u64>) {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                into.push(1);
                into.push(ops.len() as u64);
                for &(kind, addr, val) in ops {
                    into.push(kind.tag());
                    into.push(addr);
                    into.push(u64::from(val));
                }
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                into.push(2);
                into.push(function.raw() as usize as u64);
                into.push((u64::from(grid[0]) << 32) | u64::from(grid[1]));
                into.push((u64::from(grid[2]) << 32) | u64::from(block[0]));
                into.push((u64::from(block[1]) << 32) | u64::from(block[2]));
                into.push((u64::from(*shared_bytes) << 32) | (param_bytes.len() as u64));
                for &off in param_offsets {
                    into.push(off as u64);
                }
                for chunk in param_bytes.chunks(8) {
                    let mut word = [0u8; 8];
                    word[..chunk.len()].copy_from_slice(chunk);
                    into.push(u64::from_le_bytes(word));
                }
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                into.push(3);
                into.push(*dst_host as u64);
                into.push(*src_dev);
                into.push(*bytes as u64);
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                into.push(4);
                into.push(*dst_dev);
                into.push(*src_host as u64);
                into.push(*bytes as u64);
            }
        }
    }

    fn with_kernel_params<R>(
        function: PeerFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        param_bytes: &[u8],
        param_offsets: &[usize],
        f: impl FnOnce(&driver::KernelNodeParams) -> Result<R, driver::DriverError>,
    ) -> Result<Result<R, driver::DriverError>, ExecutionError> {
        let mut params = Self::kernel_param_ptrs(param_bytes, param_offsets)?;
        let node_params = driver::KernelNodeParams {
            function: function.raw(),
            grid,
            block,
            shared_bytes,
            parameters: params.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kernel: std::ptr::null_mut(),
            context: std::ptr::null_mut(),
        };
        Ok(f(&node_params))
    }

    fn kernel_param_ptrs(param_bytes: &[u8], param_offsets: &[usize]) -> Result<Vec<*mut c_void>, ExecutionError> {
        let base = param_bytes.as_ptr() as *mut u8;
        let mut ptrs = Vec::with_capacity(param_offsets.len());
        for &off in param_offsets {
            if off >= param_bytes.len() {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "external kernel param offset {off} out of bounds for {} bytes",
                    param_bytes.len()
                )));
            }
            // SAFETY: `off < param_bytes.len()`; driver only reads the pointed bytes.
            ptrs.push(unsafe { base.add(off).cast::<c_void>() });
        }
        Ok(ptrs)
    }
}

/// Leading host-to-device upload-mirror memcpy node of a [`DirectGraph`].
#[derive(PartialEq, Eq)]
struct UploadNode {
    /// Permanent valid 4-byte placeholder `(dst_device, src_host)` used when
    /// disabling the node so it never retains a freed endpoint.
    placeholder_dst: u64,
    placeholder_src: usize,
    dst_id: u64,
    dst_device: u64,
    src_id: u64,
    src_host: usize,
    bytes: usize,
    enabled: bool,
}

/// Forms a [`DirectGraph`]: the launches of one submission, each after the
/// earlier ones it depends on.
pub struct DirectGraphBuilder {
    builder_id: u64,
    device: Device,
    graph: driver::Graph,
    /// Host-to-device upload-mirror memcpy nodes, in order of addition.
    uploads: Vec<UploadNode>,
    /// Each kernel node as formed, in order of addition.
    nodes: Vec<GraphNode>,
    /// What its marks record until a sampled run sets its own
    /// ([`DirectGraph::sample`]), where it has any.
    rest: Option<Arc<Event>>,
    /// Each word-operation node as bound now, in order of addition.
    words: Vec<WordNode>,
    /// Each external op node as bound now, in order of addition.
    external_ops: Vec<DirectExternalOp>,
    /// Owning handles (e.g. `Arc<PeerModule>`) for external kernel nodes added
    /// via either `external_op` or `push_kernel_deps`, transferred into
    /// `GraphExecOwner` so loaded modules outlive replays and quarantine.
    retained_owners: Vec<Arc<dyn std::any::Any + Send + Sync>>,
    /// Whether this graph waits on a host signal — either via a stream memory
    /// wait (`WordKind::Wait` / `BatchMemOp(WAIT_VALUE_32)`) or via an
    /// in-kernel spinning park (`TimelineNode::Park`).
    host_gated: bool,
    /// The launches added so far ([`DirectGraph::census`]).
    launches: GraphCensus,
}

/// Direction of a dynamic timeline word node inside a [`DirectGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DirectTimelineAction {
    /// Device waits (`WAIT_VALUE_32` GEQ) until the host-signaled word reaches `value`.
    Wait,
    /// Device writes (`WRITE_VALUE_32`) `value` to the host-visible word upon completion.
    Signal,
}

impl DirectTimelineAction {
    fn operation(self) -> driver::WordOperation {
        match self {
            Self::Wait => driver::WordOperation::Wait,
            Self::Signal => driver::WordOperation::Write,
        }
    }
}

/// Structural identity and direction of one dynamic timeline word node recorded
/// in a [`DirectGraph`], in exact graph order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DirectTimelineSlot {
    pub word_id: u64,
    pub action: DirectTimelineAction,
}

/// Low-level validated parameter update for one dynamic timeline word node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DirectTimelineUpdate {
    pub word_id: u64,
    pub action: DirectTimelineAction,
    pub device_address: u64,
    pub value: u32,
}

/// Dynamic [`HostWord`] binding passed to [`DirectGraph::bind_timelines`] or
/// [`DirectBatch::launch_whole_step_with_timelines_no_sync`].
#[derive(Clone, Copy)]
pub enum DirectTimelineBinding<'a> {
    Wait { word: &'a HostWord, value: u32 },
    Signal { word: &'a HostWord, value: u32 },
}

impl<'a> DirectTimelineBinding<'a> {
    fn to_update(self) -> DirectTimelineUpdate {
        match self {
            Self::Wait { word, value } => DirectTimelineUpdate {
                word_id: word.identity(),
                action: DirectTimelineAction::Wait,
                device_address: word.device_address(),
                value,
            },
            Self::Signal { word, value } => DirectTimelineUpdate {
                word_id: word.identity(),
                action: DirectTimelineAction::Signal,
                device_address: word.device_address(),
                value,
            },
        }
    }

    fn parts(self) -> (&'a HostWord, DirectTimelineAction, u32) {
        match self {
            Self::Wait { word, value } => (word, DirectTimelineAction::Wait, value),
            Self::Signal { word, value } => (word, DirectTimelineAction::Signal, value),
        }
    }
}

/// Typed fail-closed errors returned when dynamic timeline bindings cannot be
/// compiled into or rebound on a CUDA [`DirectGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DirectTimelineBindError {
    /// The CUDA driver lacks `cuGraphAddBatchMemOpNode` or
    /// `cuGraphExecBatchMemOpNodeSetParams`.
    UnsupportedBatchMemOp,
    /// Caller supplied a different number of timeline bindings than the
    /// compiled graph's Wait/Signal slots.
    CountMismatch { expected: usize, actual: usize },
    /// Binding at `index` has the wrong Wait vs Signal direction.
    ActionMismatch {
        index: usize,
        expected: DirectTimelineAction,
        actual: DirectTimelineAction,
    },
    /// Binding at `index` references a different or out-of-order word handle
    /// than the one recorded into the graph.
    HandleMismatch {
        index: usize,
        expected_word_id: u64,
        actual_word_id: u64,
    },
    /// Binding at `index` has a null (0) device address.
    MissingDeviceAddress {
        index: usize,
        action: DirectTimelineAction,
    },
    /// Word node index is out of bounds for this graph.
    IndexOutOfBounds { index: usize, count: usize },
}

impl std::fmt::Display for DirectTimelineBindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedBatchMemOp => write!(
                f,
                "CUDA driver lacks graph BatchMemOp support (cuGraphAddBatchMemOpNode / cuGraphExecBatchMemOpNodeSetParams)"
            ),
            Self::CountMismatch { expected, actual } => write!(
                f,
                "compiled CUDA graph expected {expected} dynamic timeline bindings, got {actual}"
            ),
            Self::ActionMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                "dynamic timeline binding {index} action mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::HandleMismatch {
                index,
                expected_word_id,
                actual_word_id,
            } => write!(
                f,
                "dynamic timeline binding {index} handle mismatch: expected word {expected_word_id}, got {actual_word_id}"
            ),
            Self::MissingDeviceAddress { index, action } => write!(
                f,
                "dynamic timeline binding {index} ({action:?}) has null device address (0)"
            ),
            Self::IndexOutOfBounds { index, count } => write!(
                f,
                "dynamic timeline word index {index} out of bounds for graph with {count} word nodes"
            ),
        }
    }
}

impl std::error::Error for DirectTimelineBindError {}

impl From<DirectTimelineBindError> for ExecutionError {
    fn from(err: DirectTimelineBindError) -> Self {
        ExecutionError::SubmissionFailed(err.to_string())
    }
}

/// Validate a complete slice of dynamic timeline updates against a graph's
/// recorded slots BEFORE issuing any `cuGraphExecBatchMemOpNodeSetParams`
/// driver call. Guarantees all-or-nothing validation: any count, action,
/// handle-order, null-address, or missing-`BatchMemOp` mismatch fails closed
/// without mutating any graph node.
pub fn validate_direct_timeline_updates(
    slots: &[DirectTimelineSlot],
    updates: &[DirectTimelineUpdate],
    supports_batch_mem_op: bool,
) -> Result<(), DirectTimelineBindError> {
    if (!slots.is_empty() || !updates.is_empty()) && !supports_batch_mem_op {
        return Err(DirectTimelineBindError::UnsupportedBatchMemOp);
    }
    if slots.len() != updates.len() {
        return Err(DirectTimelineBindError::CountMismatch {
            expected: slots.len(),
            actual: updates.len(),
        });
    }
    for (index, (expected, actual)) in slots.iter().zip(updates.iter()).enumerate() {
        if expected.action != actual.action {
            return Err(DirectTimelineBindError::ActionMismatch {
                index,
                expected: expected.action,
                actual: actual.action,
            });
        }
        if expected.word_id != actual.word_id {
            return Err(DirectTimelineBindError::HandleMismatch {
                index,
                expected_word_id: expected.word_id,
                actual_word_id: actual.word_id,
            });
        }
        if actual.device_address == 0 {
            return Err(DirectTimelineBindError::MissingDeviceAddress {
                index,
                action: actual.action,
            });
        }
    }
    Ok(())
}

/// A word-operation node of a [`DirectGraph`]: a host gate's wait, or a
/// write the word's host waiters wake behind.
struct WordNode {
    /// Monotonic identity of the bound `HostWord`.
    id: u64,
    /// The device address of the word it binds, and the value.
    address: u64,
    value: u32,
    kind: DirectTimelineAction,
}

impl Device {
    /// Both capture and rebinding must support a batch of word operations.
    pub fn supports_graph_batch_mem_op(&self) -> bool {
        self.context().supports_graph_batch_mem_op()
    }
}

impl DirectGraphBuilder {
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        Ok(Self {
            builder_id: NEXT_DAG_BUILDER_ID.fetch_add(1, Ordering::Relaxed),
            device: device.clone(),
            graph: driver::Graph::new(device.context()).map_err(submission)?,
            uploads: Vec::new(),
            nodes: Vec::new(),
            rest: None,
            words: Vec::new(),
            external_ops: Vec::new(),
            retained_owners: Vec::new(),
            host_gated: false,
            launches: GraphCensus::default(),
        })
    }

    fn resolve_deps(&self, deps: &[DagToken]) -> Result<Vec<driver::DagNodeId>, ExecutionError> {
        let mut ids = Vec::with_capacity(deps.len());
        for &tok in deps {
            if tok.builder_id != self.builder_id {
                return Err(ExecutionError::SubmissionFailed(
                    "DAG dependency token belongs to a different CUDA graph builder".into(),
                ));
            }
            if !ids.contains(&tok.id) {
                ids.push(tok.id);
            }
        }
        Ok(ids)
    }

    fn retain_owner(&mut self, owner: &Arc<dyn std::any::Any + Send + Sync>) {
        if !self.retained_owners.iter().any(|o| Arc::ptr_eq(o, owner)) {
            self.retained_owners.push(Arc::clone(owner));
        }
    }

    /// Add a host-to-device memcpy node mirroring pinned host upload storage
    /// (`src_host`) into device VRAM (`dst_device`) for `bytes` bytes, ordered
    /// after every current sink and before every subsequent node in the graph.
    pub fn upload(&mut self, dst_device: u64, src_host: *const u8, bytes: u64) -> Result<(), ExecutionError> {
        let count = usize::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("a graph upload mirror exceeds the host's address space".into())
        })?;
        assert!(count > 0, "a graph upload mirror placeholder must copy at least one byte");
        self.graph
            .push_upload(dst_device, src_host, count)
            .map_err(|error| self.driver_error(0, error))?;
        self.uploads.push(UploadNode {
            placeholder_dst: dst_device,
            placeholder_src: src_host as usize,
            dst_id: 0,
            dst_device,
            src_id: 0,
            src_host: src_host as usize,
            bytes: count,
            enabled: true,
        });
        self.count_launch()
    }

    /// Add a host-to-device upload-mirror memcpy node with explicit DAG
    /// predecessors `deps` (without setting or consulting global barriers).
    pub fn upload_deps(
        &mut self,
        dst_device: u64,
        src_host: *const u8,
        bytes: u64,
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let dep_ids = self.resolve_deps(deps)?;
        let count = usize::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("a graph upload mirror exceeds the host's address space".into())
        })?;
        assert!(count > 0, "a graph upload mirror placeholder must copy at least one byte");
        let id = self
            .graph
            .push_upload_deps(dst_device, src_host, count, &dep_ids)
            .map_err(|error| self.driver_error(0, error))?;
        self.uploads.push(UploadNode {
            placeholder_dst: dst_device,
            placeholder_src: src_host as usize,
            dst_id: 0,
            dst_device,
            src_id: 0,
            src_host: src_host as usize,
            bytes: count,
            enabled: true,
        });
        self.count_launch()?;
        Ok(DagToken { builder_id: self.builder_id, id })
    }

    /// Add a device-to-host Copy-Engine memcpy node (`cuGraphAddMemcpyNode`)
    /// with explicit DAG predecessors `deps`.
    pub fn push_memcpy_dtoh(
        &mut self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let dep_ids = self.resolve_deps(deps)?;
        let id = self
            .graph
            .push_memcpy_dtoh_deps(dst_host, src_dev, bytes, &dep_ids)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        Ok(DagToken { builder_id: self.builder_id, id })
    }

    /// Add a host-to-device Copy-Engine memcpy node (`cuGraphAddMemcpyNode`)
    /// with explicit DAG predecessors `deps`.
    pub fn push_memcpy_htod(
        &mut self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let dep_ids = self.resolve_deps(deps)?;
        let id = self
            .graph
            .push_memcpy_htod_deps(dst_dev, src_host, bytes, &dep_ids)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        Ok(DagToken { builder_id: self.builder_id, id })
    }

    /// Add a batched stream memory-operation node (`cuGraphAddBatchMemOpNode`)
    /// with explicit DAG predecessors `deps`.
    pub fn push_batch_mem_op_deps(
        &mut self,
        ops: &[(BatchOpKind, u64, u32)],
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        if !self.device.supports_graph_batch_mem_op() {
            return Err(DirectTimelineBindError::UnsupportedBatchMemOp.into());
        }
        if ops.is_empty() {
            return Err(ExecutionError::SubmissionFailed(
                "BatchMemOp node requires at least one memory operation".into(),
            ));
        }
        for (idx, &(kind, addr, _)) in ops.iter().enumerate() {
            if addr == 0 {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "BatchMemOp op {idx} ({kind:?}) has null device address (0)"
                )));
            }
        }
        let dep_ids = self.resolve_deps(deps)?;
        let raw_ops: Vec<driver::StreamMemOp> = ops
            .iter()
            .map(|&(kind, addr, val)| kind.to_raw(addr, val))
            .collect();
        if ops.iter().any(|&(kind, _, _)| kind.is_wait()) {
            self.mark_host_gated();
        }
        let id = self
            .graph
            .push_batch_mem_ops_deps(&raw_ops, &dep_ids)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        Ok(DagToken { builder_id: self.builder_id, id })
    }

    /// Add an external CUDA kernel node (`cuGraphAddKernelNode_v2`) with
    /// explicit DAG predecessors `deps`.
    pub fn push_kernel_deps(
        &mut self,
        op: &DirectExternalOp,
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let DirectExternalOpInner::Kernel {
            function,
            _owner,
            grid,
            block,
            shared_bytes,
            param_bytes,
            param_offsets,
            host_gated,
        } = &op.inner
        else {
            return Err(ExecutionError::SubmissionFailed(
                "push_kernel_deps requires a Kernel DirectExternalOp".into(),
            ));
        };
        let dep_ids = self.resolve_deps(deps)?;
        if *host_gated {
            self.mark_host_gated();
        }
        let id = DirectExternalOp::with_kernel_params(
            *function,
            *grid,
            *block,
            *shared_bytes,
            param_bytes,
            param_offsets,
            |node_params| self.graph.push_raw_kernel_deps(node_params, &dep_ids),
        )?
        .map_err(|error| self.driver_error(0, error))?;
        self.retain_owner(_owner);
        self.count_launch()?;
        Ok(DagToken { builder_id: self.builder_id, id })
    }

    /// A replayable external operation on the explicit predecessor DAG.
    /// The mutable parameter index is separate from the DAG and kernel IDs.
    pub fn external_op_deps(
        &mut self, op: DirectExternalOp, deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let token = match &op.inner {
            DirectExternalOpInner::BatchMemOp(ops) => self.push_batch_mem_op_deps(ops, deps)?,
            DirectExternalOpInner::Kernel { .. } => self.push_kernel_deps(&op, deps)?,
            DirectExternalOpInner::MemcpyDtoH { dst_host, src_dev, bytes } =>
                self.push_memcpy_dtoh(*dst_host as *mut u8, *src_dev, *bytes, deps)?,
            DirectExternalOpInner::MemcpyHtoD { dst_dev, src_host, bytes } =>
                self.push_memcpy_htod(*dst_dev, *src_host as *const u8, *bytes, deps)?,
        };
        self.graph.register_external(token.id);
        self.external_ops.push(op);
        Ok(token)
    }

    /// Install an owned wait on the explicit DAG. The mapped allocation
    /// stays alive even when an in-flight executable leaves the graph cache.
    pub fn wait_word_deps(
        &mut self, word: Arc<HostWord>, value: u32, deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        self.host_gated = true;
        self.word_deps(word, value, DirectTimelineAction::Wait, deps)
    }

    /// Publish the completion of all explicit predecessors to the host.
    pub fn write_word_deps(
        &mut self, word: Arc<HostWord>, value: u32, deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        self.word_deps(word, value, DirectTimelineAction::Signal, deps)
    }

    fn word_deps(
        &mut self, word: Arc<HostWord>, value: u32, kind: DirectTimelineAction, deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        if !self.device.supports_graph_batch_mem_op() {
            return Err(DirectTimelineBindError::UnsupportedBatchMemOp.into());
        }
        let address = word.device_address();
        if address == 0 {
            return Err(DirectTimelineBindError::MissingDeviceAddress {
                index: self.words.len(),
                action: kind,
            }
            .into());
        }
        let dependencies = self.resolve_deps(deps)?;
        let id = self.graph.push_word_deps(kind.operation(), address, value, &dependencies)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        self.words.push(WordNode { id: word.identity(), address, value, kind });
        self.retain_owner(&(word as Arc<dyn std::any::Any + Send + Sync>));
        Ok(DagToken { builder_id: self.builder_id, id })
    }

    /// Add an external CUDA operation (`BatchMemOp`, raw `Kernel`, or `Memcpy`)
    /// as a DAG barrier after every current sink in the graph.
    pub fn external_op(&mut self, op: DirectExternalOp) -> Result<(), ExecutionError> {
        match &op.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                if !self.device.supports_graph_batch_mem_op() {
                    return Err(DirectTimelineBindError::UnsupportedBatchMemOp.into());
                }
                if ops.is_empty() {
                    return Err(ExecutionError::SubmissionFailed(
                        "BatchMemOp node requires at least one memory operation".into(),
                    ));
                }
                for (idx, &(kind, addr, _)) in ops.iter().enumerate() {
                    if addr == 0 {
                        return Err(ExecutionError::SubmissionFailed(format!(
                            "BatchMemOp op {idx} ({kind:?}) has null device address (0)"
                        )));
                    }
                }
                let raw_ops: Vec<driver::StreamMemOp> = ops
                    .iter()
                    .map(|&(kind, addr, val)| kind.to_raw(addr, val))
                    .collect();
                let has_wait = ops.iter().any(|&(kind, _, _)| kind.is_wait());
                if has_wait {
                    self.host_gated = true;
                }
                self.graph
                    .push_batch_mem_ops(&raw_ops, has_wait)
                    .map_err(|error| self.driver_error(0, error))?;
            }
            DirectExternalOpInner::Kernel {
                function,
                _owner,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                host_gated,
            } => {
                if *host_gated {
                    self.host_gated = true;
                }
                DirectExternalOp::with_kernel_params(
                    *function,
                    *grid,
                    *block,
                    *shared_bytes,
                    param_bytes,
                    param_offsets,
                    |node_params| self.graph.push_raw_kernel(node_params, *host_gated).map(|_| ()),
                )?
                .map_err(|error| self.driver_error(0, error))?;
                self.retain_owner(_owner);
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                let params = driver::Memcpy3DParams::device_to_host(*dst_host as *mut u8, *src_dev, *bytes);
                self.graph
                    .push_external_memcpy(&params)
                    .map_err(|error| self.driver_error(0, error))?;
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                let params = driver::Memcpy3DParams::host_to_device(*dst_dev, *src_host as *const u8, *bytes);
                self.graph
                    .push_external_memcpy(&params)
                    .map_err(|error| self.driver_error(0, error))?;
            }
        }
        self.external_ops.push(op);
        self.count_launch()
    }

    /// One launch more of the graph's memory.
    fn count_launch(&mut self) -> Result<(), ExecutionError> {
        self.launches = self.launches.plus(GraphCensus::launch(0)).ok_or_else(|| {
            ExecutionError::SubmissionFailed("a graph's launch census overflows".into())
        })?;
        Ok(())
    }

    /// Mark this graph as containing a host-gated wait (such as an in-kernel
    /// spinning park) so [`DirectBatch::replay`] acquires a host-gated flight
    /// permit and flushes the stream before driver memory operations can race,
    /// and subsequent kernel nodes linearize onto a single hardware compute
    /// queue.
    pub fn mark_host_gated(&mut self) {
        self.host_gated = true;
        self.graph.mark_wait_barrier();
    }

    /// Add a gate after the nodes added so far: the graph's later nodes run
    /// once `word` reaches `value` (compared as [`DirectBatch::wait_word`]
    /// does). A replay binds its word and value ([`DirectGraph::bind_word`]).
    /// It counts as a launch of the graph's memory.
    pub fn wait_word(&mut self, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        self.host_gated = true;
        self.push_word(word, value, DirectTimelineAction::Wait)
    }

    fn driver_error(&self, required: u64, error: driver::DriverError) -> ExecutionError {
        graph_driver_error(required, || self.device.refusal_reading(), error)
    }

    /// Add a write after the nodes added so far: `word` becomes `value` once
    /// they complete, their writes visible first (as
    /// [`DirectBatch::write_word`]). A replay binds its word and value
    /// ([`DirectGraph::bind_word`]). It counts as one launch of the graph's
    /// memory.
    pub fn write_word(&mut self, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        self.push_word(word, value, DirectTimelineAction::Signal)
    }

    fn push_word(&mut self, word: &HostWord, value: u32, kind: DirectTimelineAction) -> Result<(), ExecutionError> {
        if !self.device.supports_graph_batch_mem_op() {
            return Err(DirectTimelineBindError::UnsupportedBatchMemOp.into());
        }
        let id = word.identity();
        let address = word.device_address();
        if address == 0 {
            return Err(DirectTimelineBindError::MissingDeviceAddress {
                index: self.words.len(),
                action: kind,
            }
            .into());
        }
        self.graph
            .push_word(kind.operation(), address, value)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        self.words.push(WordNode { id, address, value, kind });
        Ok(())
    }

    /// Add a mark after the launches added so far: an event-record node in
    /// the graph's chain, stamping its event as the launch before it
    /// completes ([`DirectGraph::sample`]). It counts as a launch of the
    /// graph's memory.
    pub fn mark(&mut self) -> Result<(), ExecutionError> {
        let rest = match &self.rest {
            Some(rest) => rest.clone(),
            None => Arc::new(Event::stamp(self.device.context()).map_err(|error| self.driver_error(0, error))?),
        };
        self.graph.push_mark(&rest).map_err(|error| self.driver_error(0, error))?;
        self.rest = Some(rest);
        self.count_launch()
    }

    /// Add a launch after the launches `after` names, by their order of
    /// addition: it runs once they completed, beside every launch it does
    /// not follow, by the module's edge from each, where `enabled`; a node
    /// disabled runs as an empty one, its dependencies kept, until a replay
    /// enables it ([`DirectGraph::bind`]). A disabled launch may do no
    /// device work ([`DirectLaunch::is_empty`]). The argument values are
    /// copied into the graph.
    pub fn launch(&mut self, launch: &DirectLaunch<'_>, after: &[usize], enabled: bool) -> Result<(), ExecutionError> {
        self.launch_with_pdl(launch, after, true, enabled)
    }

    pub fn launch_with_pdl(
        &mut self,
        launch: &DirectLaunch<'_>,
        after: &[usize],
        allow_programmatic: bool,
        enabled: bool,
    ) -> Result<(), ExecutionError> {
        let mut formed = FormedLaunch::form(&self.device, launch, enabled)?;
        let mut parameters = formed.parameters();
        let node = formed.node(&mut parameters);
        let edge = if allow_programmatic {
            formed.edge
        } else {
            driver::Edge::Complete
        };
        self.graph.push_kernel(&node, edge, after).map_err(|error| self.driver_error(0, error))?;
        let module_owner = Arc::clone(&launch.module.module) as Arc<dyn std::any::Any + Send + Sync>;
        self.retain_owner(&module_owner);
        self.nodes.push(GraphNode {
            placeholder: formed.clone(),
            placeholder_module: Arc::clone(&launch.module.module),
            launch: formed,
            module: Arc::clone(&launch.module.module),
            enabled,
        });
        // Its memory follows no parameter byte
        // (`seismic_native_target::graph_cost::argument_bytes`).
        self.count_launch()
    }

    /// Add a launch after intra-run kernel predecessors `after` (indexing kernel
    /// nodes) and explicit DAG predecessors `external_deps`, returning `(node_index, DagToken)`.
    pub fn launch_deps(
        &mut self,
        launch: &DirectLaunch<'_>,
        after: &[usize],
        external_deps: &[DagToken],
        allow_programmatic: bool,
        enabled: bool,
    ) -> Result<(usize, DagToken), ExecutionError> {
        let dep_ids = self.resolve_deps(external_deps)?;
        let mut formed = FormedLaunch::form(&self.device, launch, enabled)?;
        let mut parameters = formed.parameters();
        let node = formed.node(&mut parameters);
        let id = self
            .graph
            .push_kernel_deps(&node, formed.edge, after, &dep_ids, allow_programmatic)
            .map_err(|error| self.driver_error(0, error))?;
        let module_owner = Arc::clone(&launch.module.module) as Arc<dyn std::any::Any + Send + Sync>;
        self.retain_owner(&module_owner);
        let index = self.nodes.len();
        self.nodes.push(GraphNode {
            placeholder: formed.clone(),
            placeholder_module: Arc::clone(&launch.module.module),
            launch: formed,
            module: Arc::clone(&launch.module.module),
            enabled,
        });
        self.count_launch()?;
        Ok((index, DagToken { builder_id: self.builder_id, id }))
    }

    /// Instantiate the graph and upload it to the device
    /// (`GraphExec::upload`), so its first launch does no setup. The driver
    /// memory both take, which no allocation charges, is its census priced
    /// with every live graph's ([`crate::graph_cost::GraphPool`]), held until
    /// the graph is dropped. The driver has taken it once the graph exists,
    /// so it is charged to the device store's own entry as taken, never
    /// refused.
    pub fn instantiate(self) -> Result<DirectGraph, ExecutionError> {
        let census = GraphCensus::graph(self.launches).ok_or_else(|| {
            ExecutionError::SubmissionFailed("a graph's census overflows".into())
        })?;
        // The driver refusing memory for the graph is a capacity refusal of
        // what its census takes; any other failure the submission's.
        let (exec, launched) = self.device.graphs().prepare(&self.device, census, |required| {
            let refused = |error: driver::DriverError| self.driver_error(required, error);
            let exec = self.graph.instantiate().map_err(refused)?;
            for (index, node) in self.nodes.iter().enumerate() {
                if !node.enabled {
                    exec.set_enabled(self.graph.node(index), false).map_err(refused)?;
                }
            }
            exec.upload(self.device.stream()).map_err(refused)?;
            // `cuGraphUpload` enqueues asynchronous work on the device stream;
            // finish it with `cuStreamSynchronize` after blocking wait so
            // back-to-back graph recordings (`cuda::record_run`) observe
            // `cuStreamQuery == CUDA_SUCCESS` on WDDM.
            self.device.stream().synchronize().map_err(refused)?;
            self.device.stream().synchronize_direct().map_err(refused)?;
            let launched = Event::new(self.device.context()).map_err(refused)?;
            Ok((exec, launched))
        })?;
        let exec = Arc::new(GraphExecOwner {
            exec: Some(exec),
            census,
            device: self.device.clone(),
            _retained_owners: self.retained_owners,
        });
        Ok(DirectGraph {
            exec,
            launched,
            marks: self.rest.map(GraphMarks::new),
            graph: self.graph,
            uploads: self.uploads,
            enabled_launches: self.nodes.iter().filter(|node| node.enabled).count(),
            nodes: self.nodes,
            words: self.words,
            external_ops: self.external_ops,
            rebound_owners: std::sync::OnceLock::from(None),
            host_gated: self.host_gated,
            census,
        })
    }
}

/// Shared owner of an instantiated CUDA `GraphExec` and its graph-pool census.
/// Retained by both [`DirectGraph`] and every in-flight [`DirectSubmission`]
/// that replayed it, so `cuGraphExecDestroy`, module unloads, and
/// `GraphPool::dropped` never run until every replaying submission has
/// completed (or been quarantined).
struct GraphExecOwner {
    exec: Option<driver::GraphExec>,
    census: GraphCensus,
    device: Device,
    _retained_owners: Vec<Arc<dyn std::any::Any + Send + Sync>>,
}

impl GraphExecOwner {
    fn raw(&self) -> &driver::GraphExec {
        self.exec
            .as_ref()
            .expect("GraphExecOwner::exec is present until drop")
    }
}

impl Drop for GraphExecOwner {
    fn drop(&mut self) {
        // Destroy the driver executable before releasing its graph-pool census.
        self.device.graphs().dropped(self.census, self.exec.take());
    }
}

/// An instantiated CUDA graph of direct launches with fixed arguments. One
/// graph launch replaces its launches' individual driver calls; the device
/// runs each once those it depends on completed.
pub struct DirectGraph {
    exec: Arc<GraphExecOwner>,
    /// Recorded behind each launch of the graph ([`DirectBatch::replay`]):
    /// whether its last launch completed, before which no update of it is
    /// made without waiting.
    launched: Event,
    /// The graph's mark nodes, where it has any.
    marks: Option<GraphMarks>,
    /// The graph `exec` was instantiated from, whose nodes name the
    /// launches a parameter update sets ([`Self::bind`]).
    graph: driver::Graph,
    /// Host-to-device upload-mirror memcpy nodes as the executable binds them now.
    uploads: Vec<UploadNode>,
    /// Kept with successful enable transitions so tracing replay stays O(1).
    enabled_launches: usize,
    /// Each kernel node as the executable binds it now.
    nodes: Vec<GraphNode>,
    /// Each word-operation node as the executable binds it now.
    words: Vec<WordNode>,
    /// Each external op node as the executable binds it now.
    external_ops: Vec<DirectExternalOp>,
    /// Lazily materialized snapshot of currently bound module / external-kernel
    /// owners whenever `bind`, `bind_external_op`, or `set_enabled` changes a
    /// node's owner after instantiation. Invalidated in O(1) on owner change
    /// and computed at most once in O(N) on the next replay, then cloned (O(1)
    /// Arc bump) onto replaying submissions so newly bound modules outlive
    /// every replay even if `DirectGraph` is later rebound or dropped.
    rebound_owners: std::sync::OnceLock<Option<Arc<Vec<Arc<dyn std::any::Any + Send + Sync>>>>>,
    /// Whether this graph waits on a host signal (via `WordKind::Wait` or an
    /// in-kernel spinning `TimelineNode::Park`).
    host_gated: bool,
    /// What the graph is made of, as its driver memory follows it.
    census: GraphCensus,
}

impl DirectGraph {
    /// Whether this graph waits on a host signal (either `WordKind::Wait` or
    /// an in-kernel spinning park).
    pub fn is_host_gated(&self) -> bool {
        self.host_gated
    }
    /// Its launches.
    pub fn census(&self) -> GraphCensus {
        self.census
    }

    /// Physical kernel dispatches in the next replay, excluding disabled slots.
    pub fn enabled_launches(&self) -> usize {
        self.enabled_launches
    }

    /// The graph's launches, enabled or not.
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }

    /// The graph's word-operation nodes ([`DirectGraphBuilder::wait_word`],
    /// [`DirectGraphBuilder::write_word`]).
    pub fn words(&self) -> usize {
        self.words.len()
    }

    /// Structural Wait/Signal timeline slots recorded into this graph, in exact
    /// node order.
    pub fn timeline_slots(&self) -> Vec<DirectTimelineSlot> {
        self.words
            .iter()
            .map(|node| DirectTimelineSlot {
                word_id: node.id,
                action: node.kind,
            })
            .collect()
    }

    /// Bind word-operation node `index` (by order of addition) to `word` at
    /// `value` for every launch of the graph after this call: a write's
    /// waiters are then `word`'s. Launches already queued keep what they
    /// were queued with; its owner binds only an idle graph ([`Self::bind`]).
    pub fn bind_word(&mut self, index: usize, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        let count = self.words.len();
        let node = self
            .words
            .get_mut(index)
            .ok_or(DirectTimelineBindError::IndexOutOfBounds { index, count })?;
        let id = word.identity();
        let address = word.device_address();
        if address == 0 {
            return Err(DirectTimelineBindError::MissingDeviceAddress {
                index,
                action: node.kind,
            }
            .into());
        }
        if (node.id, node.address, node.value) != (id, address, value) {
            if !self.exec.device.supports_graph_batch_mem_op() {
                return Err(DirectTimelineBindError::UnsupportedBatchMemOp.into());
            }
            self.exec
                .raw()
                .set_word(self.graph.word(index), node.kind.operation(), address, value)
                .map_err(submission)?;
            (node.id, node.address, node.value) = (id, address, value);
        }
        Ok(())
    }

    /// Atomically validate and update every dynamic Wait/Signal timeline node
    /// in this graph via `cuGraphExecBatchMemOpNodeSetParams`. Fails closed
    /// before mutating any node if the binding count, Wait/Signal direction,
    /// handle order, device address, or driver `BatchMemOp` capability does
    /// not match.
    pub fn bind_timelines(
        &mut self,
        bindings: &[DirectTimelineBinding<'_>],
    ) -> Result<(), ExecutionError> {
        let slots = self.timeline_slots();
        let updates: Vec<DirectTimelineUpdate> =
            bindings.iter().map(|b| b.to_update()).collect();
        validate_direct_timeline_updates(
            &slots,
            &updates,
            self.exec.device.supports_graph_batch_mem_op(),
        )?;
        for (index, binding) in bindings.iter().enumerate() {
            let (word, _, value) = binding.parts();
            self.bind_word(index, word, value)?;
        }
        Ok(())
    }

    /// Have its marks stamp `marks`, in order, for every launch of the graph
    /// after this call, or none: the events a sampled run reads, or the
    /// graph's own at rest. A mark is a node of the graph on every run: the
    /// driver refuses to disable an event-record node
    /// (`cuGraphNodeSetEnabled`, on an RTX 3090), so a run not sampled pays
    /// its stamp and nothing more. Its owner samples only an idle graph
    /// ([`Self::bind`]). The graph holds the events it stamps until it
    /// stamps others.
    pub fn sample(&mut self, marks: &[(&Stamps, usize)]) -> Result<(), ExecutionError> {
        let Some(state) = &mut self.marks else {
            assert!(marks.is_empty(), "DirectGraph::sample: graph has no marks");
            return Ok(());
        };
        if marks.is_empty() && state.sampled.is_empty() {
            return Ok(());
        }
        for (node, (stamps, mark)) in marks.iter().enumerate() {
            let event = stamps.events[*mark].clone();
            self.exec.raw().set_event(self.graph.mark(node), &event).map_err(submission)?;
            if node < state.sampled.len() {
                state.sampled[node] = event;
            } else {
                state.sampled.push(event);
            }
        }
        // Reset trailing nodes from the end so any partial failure keeps
        // every still-referenced event alive in `state.sampled`.
        while state.sampled.len() > marks.len() {
            let node = state.sampled.len() - 1;
            self.exec.raw().set_event(self.graph.mark(node), &state.rest).map_err(submission)?;
            state.sampled.pop();
        }
        Ok(())
    }

    /// Whether every launch of the graph queued so far completed: an update
    /// of it then waits for nothing. Its fault where the context faulted.
    pub fn idle(&self) -> Result<bool, ExecutionError> {
        self.launched.query().map_err(submission)
    }

    /// Bind `launch` at node `node` (by order of addition) for every launch
    /// of the graph after this call, running where `enabled`: its function,
    /// geometry, shared memory and arguments set where they changed (a
    /// graph is one per layout, every class, block and place of it binding
    /// its own), and the node enabled or disabled where that changed. Only
    /// how the node follows the one before is the graph's form, so another
    /// is an invariant violation. Launches already queued run as they were
    /// queued; binding a graph with launches in flight paces the host behind
    /// them (`graph_cost::graph_update_cost_probe`), so its owner binds only
    /// an idle graph ([`Self::idle`];
    /// [`driver::GraphExec::set_kernel`], [`driver::GraphExec::set_enabled`]).
    pub fn bind(&mut self, device: &Device, node: usize, launch: &DirectLaunch<'_>, enabled: bool) -> Result<(), ExecutionError> {
        if enabled {
            let current = &mut self.nodes[node];
            if !current.launch.matches_launch(launch) {
                let mut formed = FormedLaunch::form(device, launch, true)?;
                assert!(
                    formed.edge == current.launch.edge,
                    "a graph's launch binds only parameters: its shape fixes its edges"
                );
                debug_assert!(formed != current.launch);
                let mut parameters = formed.parameters();
                let params = formed.node(&mut parameters);
                self.exec.raw().set_kernel(self.graph.node(node), &params).map_err(submission)?;
                let module_changed = !Arc::ptr_eq(&current.module, &launch.module.module);
                current.launch = formed;
                if module_changed {
                    current.module = Arc::clone(&launch.module.module);
                    self.rebound_owners.take();
                }
            }
        }
        self.set_enabled(node, enabled)
    }

    fn rebound_owners(&self) -> Option<&Arc<Vec<Arc<dyn std::any::Any + Send + Sync>>>> {
        self.rebound_owners
            .get_or_init(|| {
                let mut seen = std::collections::HashSet::with_capacity(
                    self.nodes.len().min(64) + self.external_ops.len(),
                );
                let mut owners: Vec<Arc<dyn std::any::Any + Send + Sync>> = Vec::new();
                let mut push_unique = |owner: Arc<dyn std::any::Any + Send + Sync>| {
                    let ptr = Arc::as_ptr(&owner) as *const () as usize;
                    if seen.insert(ptr) {
                        owners.push(owner);
                    }
                };
                for node in &self.nodes {
                    push_unique(Arc::clone(&node.module) as Arc<dyn std::any::Any + Send + Sync>);
                }
                for op in &self.external_ops {
                    if let DirectExternalOpInner::Kernel { _owner, .. } = &op.inner {
                        push_unique(Arc::clone(_owner));
                    }
                }
                if owners.is_empty() {
                    None
                } else {
                    Some(Arc::new(owners))
                }
            })
            .as_ref()
    }

    /// The graph's external-op nodes ([`DirectGraphBuilder::external_op`]).
    pub fn external_ops(&self) -> usize {
        self.external_ops.len()
    }

    /// Update external-op node `index` (by order of addition) ONLY if its
    /// parameters differ from the currently bound op (zero CUDA driver calls
    /// on steady-state decode with fixed buffer addresses).
    pub fn bind_external_op(&mut self, index: usize, op: &DirectExternalOp) -> Result<(), ExecutionError> {
        let count = self.external_ops.len();
        let current = self.external_ops.get_mut(index).ok_or_else(|| {
            ExecutionError::SubmissionFailed(format!(
                "external-op index {index} out of bounds for graph with {count} external ops"
            ))
        })?;
        if current == op {
            return Ok(());
        }
        let handle = self.graph.external_op(index);
        match &op.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                if !self.exec.device.supports_graph_batch_mem_op() {
                    return Err(DirectTimelineBindError::UnsupportedBatchMemOp.into());
                }
                let DirectExternalOpInner::BatchMemOp(prev_ops) = &current.inner else {
                    return Err(ExecutionError::SubmissionFailed(format!(
                        "external-op node {index} is not a BatchMemOp node"
                    )));
                };
                if prev_ops.len() != ops.len()
                    || !prev_ops
                        .iter()
                        .zip(ops.iter())
                        .all(|((prev_kind, _, _), (kind, _, _))| prev_kind == kind)
                {
                    return Err(ExecutionError::SubmissionFailed(format!(
                        "external-op BatchMemOp node {index} structure mismatch: expected {} ops, got {}",
                        prev_ops.len(),
                        ops.len()
                    )));
                }
                if ops.is_empty() {
                    return Err(ExecutionError::SubmissionFailed(
                        "BatchMemOp node requires at least one memory operation".into(),
                    ));
                }
                for (op_idx, &(kind, addr, _)) in ops.iter().enumerate() {
                    if addr == 0 {
                        return Err(ExecutionError::SubmissionFailed(format!(
                            "BatchMemOp node {index} op {op_idx} ({kind:?}) has null device address (0)"
                        )));
                    }
                }
                let raw_ops: Vec<driver::StreamMemOp> = ops
                    .iter()
                    .map(|&(kind, addr, val)| kind.to_raw(addr, val))
                    .collect();
                self.exec
                    .raw()
                    .set_batch_mem_ops(handle, &raw_ops)
                    .map_err(submission)?;
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                assert!(
                    matches!(
                        &current.inner,
                        DirectExternalOpInner::Kernel { function: prev, .. } if prev == function
                    ),
                    "external CUDA Kernel node rebinding must never mutate CUfunction in place on an instantiated CUgraphExec"
                );
                DirectExternalOp::with_kernel_params(
                    *function,
                    *grid,
                    *block,
                    *shared_bytes,
                    param_bytes,
                    param_offsets,
                    |node_params| self.exec.raw().set_kernel(handle, node_params),
                )?
                .map_err(submission)?;
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                let params = driver::Memcpy3DParams::device_to_host(*dst_host as *mut u8, *src_dev, *bytes);
                self.exec
                    .raw()
                    .set_memcpy(handle, &params)
                    .map_err(submission)?;
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                let params = driver::Memcpy3DParams::host_to_device(*dst_dev, *src_host as *const u8, *bytes);
                self.exec
                    .raw()
                    .set_memcpy(handle, &params)
                    .map_err(submission)?;
            }
        }
        let owner_changed = match (&current.inner, &op.inner) {
            (
                DirectExternalOpInner::Kernel { _owner: prev, .. },
                DirectExternalOpInner::Kernel { _owner: next, .. },
            ) => !Arc::ptr_eq(prev, next),
            (_, DirectExternalOpInner::Kernel { .. }) => true,
            _ => false,
        };
        *current = op.clone();
        if owner_changed {
            self.rebound_owners.take();
        }
        Ok(())
    }

    /// Bind the leading host-to-device upload-mirror memcpy node to copy
    /// `bytes` bytes from pinned host `src_host` (monotonic `src_id`) to
    /// device VRAM `dst_device` (monotonic `dst_id`) on every subsequent
    /// launch of this graph. Passing `bytes == 0` disables the node without
    /// changing its parameters.
    pub fn bind_upload(
        &mut self,
        dst_id: u64,
        dst_device: u64,
        src_id: u64,
        src_host: *const u8,
        bytes: u64,
    ) -> Result<(), ExecutionError> {
        self.bind_upload_at(0, dst_id, dst_device, src_id, src_host, bytes)
    }

    /// Bind upload-mirror memcpy node `index` to copy `bytes` bytes from
    /// pinned host `src_host` (`src_id`) to device VRAM `dst_device` (`dst_id`).
    pub fn bind_upload_at(
        &mut self,
        index: usize,
        dst_id: u64,
        dst_device: u64,
        src_id: u64,
        src_host: *const u8,
        bytes: u64,
    ) -> Result<(), ExecutionError> {
        let Some(current) = self.uploads.get_mut(index) else {
            panic!("DirectGraph::bind_upload_at: graph has no upload mirror node {index}");
        };
        let handle = self
            .graph
            .upload_node_at(index)
            .expect("upload mirror handle matches DirectGraph::uploads");
        if bytes == 0 {
            return self.disable_upload_at(index);
        }
        let count = usize::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("a graph upload mirror exceeds the host's address space".into())
        })?;
        let src_addr = src_host as usize;
        if (current.dst_id, current.dst_device, current.src_id, current.src_host, current.bytes)
            != (dst_id, dst_device, src_id, src_addr, count)
        {
            self.exec
                .raw()
                .set_upload(handle, dst_device, src_host, count)
                .map_err(submission)?;
            current.dst_id = dst_id;
            current.dst_device = dst_device;
            current.src_id = src_id;
            current.src_host = src_addr;
            current.bytes = count;
        }
        if !current.enabled {
            self.exec.raw().set_enabled(handle, true).map_err(submission)?;
            current.enabled = true;
        }
        Ok(())
    }

    /// Disable the leading upload-mirror memcpy node for a run that has no
    /// upload bytes, resetting its endpoints to the permanent 4-byte
    /// placeholder if it previously bound a dynamic allocation.
    pub fn disable_upload(&mut self) -> Result<(), ExecutionError> {
        self.disable_upload_at(0)
    }

    /// Disable upload-mirror memcpy node `index`.
    pub fn disable_upload_at(&mut self, index: usize) -> Result<(), ExecutionError> {
        let Some(current) = self.uploads.get_mut(index) else {
            return Ok(());
        };
        let handle = self
            .graph
            .upload_node_at(index)
            .expect("upload mirror handle matches DirectGraph::uploads");
        if (current.dst_id, current.src_id) != (0, 0) {
            self.exec
                .raw()
                .set_upload(
                    handle,
                    current.placeholder_dst,
                    current.placeholder_src as *const u8,
                    4,
                )
                .map_err(submission)?;
            current.dst_id = 0;
            current.dst_device = current.placeholder_dst;
            current.src_id = 0;
            current.src_host = current.placeholder_src;
            current.bytes = 4;
        }
        if current.enabled {
            self.exec.raw().set_enabled(handle, false).map_err(submission)?;
            current.enabled = false;
        }
        Ok(())
    }

    /// Disable node `node` (by order of addition) for every launch of the
    /// graph after this call: a launch the run does not make, which another
    /// run of the graph's layout binds. Its parameters stay as they were.
    pub fn disable(&mut self, node: usize) -> Result<(), ExecutionError> {
        self.set_enabled(node, false)
    }

    fn set_enabled(&mut self, node: usize, enabled: bool) -> Result<(), ExecutionError> {
        let current = &mut self.nodes[node];
        if !enabled && current.launch != current.placeholder {
            let mut restored = current.placeholder.clone();
            let mut parameters = restored.parameters();
            let params = restored.node(&mut parameters);
            self.exec
                .raw()
                .set_kernel(self.graph.node(node), &params)
                .map_err(submission)?;
            let module_changed = !Arc::ptr_eq(&current.module, &current.placeholder_module);
            current.launch = restored;
            if module_changed {
                current.module = Arc::clone(&current.placeholder_module);
                self.rebound_owners.take();
            }
        }
        let current = &mut self.nodes[node];
        if enabled != current.enabled {
            self.exec.raw().set_enabled(self.graph.node(node), enabled).map_err(submission)?;
            if enabled {
                self.enabled_launches += 1;
            } else {
                self.enabled_launches -= 1;
            }
            current.enabled = enabled;
        }
        Ok(())
    }
}

/// A 32-bit word in pinned host memory mapped into the device's address
/// space, which the host and the device's stream both write and wait on.
/// Host writes wake waiters immediately via [`Wake`]; GPU writes are observed
/// lock-free without issuing `cuLaunchHostFunc` (which takes the CUDA driver's
/// context write-lock and can deadlock against parked `WAIT_VALUE_32` graphs
/// on WDDM).
pub struct HostWord {
    id: u64,
    mapped: driver::HostMapped,
    wake: Arc<Wake>,
}

/// What a [`HostWord`]'s waiters sleep on between short lock-free polls,
/// notified immediately on host writes ([`HostWord::store`] / [`HostWord::wake`]).
pub(crate) struct Wake {
    generation: Mutex<u64>,
    changed: Condvar,
}

impl Wake {
    fn new() -> Self {
        Self { generation: Mutex::new(0), changed: Condvar::new() }
    }

    fn notify(&self) {
        let mut generation = self.generation.lock().expect("host word wake lock");
        *generation = generation.wrapping_add(1);
        drop(generation);
        self.changed.notify_all();
    }

    fn wait(&self, reached: impl Fn() -> bool, timeout: std::time::Duration) -> bool {
        if reached() {
            return true;
        }
        let deadline = std::time::Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            if reached() {
                return true;
            }
            let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return false;
            };
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else if spins < 128 {
                std::thread::yield_now();
                spins += 1;
            } else {
                let seen = *self.generation.lock().expect("host word wake lock");
                if reached() {
                    return true;
                }
                let guard = self.generation.lock().expect("host word wake lock");
                if *guard != seen {
                    continue;
                }
                let _ = self
                    .changed
                    .wait_timeout(guard, left.min(std::time::Duration::from_micros(200)))
                    .expect("host word wake lock");
            }
        }
    }
}

impl HostWord {
    /// A word at 0, its page charged to the device's host store's own
    /// entry.
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        Self::on(device.context(), &device.stores().host.own())
    }

    /// A word at 0 in `context`, its page charged to `entry`, an entry of
    /// host RAM.
    pub(crate) fn on(
        context: &Arc<driver::Context>,
        entry: &Arc<dyn seismic_memory::entry::Entry>,
    ) -> Result<Self, ExecutionError> {
        let mapped = driver::HostMapped::new(context, entry, 4)?;
        mapped.write_at(0, &0u32.to_le_bytes());
        Ok(Self {
            id: NEXT_HOST_WORD_ID.fetch_add(1, Ordering::Relaxed),
            mapped,
            wake: Arc::new(Wake::new()),
        })
    }

    /// Wake the word's waiters now: what they wait on besides the word
    /// changed (a fault of its writer).
    pub(crate) fn wake(&self) {
        self.wake.notify();
    }

    /// Wait at most `timeout` until `reached` holds of the word; whether it did.
    pub fn wait(&self, reached: impl Fn(u32) -> bool, timeout: std::time::Duration) -> bool {
        self.wake.wait(|| reached(self.load()), timeout)
    }

    fn atomic(&self) -> &std::sync::atomic::AtomicU32 {
        // SAFETY: the mapping is four aligned bytes owned by `self`; the
        // device accesses them only through the word operations.
        unsafe { &*self.mapped.host().cast::<std::sync::atomic::AtomicU32>() }
    }

    /// Set the word from the host, after every host write before it, and
    /// wake its waiters.
    pub fn store(&self, value: u32) {
        self.atomic().store(value, Ordering::Release);
        self.wake.notify();
    }

    /// The word, with every write the device made before it.
    pub fn load(&self) -> u32 {
        self.atomic().load(Ordering::Acquire)
    }

    /// Monotonic identity unique to this host word (never reused even if the
    /// driver recycles the same mapped address).
    pub fn identity(&self) -> u64 {
        self.id
    }

    /// The address device work writes and waits on the word at.
    pub fn device_address(&self) -> u64 {
        self.mapped.device
    }

    /// The host pointer of the pinned 4-byte word.
    pub fn host_pointer(&self) -> *const u8 {
        self.mapped.host().cast_const()
    }
}

/// Device timestamps at marks of work on the device's stream: an event per
/// mark, recorded as the stream passes it ([`DirectBatch::stamp`]) or as a
/// graph's mark node does ([`DirectGraph::sample`]), so the device time
/// between two marks is read once the work has passed both.
pub struct Stamps {
    id: u64,
    events: Vec<Arc<Event>>,
}

impl Stamps {
    /// The stamps of `marks` marks on `device`.
    pub fn new(device: &Device, marks: usize) -> Result<Self, ExecutionError> {
        let events = (0..marks)
            .map(|_| Event::stamp(device.context()).map(Arc::new).map_err(submission))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            id: NEXT_STAMPS_ID.fetch_add(1, Ordering::Relaxed),
            events,
        })
    }

    /// Monotonic identity of these stamps: never reused even if the driver
    /// recycles the same `CUevent` handle.
    pub fn identity(&self) -> u64 {
        self.id
    }

    /// The device seconds from mark `from` to mark `to`, once the stream has
    /// passed `to` (waited for here).
    pub fn seconds(&self, from: usize, to: usize) -> Result<f64, ExecutionError> {
        self.events[to].synchronize().map_err(submission)?;
        Event::elapsed_ns(&self.events[from], &self.events[to])
            .map(|nanoseconds| nanoseconds / 1e9)
            .map_err(submission)
    }
}

/// Launches issued in order on one of the device's native streams. The
/// stream orders each launch after the previous one's writes.
pub struct DirectBatch {
    /// True once device work has been enqueued on `stream` and not yet handed
    /// off to a [`DirectSubmission`] or disarmed via [`Self::disarm`].
    fence_armed: bool,
    device: Device,
    stream: Arc<driver::Stream>,
    /// Start event recorded before the batch's work when timing is observed;
    /// `None` for unobserved production batches.
    start: Option<Event>,
    /// Whether `start` has been recorded on `stream` (always `true` when
    /// `start` is `None`). Deferred until the first work-issuing call (or
    /// `end()` for an empty batch) so leading `follow` / `follow_event` waits
    /// (`cuStreamWaitEvent`) are excluded from `DirectSubmission::device_seconds()`.
    started: bool,
    /// For a timed batch, per `launch` call, the event recorded just before
    /// the launch (absent for an empty launch).
    marks: Option<Vec<Option<Event>>>,
    /// Graph executables replayed in this batch, transferred to
    /// [`DirectSubmission`] so every `CUgraphExec` outlives its in-flight
    /// execution (or is quarantined on an unfenced failure).
    replayed: Vec<Arc<GraphExecOwner>>,
    /// Loaded module and external-kernel owners referenced by direct launches,
    /// external ops, or rebound graph replays in this batch, transferred to
    /// [`DirectSubmission`] (or quarantined on an unfenced failure).
    retained_owners: Vec<Arc<dyn std::any::Any + Send + Sync>>,
    /// Cross-stream `PooledEvent`s waited on via `cuStreamWaitEvent` by this
    /// batch; transferred to [`DirectSubmission`] so no waited `CUevent` can
    /// return to `EventPool` and be re-recorded by another stream while this
    /// stream still has an unexecuted `cuStreamWaitEvent` in its queue.
    waited: Vec<Arc<PooledEvent>>,
    /// Active host-gated flight permit acquired for direct (non-graphed)
    /// launches that park on a host signal in this batch; deferred onto the
    /// batch's end event on [`Self::end`].
    host_gated: Option<driver::HostGatedFlightGuard>,
    /// True once this batch has issued or been marked for any host-gated work
    /// (direct `wait_word`, external wait, or replayed `graph.is_host_gated()`),
    /// persisting even after per-op/per-replay `self.host_gated` guards are
    /// deferred onto stream events so commit/abandon/drop never calls
    /// `stream.synchronize()` behind a parked graph.
    has_host_gated_work: bool,
}

/// Only a completed stream can independently prove a failed event's
/// prefix drained. A parked stream must never be synchronized here.
fn gate_completion(
    event: Result<bool, DriverError>,
    stream: impl FnOnce() -> Result<bool, DriverError>,
) -> Result<bool, DriverError> {
    event.or_else(|error| {
        if matches!(stream(), Ok(true)) {
            tracing::warn!("CUDA host gate event failed after stream drained: {error}");
            Ok(true)
        } else {
            Err(error)
        }
    })
}

fn track_gate(
    guard: driver::HostGatedFlightGuard,
    stream: &Arc<driver::Stream>,
    event: impl Fn() -> Result<bool, DriverError> + Send + 'static,
) -> Result<(), DriverError> {
    let stream = Arc::clone(stream);
    guard.release_when(move || gate_completion(event(), || stream.query()))
}

fn quarantine_timing(start: Option<Event>, marks: Option<Vec<Option<Event>>>) {
    if start.is_some() || marks.is_some() {
        quarantine_owners([Arc::new((start, marks)) as Arc<dyn std::any::Any + Send + Sync>]);
    }
}

/// A batch without waits may be behind another caller's gated work.
/// A completed stream needs no exclusion. Otherwise take a nonblocking
/// memory permit before synchronizing so a new gate cannot race the wait.
fn drain_failed_prefix<G>(
    complete: impl FnOnce() -> bool,
    exclude: impl FnOnce() -> Result<Option<G>, ExecutionError>,
    synchronize: impl FnOnce() -> Result<(), ExecutionError>,
) -> Result<(), ExecutionError> {
    if complete() {
        return Ok(());
    }
    let _guard = exclude()?.ok_or_else(|| ExecutionError::SynchronizationFailed(
        "CUDA prefix cannot drain behind a gate or memory change".into(),
    ))?;
    synchronize()
}

impl Drop for DirectBatch {
    fn drop(&mut self) {
        // A lost retirement proof retains every owner even on unwind.
        let _ = self.retire_prefix();
    }
}

impl DirectBatch {
    fn drain_failed_stream(&self) -> Result<(), ExecutionError> {
        drain_failed_prefix(
            || matches!(self.stream.query(), Ok(true)),
            || self.device.try_drain_host_gated_flights(),
            || self.stream.synchronize().map_err(submission),
        )
    }

    /// The collective coordinator cannot safely release the start gate.
    /// Wake memory writers and reject future work on this primary context.
    /// Device execution can still reference every owner held by the batch,
    /// so neither ordinary Drop nor an attempted stream drain is safe.
    pub fn quarantine_host_gate(self, cause: &str) {
        self.device.context().quarantine_host_gate(cause);
        std::mem::forget(self);
    }

    /// Discard a failed encoding and prove its issued prefix retired.
    /// If no proof is available, retain the batch's in-flight owners.
    pub fn retire_abandoned(mut self) -> Result<(), ExecutionError> {
        self.retire_prefix()
    }

    fn retire_prefix(&mut self) -> Result<(), ExecutionError> {
        if !std::mem::take(&mut self.fence_armed) {
            return Ok(());
        }
        let result = if self.has_host_gated_work {
            Err(ExecutionError::SynchronizationFailed("host-gated CUDA batch abandoned".into()))
        } else {
            self.drain_failed_stream()
        };
        if let Err(error) = result {
            quarantine_timing(self.start.take(), self.marks.take());
            quarantine_execs(std::mem::take(&mut self.replayed));
            quarantine_owners(std::mem::take(&mut self.retained_owners));
            drop(self.host_gated.take());
            if !self.waited.is_empty() {
                std::mem::forget(std::mem::take(&mut self.waited));
            }
            return Err(error.unfenced());
        }
        Ok(())
    }

    /// An observed batch on native stream `stream`: records timed `start` and
    /// `end` events so `device_seconds` and `device_interval` can be read.
    pub fn new(device: &Device, stream: crate::NativeStream) -> Result<Self, ExecutionError> {
        let stream = device.native_stream(stream).clone();
        let start = device
            .event_pool()
            .acquire_timed(device.context())
            .map_err(submission)?;
        Ok(Self {
            fence_armed: false,
            device: device.clone(),
            stream,
            start: Some(start),
            started: false,
            marks: None,
            replayed: Vec::new(),
            retained_owners: Vec::new(),
            waited: Vec::new(),
            host_gated: None,
            has_host_gated_work: false,
        })
    }

    /// An unobserved production batch on native stream `stream`: omits the
    /// `start` event and uses a pooled `CU_EVENT_DISABLE_TIMING` `end` event.
    pub fn unobserved(device: &Device, stream: crate::NativeStream) -> Result<Self, ExecutionError> {
        let stream = device.native_stream(stream).clone();
        Ok(Self {
            fence_armed: false,
            device: device.clone(),
            stream,
            start: None,
            started: true,
            marks: None,
            replayed: Vec::new(),
            retained_owners: Vec::new(),
            waited: Vec::new(),
            host_gated: None,
            has_host_gated_work: false,
        })
    }

    /// An unobserved batch targeting an explicit caller-owned CUDA `stream`
    /// (e.g. a [`crate::transfer::TransferQueue`]'s stream) whose completion is
    /// tracked by the caller's own stream fence/signal.
    pub(crate) fn on_stream(device: &Device, stream: Arc<driver::Stream>) -> Self {
        Self {
            fence_armed: false,
            device: device.clone(),
            stream,
            start: None,
            started: true,
            marks: None,
            replayed: Vec::new(),
            retained_owners: Vec::new(),
            waited: Vec::new(),
            host_gated: None,
            has_host_gated_work: false,
        }
    }

    /// Disarm the drop fence once all launches have been enqueued onto a
    /// caller-owned stream whose lifetime and completion fence are managed
    /// externally (e.g. `TransferQueue`), returning all retained graph and
    /// module owners for the caller to hold until stream completion.
    pub fn disarm(mut self) -> Vec<Arc<dyn std::any::Any + Send + Sync>> {
        assert!(
            !self.has_host_gated_work && self.host_gated.is_none(),
            "DirectBatch::disarm precondition: stream-owned batches cannot contain host-gated work"
        );
        assert!(
            self.waited.is_empty(),
            "DirectBatch::disarm cannot discard retained cross-stream waits"
        );
        self.fence_armed = false;
        let mut owners = std::mem::take(&mut self.retained_owners);
        owners.extend(
            std::mem::take(&mut self.replayed)
                .into_iter()
                .map(|exec| exec as Arc<dyn std::any::Any + Send + Sync>),
        );
        owners
    }

    fn retain_owner(&mut self, owner: Arc<dyn std::any::Any + Send + Sync>) {
        if !self
            .retained_owners
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &owner))
        {
            self.retained_owners.push(owner);
        }
    }

    /// Acquire a host-gated flight permit for this batch before issuing direct
    /// stream-ordered work that waits on a host signal (such as an in-kernel
    /// spinning park).
    fn reserve_host_gate(&mut self) -> Result<(), ExecutionError> {
        if self.host_gated.is_none() {
            self.host_gated = Some(self.device.begin_host_gated_flight().map_err(submission)?);
        }
        Ok(())
    }

    fn issued_host_gate(&mut self) {
        self.host_gated.as_mut().expect("a wait reserves its permit before issue").issued();
        self.has_host_gated_work = true;
        self.fence_armed = true;
    }

    // Obtain the per-wait event before parking the stream. A preceding
    // external wait already holds a permit through the batch end.
    fn prepare_gate(&mut self) -> Result<Option<PooledEvent>, ExecutionError> {
        if self.host_gated.is_some() {
            return Ok(None);
        }
        let done = self.device.event_pool().acquire_stream_sync(self.stream.context()).map_err(submission)?;
        self.reserve_host_gate()?;
        Ok(Some(done))
    }

    fn flush_gate(&mut self, done: Option<PooledEvent>) -> Result<(), ExecutionError> {
        // WDDM must see the wait before any caller spins on a later signal.
        let result = done.as_ref().map_or(Ok(()), |event| event.record(&self.stream))
            .and_then(|()| self.stream.flush_submission());
        if let Err(error) = result {
            // Do not leave a memory writer waiting for a batch whose caller
            // may itself need to unwind allocations before dropping it.
            drop(self.host_gated.take());
            return Err(submission(error).unfenced());
        }
        if let Some(done) = done {
            let guard = self.host_gated.take().expect("issued wait owns its gate");
            track_gate(guard, &self.stream, move || done.query()).map_err(|error| submission(error).unfenced())?;
        }
        Ok(())
    }

    /// Whether this batch has issued any host-gated work
    /// (direct `wait_word`, external wait, or replayed `DirectGraph` with
    /// `is_host_gated() == true`). Callers MUST use `commit_no_sync` /
    /// `abandon_no_sync` when this returns `true`.
    pub fn is_host_gated(&self) -> bool {
        self.has_host_gated_work
    }
    /// Record `self.start` on `self.stream` immediately before the batch's
    /// first work-issuing call, so upstream `follow` / `follow_event` waits
    /// precede `start` and are not billed into `device_seconds()`.
    fn ensure_started(&mut self) -> Result<(), ExecutionError> {
        if !self.started {
            if let Some(ref start) = self.start {
                start.record(&self.stream).map_err(submission)?;
                self.fence_armed = true;
            }
            self.started = true;
        }
        Ok(())
    }

    /// A measurement batch that records an event before every launch, so
    /// each launch's device interval is known. The events add stream work;
    /// a timed batch attributes time but does not measure production.
    pub fn timed(device: &Device, stream: crate::NativeStream) -> Result<Self, ExecutionError> {
        let mut batch = Self::new(device, stream)?;
        batch.marks = Some(Vec::new());
        Ok(batch)
    }

    /// The batch's following work waits until `other`, issued on
    /// another of the device's streams, has completed (`cuStreamWaitEvent`
    /// on its end event): device work, waiting for no host.
    pub fn follow(&mut self, other: &DirectSubmission) -> Result<(), ExecutionError> {
        self.follow_event(&other.end)
    }

    /// The batch's following work waits until `event`, recorded on another
    /// stream of the same context (e.g. a `TransferQueue` copy stream), has
    /// completed (`cuStreamWaitEvent`): device work, waiting for no host.
    ///
    /// Retains a clone of `event` until this batch's own stream submission
    /// completes so `EventPool` cannot recycle and re-record the `CUevent`
    /// while `self.stream` still has a pending `cuStreamWaitEvent` on it.
    pub fn follow_event(&mut self, event: &Arc<PooledEvent>) -> Result<(), ExecutionError> {
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        // SAFETY: the stream and the event are this context's, and the event
        // was recorded on its producing stream before this call.
        let status = unsafe { context.enqueue().stream_wait_event(self.stream.raw(), event.raw()) };
        context.driver.check(status, "cross-stream wait").map_err(submission)?;
        self.waited.push(Arc::clone(event));
        self.fence_armed = true;
        Ok(())
    }

    /// Record a launch that does no device work (inactive, or an empty
    /// grid): nothing is issued, and a timed batch keeps its place with no
    /// interval.
    pub fn skip(&mut self) {
        if let Some(marks) = &mut self.marks {
            marks.push(None);
        }
    }

    pub fn launch(&mut self, launch: &DirectLaunch<'_>) -> Result<(), ExecutionError> {
        if launch.is_empty() {
            self.skip();
            return Ok(());
        }
        let mut formed = FormedLaunch::form(&self.device, launch, true)?;
        self.ensure_started()?;
        if let Some(marks) = &mut self.marks {
            let mark = self
                .device
                .event_pool()
                .acquire_timed(self.device.context())
                .map_err(submission)?;
            mark.record(&self.stream).map_err(submission)?;
            marks.push(Some(mark));
        }
        let mut parameters = formed.parameters();
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        let issue = context.enqueue();
        let driver = &context.driver;
        let status = unsafe {
            issue.launch(
                false,
                formed.function,
                formed.grid,
                formed.block,
                formed.shared_bytes,
                self.stream.raw(),
                parameters.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        driver
            .check(status, "native kernel launch")
            .map_err(submission)?;
        drop(_current);
        self.retain_owner(Arc::clone(&launch.module.module) as Arc<dyn std::any::Any + Send + Sync>);
        self.fence_armed = true;
        Ok(())
    }

    /// Copy `bytes` bytes of the device's memory at `source` to
    /// `destination` in stream order (`cuMemcpyDtoDAsync`): after the
    /// stream's preceding work, before its following work, waiting for no
    /// host.
    pub fn copy(&mut self, destination: u64, source: u64, bytes: u64) -> Result<(), ExecutionError> {
        if bytes == 0 {
            return Ok(());
        }
        let count = usize::try_from(bytes)
            .map_err(|_| ExecutionError::SubmissionFailed("a device copy exceeds the host's address space".into()))?;
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        // SAFETY: both ranges lie in live device allocations of this
        // context, which the caller keeps until the batch completes.
        let status = unsafe { context.enqueue().memcpy_device_async(destination, source, count, self.stream.raw()) };
        context.driver.check(status, "device copy").map_err(submission)?;
        self.fence_armed = true;
        Ok(())
    }

    /// Copy `bytes` bytes of pinned host memory at `source` to device memory
    /// at `destination` in stream order (`cuMemcpyHtoDAsync`): after the
    /// stream's preceding work, before its following work, waiting for no
    /// host.
    ///
    /// # Safety
    /// `source` must point to at least `bytes` bytes of live pinned host
    /// memory mapped in this context, and `destination` must lie in a live
    /// device allocation of this context, both kept alive until the batch
    /// completes.
    pub unsafe fn upload(&mut self, destination: u64, source: *const u8, bytes: u64) -> Result<(), ExecutionError> {
        if bytes == 0 {
            return Ok(());
        }
        let count = usize::try_from(bytes)
            .map_err(|_| ExecutionError::SubmissionFailed("a host upload exceeds the host's address space".into()))?;
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        // SAFETY: caller upholds live pinned host `source` and device
        // `destination` for `count` bytes until the batch completes.
        let status = unsafe { context.enqueue().upload_async(destination, source.cast(), count, self.stream.raw()) };
        context.driver.check(status, "host-to-device copy").map_err(submission)?;
        self.fence_armed = true;
        Ok(())
    }

    /// Set the 8-byte-aligned word of the device's memory at `destination`
    /// to `value` in stream order, as two `cuMemsetD32Async` of its halves
    /// carrying the value in the call: no work of the stream runs between
    /// them, and work of another stream that reads the word orders after
    /// the batch, so no reader sees it half written.
    pub fn write_u64(&mut self, destination: u64, value: u64) -> Result<(), ExecutionError> {
        if destination % 8 != 0 {
            return Err(ExecutionError::SubmissionFailed("a device word is not 8-byte aligned".into()));
        }
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        for (offset, half) in [(0, value as u32), (4, (value >> 32) as u32)] {
            // SAFETY: a word of a live device allocation of this context.
            let status = unsafe { context.enqueue().memset_d32_async(destination + offset, half, 1, self.stream.raw()) };
            context.driver.check(status, "device word write").map_err(submission)?;
            self.fence_armed = true;
        }
        Ok(())
    }

    /// Stamp mark `mark` of `stamps` once the stream's preceding work
    /// completes ([`Stamps`]).
    pub fn stamp(&mut self, stamps: &Stamps, mark: usize) -> Result<(), ExecutionError> {
        self.ensure_started()?;
        stamps.events[mark].record(&self.stream).map_err(submission)?;
        self.fence_armed = true;
        Ok(())
    }

    /// The stream's following work waits until `word` reaches `value`
    /// (`cuStreamWaitValue32`, compared cyclically: `word - value` as I32
    /// at least 0): the host gate.
    pub fn wait_word(&mut self, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        // Acquire the device's host-gated flight permit BEFORE issuing
        // `cuStreamWaitValue32`, and track flight completion with a pooled
        // `CU_EVENT_DISABLE_TIMING` event (`cuEventQuery`) instead of
        // `cuLaunchHostFunc` (which takes the driver context write-lock and can
        // deadlock on WDDM). This prevents any concurrent
        // `Context::changing_memory()` call (`cuMemRelease` / `cuMemFree` /
        // `cuGraphInstantiate`) from deadlocking against `DecodeReactor` while
        // the compute stream is parked on `word`.
        //
        // If `self.host_gated` is already held (via an external wait), it
        // already guards the entire batch through `DirectBatch::end()`, so we
        // skip acquiring a redundant permit and deferred event.
        let done = self.prepare_gate()?;
        if let Err(err) = self.word_operation(
            word,
            value,
            driver::WordOperation::Wait.flags(),
            |issue, stream, address, value, flags| unsafe {
                issue.wait_value_32(stream, address, value, flags)
            },
        ) {
            if done.is_some() {
                self.host_gated = None;
            }
            return Err(err);
        }
        self.issued_host_gate();
        self.flush_gate(done)
    }

    /// `word` becomes `value` once the stream's preceding work completes,
    /// its writes visible first (`cuStreamWriteValue32` with its memory
    /// barrier).
    pub fn write_word(&mut self, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        self.word_operation(word, value, driver::WordOperation::Write.flags(), |issue, stream, address, value, flags| unsafe {
            issue.write_value_32(stream, address, value, flags)
        })?;
        self.stream.flush_submission().map_err(submission)
    }

    fn word_operation(
        &mut self,
        word: &HostWord,
        value: u32,
        flags: u32,
        operation: impl FnOnce(&crate::enqueue::Enqueue, Handle, u64, u32, std::ffi::c_uint) -> Option<std::ffi::c_int>,
    ) -> Result<(), ExecutionError> {
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        let status = operation(context.enqueue(), self.stream.raw(), word.mapped.device, value, flags)
            .ok_or_else(|| {
                ExecutionError::SubmissionFailed(
                    "the CUDA driver predates driver API 11.7 stream memory operations".into(),
                )
            })?;
        context
            .driver
            .check(status, "stream memory operation")
            .map_err(submission)?;
        self.fence_armed = true;
        Ok(())
    }

    /// Issue an external CUDA operation (`BatchMemOp` or raw `Kernel`) directly
    /// onto this batch's stream (used by the direct-launch fallback path).
    pub fn external_op(&mut self, op: &DirectExternalOp) -> Result<(), ExecutionError> {
        let host_gated = op.is_host_gated();
        if host_gated {
            self.reserve_host_gate()?;
        }
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        let mut kernel_owner: Option<Arc<dyn std::any::Any + Send + Sync>> = None;
        match &op.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                if ops.is_empty() {
                    return Ok(());
                }
                crate::peer::enqueue_memory_ops(context, self.stream.raw(), ops, |kind| {
                    self.fence_armed = true;
                    if kind.is_wait() {
                        self.host_gated.as_mut().expect("wait permit").issued();
                        self.has_host_gated_work = true;
                    }
                }).map_err(submission)?;
            }
            DirectExternalOpInner::Kernel {
                function,
                _owner,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                let mut params = DirectExternalOp::kernel_param_ptrs(param_bytes, param_offsets)?;
                let status = unsafe {
                    context.enqueue().launch(
                        false,
                        function.raw(),
                        *grid,
                        *block,
                        *shared_bytes,
                        self.stream.raw(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                };
                context
                    .driver
                    .check(status, "external kernel launch")
                    .map_err(submission)?;
                kernel_owner = Some(Arc::clone(_owner));
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                if *bytes > 0 {
                    let status = unsafe {
                        context
                            .enqueue()
                            .download_async((*dst_host as *mut u8).cast(), *src_dev, *bytes, self.stream.raw())
                    };
                    context
                        .driver
                        .check(status, "external memcpy DtoH")
                        .map_err(submission)?;
                }
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                if *bytes > 0 {
                    let status = unsafe {
                        context.enqueue().upload_async(
                            *dst_dev,
                            (*src_host as *const u8).cast(),
                            *bytes,
                            self.stream.raw(),
                        )
                    };
                    context
                        .driver
                        .check(status, "external memcpy HtoD")
                        .map_err(submission)?;
                }
            }
        }
        drop(_current);
        if host_gated {
            self.issued_host_gate();
        }
        if let Some(owner) = kernel_owner {
            self.retain_owner(owner);
        }
        self.fence_armed = true;
        Ok(())
    }

    /// Queue every launch of `graph`, in its order, and behind each of its
    /// writes of a word the wake of that word's waiters, as the write lands
    /// ([`DirectGraphBuilder::write_word`]), not as the graph ends. A timed
    /// batch launches individually instead, so it never replays.
    pub fn replay(&mut self, graph: &DirectGraph) -> Result<(), ExecutionError> {
        assert!(
            self.marks.is_none(),
            "DirectBatch::replay precondition: a timed batch times each launch"
        );
        self.ensure_started()?;
        // Acquire the device's host-gated flight permit AFTER `replays.replay`
        // has finished any lazy `Graph::instantiate` / `GraphExec::drop`
        // (`Context::changing_memory()`), and immediately BEFORE launching a
        // graph containing a host-gated wait (`WordKind::Wait` or an in-kernel
        // spinning `TimelineNode::Park`). When `self.host_gated` is already
        // held for this batch, it covers this replay through `end()`, so skip
        // acquiring a redundant permit while still flushing immediately.
        let is_host_gated = graph.is_host_gated();
        let done = if is_host_gated { self.prepare_gate()? } else { None };
        let launch = graph_launch_attempt(graph.exec.raw().launch_attempt(&self.stream));
        if let Err(error) = launch.as_ref() {
            if !error.is_unfenced() {
                if done.is_some() {
                    self.host_gated = None;
                }
                return launch;
            }
        }
        if is_host_gated {
            self.issued_host_gate();
        }
        if !self
            .replayed
            .iter()
            .any(|replayed| Arc::ptr_eq(replayed, &graph.exec))
        {
            self.replayed.push(graph.exec.clone());
        }
        if let Some(owners) = graph.rebound_owners() {
            self.retain_owner(Arc::clone(owners) as Arc<dyn std::any::Any + Send + Sync>);
        }
        self.fence_armed = true;
        if let Err(error) = launch {
            // The graph may be parked. Retain its permit and executable
            // before reporting uncertainty to a rank coordinator.
            if is_host_gated {
                self.device.context().quarantine_host_gate(&error.to_string());
            }
            return Err(error);
        }
        let launched = graph.launched.record(&self.stream).map_err(submission);
        if is_host_gated {
            // Even if graph bookkeeping failed, the wait was enqueued.
            self.flush_gate(done)?;
        }
        launched.map_err(ExecutionError::unfenced)
    }

    /// Record completion without waiting.
    pub fn commit(self) -> Result<DirectSubmission, ExecutionError> {
        self.end(true)
    }

    /// Record completion without waiting, and NEVER call `stream.synchronize()`
    /// if post-launch event recording fails (used for whole-step sequences
    /// parked on a cross-rank host `start_gate` that the coordinator has not
    /// released yet).
    pub fn commit_no_sync(self) -> Result<DirectSubmission, ExecutionError> {
        self.end(false)
    }

    /// End a batch that failed: if any work was issued (`self.started`), it
    /// runs on and the returned `Some(submission)` completes behind it (or
    /// returns the fencing error via [`Self::end`]); if nothing was issued yet,
    /// returns `Ok(None)` so the caller reports an uncommitted failure at once
    /// instead of hiding it behind a deferred completion.
    pub fn abandon(mut self) -> Result<Option<DirectSubmission>, ExecutionError> {
        if !self.started {
            if self.waited.is_empty()
                || (!self.has_host_gated_work && self.drain_failed_stream().is_ok())
            {
                self.fence_armed = false;
            } else {
                self.fence_armed = false;
                std::mem::forget(std::mem::take(&mut self.waited));
            }
            return Ok(None);
        }
        self.marks = None;
        self.end(true).map(Some)
    }

    /// Like [`Self::abandon`], but never synchronizes the stream if event
    /// recording fails (so a worker thread launching a host-gated multi-GPU
    /// sequence never deadlocks waiting on a parked `start_gate`).
    pub fn abandon_no_sync(mut self) -> Result<Option<DirectSubmission>, ExecutionError> {
        if !self.started {
            self.fence_armed = false;
            if !self.waited.is_empty() {
                std::mem::forget(std::mem::take(&mut self.waited));
            }
            return Ok(None);
        }
        self.marks = None;
        self.end(false).map(Some)
    }

    /// Launch a pre-compiled whole-step `DirectGraph` and record its completion
    /// event WITHOUT ever calling `stream.synchronize()` on a post-launch
    /// event-record or flush failure.
    ///
    /// Acquires the completion event *before* `cuGraphLaunch` so any failure
    /// before launch returns [`WholeStepLaunchError::NotSubmitted`]. Once
    /// `cuGraphLaunch` succeeds, any subsequent event-record or flush failure
    /// returns [`WholeStepLaunchError::IssuedUnfenced`] immediately so the
    /// coordinator can abort/quarantine without deadlocking on a parked
    /// `start_gate`.
    pub fn launch_whole_step_no_sync(
        device: &Device,
        stream_kind: crate::NativeStream,
        graph: &DirectGraph,
        after: &[&DirectSubmission],
    ) -> Result<DirectSubmission, WholeStepLaunchError> {
        use WholeStepLaunchError::{IssuedUnfenced, NotSubmitted};
        let mut batch = Self::unobserved(device, stream_kind).map_err(NotSubmitted)?;
        let end = device.event_pool().acquire_sync_pooled(device.context())
            .map_err(|e| NotSubmitted(submission(e)))?;
        for previous in after {
            batch.follow(previous).map_err(NotSubmitted)?;
        }
        // The whole step has exactly one replay. Its reserved completion
        // event can retire the permit without an extra per-wait event.
        if graph.is_host_gated() {
            batch.reserve_host_gate().map_err(NotSubmitted)?;
        }
        if let Err(error) = batch.replay(graph) {
            return Err(if error.is_unfenced() {
                IssuedUnfenced(error)
            } else {
                NotSubmitted(error)
            });
        }
        batch.end_with_event(false, Some(end)).map_err(IssuedUnfenced)
    }

    /// Rebind dynamic Wait/Signal timeline word nodes on `graph` via
    /// `cuGraphExecBatchMemOpNodeSetParams` and then launch the whole-step
    /// graph without synchronizing on post-launch failure.
    ///
    /// Any timeline validation or driver rebind failure returns
    /// [`WholeStepLaunchError::NotSubmitted`] before touching the stream.
    pub fn launch_whole_step_with_timelines_no_sync(
        device: &Device,
        stream_kind: crate::NativeStream,
        graph: &mut DirectGraph,
        bindings: &[DirectTimelineBinding<'_>],
        after: &[&DirectSubmission],
    ) -> Result<DirectSubmission, WholeStepLaunchError> {
        graph
            .bind_timelines(bindings)
            .map_err(WholeStepLaunchError::NotSubmitted)?;
        Self::launch_whole_step_no_sync(
            device,
            stream_kind,
            graph,
            after,
        )
    }

    /// The submission an end event recorded behind every issued launch
    /// completes. When `sync_on_error` is `true` and the event cannot be
    /// recorded, the stream is waited for first; when `false`, the error is
    /// returned immediately without synchronizing (for host-gated multi-GPU
    /// sequences where synchronizing would deadlock on a parked `start_gate`).
    fn end(self, sync_on_error: bool) -> Result<DirectSubmission, ExecutionError> {
        self.end_with_event(sync_on_error, None)
    }

    fn end_with_event(
        mut self,
        sync_on_error: bool,
        reserved: Option<PooledEvent>,
    ) -> Result<DirectSubmission, ExecutionError> {
        self.fence_armed = false;
        let start = self.start.take();
        let started = self.started;
        let marks = self.marks.take();
        let replayed = std::mem::take(&mut self.replayed);
        let retained_owners = std::mem::take(&mut self.retained_owners);
        let waited = std::mem::take(&mut self.waited);
        let mut host_gated = self.host_gated.take();
        let has_host_gated_work = self.has_host_gated_work;
        let end_timed = start.is_some();
        let pool = self.device.event_pool().clone();
        let end = if let Some(end) = reserved {
            Ok(end)
        } else if end_timed {
            pool.acquire_timed_pooled(self.device.context())
        } else {
            pool.acquire_sync_pooled(self.device.context())
        }
        .and_then(|end| {
            if !started {
                if let Some(ref start) = start {
                    start.record(&self.stream)?;
                }
            }
            end.record(&self.stream)
                .and_then(|()| self.stream.flush_submission())
                .inspect_err(|_| end.disable_recycle())?;
            let end = Arc::new(end);
            if let Some(guard) = host_gated.take() {
                let done = Arc::clone(&end);
                track_gate(guard, &self.stream, move || done.query())
                    .inspect_err(|_| end.disable_recycle())?;
            }
            Ok(end)
        });
        match end {
            Ok(end) => {
                Ok(DirectSubmission {
                    pool,
                    start,
                    end,
                    marks,
                    complete: std::sync::atomic::AtomicBool::new(false),
                    replayed,
                    retained_owners,
                    waited: (!waited.is_empty()).then(|| Box::new(Mutex::new(waited))),
                })
            }
            Err(error) => {
                if !sync_on_error || has_host_gated_work {
                    drop(host_gated);
                    if !waited.is_empty() {
                        std::mem::forget(waited);
                    }
                    quarantine_timing(start, marks);
                    quarantine_execs(replayed);
                    quarantine_owners(retained_owners);
                    let error = submission(error);
                    return Err(if started { error.unfenced() } else { error });
                }
                let sync = self.drain_failed_stream();
                Err(match sync {
                    Ok(()) => {
                        drop(host_gated);
                        drop(waited);
                        submission(error)
                    }
                    Err(waited_err) => {
                        // Stream could not be fenced or synchronized: quarantine
                        // replayed graph executables, module owners, waited events,
                        // and any issued gate so none are released while
                        // unfenced work may still execute.
                        drop(host_gated);
                        if !waited.is_empty() {
                            std::mem::forget(waited);
                        }
                        quarantine_timing(start, marks);
                        quarantine_execs(replayed);
                        quarantine_owners(retained_owners);
                        ExecutionError::IssueAndCompletionFailed {
                            issue: Box::new(submission(error)),
                            completion: Box::new(waited_err.unfenced()),
                        }
                    }
                })
            }
        }
    }
}

fn graph_launch_attempt(
    result: Result<Result<(), DriverError>, DriverError>,
) -> Result<(), ExecutionError> {
    result.map_err(submission)?.map_err(|error| submission(error).unfenced())
}

/// Outcome of [`DirectBatch::launch_whole_step_no_sync`].
#[derive(Debug)]
pub enum WholeStepLaunchError {
    /// Failed before calling `cuGraphLaunch`. The graph was not submitted.
    NotSubmitted(ExecutionError),
    /// Launch or a later completion operation failed. The caller must treat the
    /// launch as `Uncertain` and retain all graph/backing resources across `Drop`.
    IssuedUnfenced(ExecutionError),
}

/// A completed stream event paired with the host clock time read just after
/// it completed: the origin that places device events on the host timeline.
pub struct TimelineAnchor {
    event: Event,
    host_seconds: f64,
}

// See `DirectSubmission`.
unsafe impl Send for TimelineAnchor {}
unsafe impl Sync for TimelineAnchor {}

impl TimelineAnchor {
    /// Record an event on the device's (idle) stream, wait for it, and read
    /// `host_clock`. The pairing error is the synchronization latency.
    pub fn record(
        device: &Device,
        host_clock: impl FnOnce() -> f64,
    ) -> Result<Self, ExecutionError> {
        let event = Event::new(device.context()).map_err(submission)?;
        event.record(device.stream()).map_err(submission)?;
        event.synchronize().map_err(submission)?;
        Ok(Self {
            event,
            host_seconds: host_clock(),
        })
    }

    fn place(&self, event: &Event) -> Result<f64, ExecutionError> {
        Event::elapsed_ns(&self.event, event)
            .map(|nanoseconds| self.host_seconds + nanoseconds / 1e9)
            .map_err(submission)
    }
}

/// Issued direct launches, observed through their completion event.
pub struct DirectSubmission {
    pool: Arc<crate::executor::EventPool>,
    start: Option<Event>,
    /// Shared pooled end event; recycled into `pool` only once both this
    /// submission AND every downstream stream waiting on it via
    /// `cuStreamWaitEvent` have completed.
    end: Arc<PooledEvent>,
    marks: Option<Vec<Option<Event>>>,
    /// The work was seen complete, which it stays: no later look asks the
    /// driver, whose event calls serialize with every other thread's.
    complete: std::sync::atomic::AtomicBool,
    /// Replayed CUDA graph executables retained until `end` completes (or
    /// quarantined if `end.synchronize()` fails on drop).
    replayed: Vec<Arc<GraphExecOwner>>,
    /// Loaded module and external-kernel owners retained until `end` completes
    /// (declared after `replayed` so `GraphExecOwner` drops before its modules).
    retained_owners: Vec<Arc<dyn std::any::Any + Send + Sync>>,
    /// Cross-stream `PooledEvent`s waited on via `cuStreamWaitEvent`; cleared
    /// as soon as this submission completes (or quarantined on drop failure).
    waited: Option<Box<Mutex<Vec<Arc<PooledEvent>>>>>,
}

// Events are driver objects usable from any thread with their context made
// current, which every method does.
unsafe impl Send for DirectSubmission {}
unsafe impl Sync for DirectSubmission {}

impl DirectSubmission {
    fn end(&self) -> &Event {
        &self.end
    }

    fn release_waited(&self) {
        if let Some(waited) = &self.waited {
            let drained = std::mem::take(&mut *waited.lock().expect("DirectSubmission waited lock"));
            drop(drained);
        }
    }

    /// Completion event recorded at the end of this submission, for cross-stream
    /// `cuStreamWaitEvent` synchronization (`Compute -> Transfer` / `Compute -> Compute`).
    pub fn completion_event(&self) -> &Event {
        self.end()
    }

    /// Owned handle to this submission's pooled completion event so downstream
    /// `cuStreamWaitEvent` waiters keep the `CUevent` out of `EventPool` until
    /// the waiting stream submission completes.
    pub fn completion_event_arc(&self) -> Arc<PooledEvent> {
        Arc::clone(&self.end)
    }

    /// Only a successful event observation proves that the work ended.
    /// Even entering the context can fail before a query or wait runs.
    pub fn completed(&self) -> Result<bool, ExecutionError> {
        use std::sync::atomic::Ordering::Relaxed;
        if self.complete.load(Relaxed) {
            return Ok(true);
        }
        let complete = self.end().query().map_err(|error| submission(error).unfenced())?;
        if complete {
            if !self.complete.swap(true, Ordering::AcqRel) {
                self.release_waited();
            }
        }
        Ok(complete)
    }

    /// Wait for the same event as the nonblocking observer.
    pub fn finish(&self) -> Result<(), ExecutionError> {
        if !self.complete.load(std::sync::atomic::Ordering::Relaxed) {
            self.end().synchronize().map_err(|error| submission(error).unfenced())?;
            if !self.complete.swap(true, Ordering::AcqRel) {
                self.release_waited();
            }
        }
        Ok(())
    }

    /// Device execution time between the batch's start and end events.
    pub fn device_seconds(&self) -> Result<f64, ExecutionError> {
        let start = self.start.as_ref().ok_or_else(|| {
            ExecutionError::SubmissionFailed("submission was not observed for device timing".into())
        })?;
        Event::elapsed_ns(start, self.end())
            .map(|nanoseconds| nanoseconds / 1e9)
            .map_err(submission)
    }

    /// The completed batch's device interval on the anchor's host clock.
    pub fn device_interval(&self, anchor: &TimelineAnchor) -> Result<(f64, f64), ExecutionError> {
        let start = self.start.as_ref().ok_or_else(|| {
            ExecutionError::SubmissionFailed("submission was not observed for device timing".into())
        })?;
        Ok((anchor.place(start)?, anchor.place(self.end())?))
    }

    /// For a timed batch, each `launch` call's device interval on the
    /// anchor's host clock, in launch order (`None` for an empty launch). A
    /// launch ends where the next recorded launch (or the batch) ends.
    /// `None` for a production batch. Call after completion.
    pub fn launch_intervals(
        &self,
        anchor: &TimelineAnchor,
    ) -> Result<Option<Vec<Option<(f64, f64)>>>, ExecutionError> {
        let Some(marks) = &self.marks else {
            return Ok(None);
        };
        let mut intervals = Vec::with_capacity(marks.len());
        for (index, mark) in marks.iter().enumerate() {
            let Some(mark) = mark else {
                intervals.push(None);
                continue;
            };
            let end = marks[index + 1..]
                .iter()
                .flatten()
                .next()
                .unwrap_or_else(|| self.end());
            intervals.push(Some((anchor.place(mark)?, anchor.place(end)?)));
        }
        Ok(Some(intervals))
    }
}

impl Drop for DirectSubmission {
    fn drop(&mut self) {
        let completed = if self.complete.load(Ordering::Relaxed) {
            true
        } else {
            self.end.synchronize().is_ok()
        };
        if !completed {
            self.end.disable_recycle();
            quarantine_execs(std::mem::take(&mut self.replayed));
            quarantine_owners(std::mem::take(&mut self.retained_owners));
            if let Some(waited) = self.waited.take() {
                std::mem::forget(waited);
            }
        } else {
            self.release_waited();
            if let Some(start) = self.start.take() {
                self.pool.release_timed(start);
            }
            if let Some(marks) = self.marks.take() {
                for mark in marks.into_iter().flatten() {
                    self.pool.release_timed(mark);
                }
            }
        }
    }
}

fn graph_driver_error(
    required: u64,
    reading: impl FnOnce() -> seismic_native_target::errors::RefusalReading,
    error: driver::DriverError,
) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else if error.code == crate::executor::OUT_OF_MEMORY {
        ExecutionError::DeviceRefused { required, reading: reading() }
    } else {
        submission(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_lifecycle_launch_refusal_ends_at_driver_call() {
        let fault = || DriverError { operation: "launch", code: 700, description: "fault".into() };
        assert!(!graph_launch_attempt(Err(fault())).unwrap_err().is_unfenced());
        assert!(graph_launch_attempt(Ok(Err(fault()))).unwrap_err().is_unfenced());
        graph_launch_attempt(Ok(Ok(()))).unwrap();
    }

    #[test]
    fn graph_lifecycle_failed_prefix_never_waits_behind_a_gate() {
        let gate = Mutex::new(());
        let active = gate.lock().unwrap();
        let refused = drain_failed_prefix(
            || false, || Ok(gate.try_lock().ok()), || panic!("waiting would exclude Fill"),
        );
        assert!(refused.is_err());
        drain_failed_prefix(
            || true, || Ok(gate.try_lock().ok()), || panic!("already complete"),
        ).unwrap();
        drop(active);
        drain_failed_prefix(|| false, || Ok(gate.try_lock().ok()), || {
            assert!(gate.try_lock().is_err(), "a gate could race synchronization");
            Ok(())
        }).unwrap();
        assert!(gate.try_lock().is_ok());
    }

    #[test]
    fn memory_gate_query_requires_an_independent_completion_on_error() {
        let error = DriverError { operation: "event query", code: 400, description: "invalid event".into() };
        for complete in [false, true] {
            assert_eq!(gate_completion(Ok(complete), || panic!("unexpected stream query")), Ok(complete));
        }
        assert_eq!(gate_completion(Err(error.clone()), || Ok(true)), Ok(true));
        assert_eq!(gate_completion(Err(error.clone()), || Ok(false)), Err(error.clone()));
        assert_eq!(gate_completion(Err(error.clone()), || Err(error.clone())), Err(error));
    }

    /// Each launch spins (about 0.1 s) before writing `slot + 1` to
    /// `out[slot]`, so a completion not behind it is seen as an unwritten
    /// slot.
    const SOURCE: &str = r#"
struct Words { unsigned long long slot; };
extern "C" __global__ void mark(unsigned int* out, Words words, unsigned int* scalars) {
    long long start = clock64();
    while (clock64() - start < 200000000LL) {}
    out[words.slot] = (unsigned int)words.slot + 1;
}
"#;

    fn graph_device() -> Option<(std::sync::MutexGuard<'static, ()>, crate::OpenedCuda)> {
        let (guard, opened) = crate::test_device()?;
        crate::graph_cost(&opened.service, &crate::test_ptx_programs(&opened)).unwrap();
        Some((guard, opened))
    }

    /// A batch whose third launch fails to form after two were issued is
    /// abandoned into a submission that completes behind both, so the
    /// storage they write is fenced until they finish.
    #[test]
    fn an_abandoned_batch_completes_behind_the_launches_it_issued() {
        let Some((
            _exclusive,
            crate::OpenedCuda {
                service: device,
                info: description,
            },
        )) = crate::test_device()
        else {
            return;
        };
        let capability = description.compute_capability;
        let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
        let cubin =
            crate::nvrtc::compile_cubin_named(SOURCE, "abandon.cu", architecture, &["mark"])
                .unwrap();
        let module =
            DirectModule::load(&device, &cubin.image, &[cubin.lowered_names[0].as_str()]).unwrap();
        let out = device.allocate_mapped(8, &crate::test_entry()).unwrap();
        let scalars = device.allocate_mapped(4, &crate::test_entry()).unwrap();
        let host = out.host_address().unwrap().cast::<u32>();
        // SAFETY: `out` maps 8 bytes the device does not use yet.
        unsafe { host.as_ptr().write_bytes(0, 2) };
        let buffers = [(&out, 0)];
        let words = [0u64.to_le_bytes(), 1u64.to_le_bytes()];
        let launch = |slot: usize, threads: u64| DirectLaunch {
            module: &module,
            function: 0,
            buffers: &buffers,
            words: &words[slot],
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [threads, 1, 1],
            shared_bytes: 0,
        };
        let mut batch = DirectBatch::new(&device, crate::NativeStream::Compute).unwrap();
        batch.launch(&launch(0, 1)).unwrap();
        batch.launch(&launch(1, 1)).unwrap();
        let too_many = module.max_threads_per_block(0) + 1;
        assert!(batch.launch(&launch(0, too_many)).is_err());
        let submission = batch
            .abandon()
            .expect("the launches issued before the failure are fenced")
            .expect("two launches were issued before the failure");
        submission.finish().unwrap();
        // SAFETY: the launches writing `out` have completed.
        let written = unsafe { [host.as_ptr().read_volatile(), host.as_ptr().add(1).read_volatile()] };
        assert_eq!(written, [1, 2]);
    }

    /// `Wake::wait` never holds its lock across `reached`: a predicate that
    /// blocks on another lock held by a thread waiting for `Wake::notify`
    /// (the lock-order cycle between `HostWord::wait`, a driver call, and
    /// CUDA's `cuLaunchHostFunc` callback) must not deadlock.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "a test starts threads of its own"
    )]
    fn wake_notify_does_not_deadlock_with_a_locking_wait_predicate() {
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;
        use std::time::Duration;

        let wake = Arc::new(Wake::new());
        let other = Arc::new(Mutex::new(()));
        let in_reached = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));

        let holder = other.lock().unwrap();
        let waiter = {
            let wake = Arc::clone(&wake);
            let other = Arc::clone(&other);
            let in_reached = Arc::clone(&in_reached);
            let done = Arc::clone(&done);
            std::thread::spawn(move || {
                wake.wait(
                    || {
                        in_reached.store(true, Ordering::Release);
                        let _guard = other.lock().unwrap();
                        done.load(Ordering::Acquire)
                    },
                    Duration::from_secs(2),
                )
            })
        };

        while !in_reached.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // Simulate CUDA's `cuLaunchHostFunc` callback running `Wake::notify`
        // while `holder` still holds `other` (waiting for the callback to
        // complete before releasing `other`).
        let (tx, rx) = mpsc::sync_channel(1);
        let notifier = {
            let wake = Arc::clone(&wake);
            std::thread::spawn(move || {
                wake.notify();
                let _ = tx.send(());
            })
        };
        rx.recv_timeout(Duration::from_secs(2))
            .expect("Wake::notify deadlocked behind Wake::wait's predicate");
        notifier.join().unwrap();

        done.store(true, Ordering::Release);
        drop(holder);
        assert!(waiter.join().unwrap(), "waiter should observe done == true");
    }

    #[test]
    fn graph_driver_error_classifies_oom_device_loss_and_other() {
        use seismic_native_target::errors::{ExecutionError, RefusalReading};

        let oom = super::graph_driver_error(
            128,
            || RefusalReading::Host,
            crate::driver::DriverError {
                operation: "graph kernel node",
                code: crate::executor::OUT_OF_MEMORY,
                description: "out of memory".into(),
            },
        );
        assert!(oom.capacity_refusal().is_some(), "{oom:?}");
        assert!(matches!(
            oom,
            ExecutionError::DeviceRefused { required: 128, reading: RefusalReading::Host }
        ));

        let lost = super::graph_driver_error(
            0,
            || RefusalReading::Host,
            crate::driver::DriverError {
                operation: "graph kernel node",
                code: 700,
                description: "illegal address".into(),
            },
        );
        assert!(matches!(lost, ExecutionError::DeviceLost(_)));

        let other = super::graph_driver_error(
            0,
            || RefusalReading::Host,
            crate::driver::DriverError {
                operation: "graph kernel node",
                code: 1,
                description: "invalid value".into(),
            },
        );
        assert!(matches!(other, ExecutionError::SubmissionFailed(_)));
    }

    /// A `DirectGraph` with a leading host-to-device upload-mirror memcpy node
    /// copies mutated pinned host bytes into device VRAM on every replay,
    /// without rebinding or rebuilding the graph, so kernels reading the VRAM
    /// mirror observe each step's newly written inputs.
    #[test]
    fn graph_upload_mirror_copies_mutated_host_bytes_on_every_replay() {
        const SOURCE: &str = r#"
            struct Words { unsigned long long pad; };
            extern "C" __global__ void copy_u32(
                const unsigned int* __restrict__ src_vram,
                unsigned int* __restrict__ dst_out,
                Words,
                unsigned int*
            ) {
                dst_out[0] = src_vram[0] + 100u;
                dst_out[1] = src_vram[1] + 200u;
            }
        "#;
        let Some((_exclusive, crate::OpenedCuda { service: device, .. })) = graph_device() else {
            return;
        };
        let capability = crate::describe(0).unwrap().compute_capability;
        let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
        let cubin = crate::nvrtc::compile_cubin_named(SOURCE, "upload_mirror.cu", architecture, &["copy_u32"])
            .unwrap();
        let module = DirectModule::load(&device, &cubin.image, &[cubin.lowered_names[0].as_str()]).unwrap();
        let entry = crate::test_entry();

        let host_a = device.allocate_mapped(8, &entry).unwrap();
        let dev_a = device.allocate_device(8, 64, &entry).unwrap();
        let out_a = device.allocate_mapped(8, &entry).unwrap();
        let host_b = device.allocate_mapped(8, &entry).unwrap();
        let dev_b = device.allocate_device(8, 64, &entry).unwrap();
        let out_b = device.allocate_mapped(8, &entry).unwrap();
        let scalars = device.allocate_mapped(4, &entry).unwrap();
        let host_a_ptr = host_a.host_address().unwrap().as_ptr();
        let out_a_ptr = out_a.host_address().unwrap().cast::<u32>().as_ptr();
        let host_b_ptr = host_b.host_address().unwrap().as_ptr();
        let out_b_ptr = out_b.host_address().unwrap().cast::<u32>().as_ptr();

        // Record over placeholder upload, then bind slot A once.
        let buffers_a = [(&dev_a, 0), (&out_a, 0)];
        let buffers_b = [(&dev_b, 0), (&out_b, 0)];
        let words = 0u64.to_le_bytes();
        let launch_a = DirectLaunch {
            module: &module,
            function: 0,
            buffers: &buffers_a,
            words: &words,
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };
        let launch_b = DirectLaunch {
            module: &module,
            function: 0,
            buffers: &buffers_b,
            words: &words,
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };
        let mut builder = DirectGraphBuilder::new(&device).unwrap();
        builder
            .upload(dev_a.pointer(), device.placeholder_word().host_pointer(), 4)
            .unwrap();
        builder.launch(&launch_a, &[], true).unwrap();
        let mut graph = builder.instantiate().unwrap();
        graph
            .bind_upload(dev_a.identity(), dev_a.pointer(), host_a.identity(), host_a_ptr.cast_const(), 8)
            .unwrap();

        // 1) Alternating distinctive payloads on slot A with ZERO graph rebinds.
        for (a, b) in [
            (0x1111_2222u32, 0x3333_4444u32),
            (0xDEAD_BEEFu32, 0xCAFE_BABEu32),
            (0x5555_AAAAu32, 0x9999_6666u32),
        ] {
            // SAFETY: `host_a` maps 8 bytes and no replay is in flight.
            unsafe {
                host_a_ptr.cast::<u32>().write(a);
                host_a_ptr.cast::<u32>().add(1).write(b);
            }
            let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
            batch.replay(&graph).unwrap();
            batch.commit().unwrap().finish().unwrap();
            // SAFETY: replay finished and wrote `out_a`.
            let observed = unsafe { [out_a_ptr.read_volatile(), out_a_ptr.add(1).read_volatile()] };
            assert_eq!(observed, [a.wrapping_add(100), b.wrapping_add(200)]);
        }

        // 2) Rebind the same graph to slot B, replay, then switch back to slot A
        //    with fresh payloads (proving graph/sequence reuse across slots).
        graph
            .bind_upload(dev_b.identity(), dev_b.pointer(), host_b.identity(), host_b_ptr.cast_const(), 8)
            .unwrap();
        graph.bind(&device, 0, &launch_b, true).unwrap();
        unsafe {
            host_b_ptr.cast::<u32>().write(0x0123_4567);
            host_b_ptr.cast::<u32>().add(1).write(0x89AB_CDEF);
        }
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        batch.replay(&graph).unwrap();
        batch.commit().unwrap().finish().unwrap();
        let observed_b = unsafe { [out_b_ptr.read_volatile(), out_b_ptr.add(1).read_volatile()] };
        assert_eq!(observed_b, [0x0123_4567u32.wrapping_add(100), 0x89AB_CDEFu32.wrapping_add(200)]);

        // 3) Back-to-back overlapping replays on two independent graphs (slot A +
        //    slot B) queued without host sync in between.
        let mut builder_b = DirectGraphBuilder::new(&device).unwrap();
        builder_b
            .upload(dev_b.pointer(), host_b_ptr.cast_const(), 8)
            .unwrap();
        builder_b.launch(&launch_b, &[], true).unwrap();
        let graph_b = builder_b.instantiate().unwrap();

        graph
            .bind_upload(dev_a.identity(), dev_a.pointer(), host_a.identity(), host_a_ptr.cast_const(), 8)
            .unwrap();
        graph.bind(&device, 0, &launch_a, true).unwrap();
        unsafe {
            host_a_ptr.cast::<u32>().write(0xAAAA_0001);
            host_a_ptr.cast::<u32>().add(1).write(0xAAAA_0002);
            host_b_ptr.cast::<u32>().write(0xBBBB_0003);
            host_b_ptr.cast::<u32>().add(1).write(0xBBBB_0004);
        }
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        batch.replay(&graph).unwrap();
        batch.replay(&graph_b).unwrap();
        batch.commit().unwrap().finish().unwrap();
        let observed_a = unsafe { [out_a_ptr.read_volatile(), out_a_ptr.add(1).read_volatile()] };
        let observed_b = unsafe { [out_b_ptr.read_volatile(), out_b_ptr.add(1).read_volatile()] };
        assert_eq!(observed_a, [0xAAAA_0001u32.wrapping_add(100), 0xAAAA_0002u32.wrapping_add(200)]);
        assert_eq!(observed_b, [0xBBBB_0003u32.wrapping_add(100), 0xBBBB_0004u32.wrapping_add(200)]);

        // 4) Free slot B, reallocate slot C on the same Entry (forcing
        //    first-fit VA reuse with a fresh `Buffer::identity()`), rebind,
        //    and drop `graph_b` while its submission is still in flight.
        let old_dev_b_id = dev_b.identity();
        let old_host_b_id = host_b.identity();
        drop(launch_b);
        drop(buffers_b);
        drop(dev_b);
        drop(host_b);

        let dev_c = device.allocate_device(8, 64, &entry).unwrap();
        let host_c = device.allocate_mapped(8, &entry).unwrap();
        assert_ne!(dev_c.identity(), old_dev_b_id, "reallocated device buffer must get a fresh identity");
        assert_ne!(host_c.identity(), old_host_b_id, "reallocated host buffer must get a fresh identity");
        let host_c_ptr = host_c.host_address().expect("pinned host C").as_ptr();
        let buffers_c = [(&dev_c, 0u64), (&out_b, 0u64)];
        let launch_c = DirectLaunch {
            module: &module,
            function: 0,
            buffers: &buffers_c,
            words: &words,
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };
        let mut graph_c = {
            let mut builder_c = DirectGraphBuilder::new(&device).unwrap();
            builder_c
                .upload(dev_c.pointer(), host_c_ptr.cast_const(), 8)
                .unwrap();
            builder_c.launch(&launch_c, &[], true).unwrap();
            builder_c.instantiate().unwrap()
        };
        graph_c
            .bind_upload(dev_c.identity(), dev_c.pointer(), host_c.identity(), host_c_ptr.cast_const(), 8)
            .unwrap();
        graph_c.bind(&device, 0, &launch_c, true).unwrap();
        unsafe {
            host_c_ptr.cast::<u32>().write(0xCCCC_0005);
            host_c_ptr.cast::<u32>().add(1).write(0xCCCC_0006);
        }
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        batch.replay(&graph_c).unwrap();
        // Drop `DirectGraph` BEFORE committing/finishing: `DirectSubmission`
        // must keep `GraphExecOwner` alive until GPU completion.
        drop(graph_c);
        drop(graph_b);
        batch.commit().unwrap().finish().unwrap();
        let observed_c = unsafe { [out_b_ptr.read_volatile(), out_b_ptr.add(1).read_volatile()] };
        assert_eq!(observed_c, [0xCCCC_0005u32.wrapping_add(100), 0xCCCC_0006u32.wrapping_add(200)]);
    }

    /// Disabling a previously enabled kernel node via EITHER `bind(..., false)`
    /// OR `disable(node)` must restore its safe initial placeholder parameters
    /// in `CUgraphExec` before disabling, so retiring the previously bound
    /// dynamic buffers and replaying the graph never leaves a freed pointer
    /// inside the executable.
    #[test]
    fn direct_external_op_memcpy_and_dag_token_roundtrip() {
        let mut host = [0u8; 64];
        let dtoh = unsafe { DirectExternalOp::memcpy_dtoh(host.as_mut_ptr(), 0x1000, 64) };
        let htod = unsafe { DirectExternalOp::memcpy_htod(0x2000, host.as_ptr(), 32) };
        assert!(!dtoh.is_host_gated());
        assert!(!htod.is_host_gated());
        assert_ne!(dtoh, htod);
        assert_eq!(dtoh.structure_key(), (3, 1, 0));
        assert_eq!(htod.structure_key(), (4, 1, 0));

        // External CUDA Kernel ops with identical param counts but distinct CUfunction
        // handles MUST produce distinct structure_key() tuples.
        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        let fn_a: PeerFunction = unsafe { std::mem::transmute(0x1000usize as *mut std::ffi::c_void) };
        let fn_b: PeerFunction = unsafe { std::mem::transmute(0x2000usize as *mut std::ffi::c_void) };
        let k_a = unsafe {
            DirectExternalOp::kernel(fn_a, owner.clone(), [1, 1, 1], [32, 1, 1], 0, vec![0u8; 8], vec![0])
        };
        let k_b = unsafe {
            DirectExternalOp::kernel(fn_b, owner, [1, 1, 1], [32, 1, 1], 0, vec![0u8; 8], vec![0])
        };
        assert_eq!(k_a.structure_key(), (2, 1, 0x1000));
        assert_eq!(k_b.structure_key(), (2, 1, 0x2000));
        assert_ne!(k_a.structure_key(), k_b.structure_key());
        let mut words = Vec::new();
        dtoh.encode_binding_words(&mut words);
        htod.encode_binding_words(&mut words);
        assert_eq!(
            words,
            vec![
                3,
                host.as_mut_ptr() as usize as u64,
                0x1000,
                64,
                4,
                0x2000,
                host.as_ptr() as usize as u64,
                32,
            ]
        );
        let t0 = DagToken {
            builder_id: 1,
            id: driver::DagNodeId(0),
        };
        let t1 = DagToken {
            builder_id: 2,
            id: driver::DagNodeId(0),
        };
        assert_ne!(t0, t1);
    }

    #[test]
    fn disabled_kernel_nodes_restore_placeholder_before_retiring_bound_buffer() {
        const SOURCE: &str = r#"
            struct Words { unsigned long long pad; };
            extern "C" __global__ void copy_u32(
                const unsigned int* __restrict__ src_vram,
                unsigned int* __restrict__ dst_out,
                Words,
                unsigned int*
            ) {
                dst_out[0] = src_vram[0] + 100u;
                dst_out[1] = src_vram[1] + 200u;
            }
        "#;
        let Some((_exclusive, crate::OpenedCuda { service: device, .. })) = graph_device() else {
            return;
        };
        let capability = crate::describe(0).unwrap().compute_capability;
        let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
        let cubin = crate::nvrtc::compile_cubin_named(SOURCE, "disabled_node_restore.cu", architecture, &["copy_u32"])
            .unwrap();
        let module = DirectModule::load(&device, &cubin.image, &[cubin.lowered_names[0].as_str()]).unwrap();
        let entry = crate::test_entry();
        let placeholder = device.allocate_device(256, 256, &entry).unwrap();
        let scalars = device.allocate_mapped(4, &entry).unwrap();
        let words = 0u64.to_le_bytes();
        let placeholder_bufs = [(&placeholder, 0u64), (&placeholder, 0u64)];
        let placeholder_launch = DirectLaunch {
            module: &module,
            function: 0,
            buffers: &placeholder_bufs,
            words: &words,
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };
        let mut builder = DirectGraphBuilder::new(&device).unwrap();
        builder.launch(&placeholder_launch, &[], false).unwrap();
        builder.launch(&placeholder_launch, &[0], false).unwrap();
        let mut graph = builder.instantiate().unwrap();

        // Request 1: enable BOTH node 0 and node 1 on dynamic buffers A0, A1.
        let src_a0 = device.allocate_mapped(8, &entry).unwrap();
        let out_a0 = device.allocate_mapped(8, &entry).unwrap();
        let src_a1 = device.allocate_mapped(8, &entry).unwrap();
        let out_a1 = device.allocate_mapped(8, &entry).unwrap();
        unsafe {
            src_a0.host_address().unwrap().cast::<u32>().as_ptr().write(1);
            src_a0.host_address().unwrap().cast::<u32>().as_ptr().add(1).write(2);
            src_a1.host_address().unwrap().cast::<u32>().as_ptr().write(3);
            src_a1.host_address().unwrap().cast::<u32>().as_ptr().add(1).write(4);
        }
        let bufs_a0 = [(&src_a0, 0u64), (&out_a0, 0u64)];
        let bufs_a1 = [(&src_a1, 0u64), (&out_a1, 0u64)];
        let launch_a0 = DirectLaunch {
            module: &module,
            function: 0,
            buffers: &bufs_a0,
            words: &words,
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };
        let launch_a1 = DirectLaunch {
            module: &module,
            function: 0,
            buffers: &bufs_a1,
            words: &words,
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };
        graph.bind(&device, 0, &launch_a0, true).unwrap();
        graph.bind(&device, 1, &launch_a1, true).unwrap();
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        batch.replay(&graph).unwrap();
        batch.commit().unwrap().finish().unwrap();

        // Disable node 0 via `bind(..., false)` and node 1 via `disable(1)`,
        // then drop/retire A0 and A1 completely!
        graph.bind(&device, 0, &launch_a0, false).unwrap();
        graph.disable(1).unwrap();
        assert!(graph.nodes[0].launch == graph.nodes[0].placeholder);
        assert!(graph.nodes[1].launch == graph.nodes[1].placeholder);
        drop(launch_a0);
        drop(launch_a1);
        drop(bufs_a0);
        drop(bufs_a1);
        drop((src_a0, out_a0, src_a1, out_a1));

        // Request 2a: re-enable node 0 on B0 while node 1 stays disabled ->
        // replay must succeed with zero freed pointers in node 1.
        let src_b0 = device.allocate_mapped(8, &entry).unwrap();
        let out_b0 = device.allocate_mapped(8, &entry).unwrap();
        let out_b0_ptr = out_b0.host_address().unwrap().cast::<u32>().as_ptr();
        unsafe {
            src_b0.host_address().unwrap().cast::<u32>().as_ptr().write(10);
            src_b0.host_address().unwrap().cast::<u32>().as_ptr().add(1).write(20);
        }
        let bufs_b0 = [(&src_b0, 0u64), (&out_b0, 0u64)];
        let launch_b0 = DirectLaunch {
            module: &module,
            function: 0,
            buffers: &bufs_b0,
            words: &words,
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };
        graph.bind(&device, 0, &launch_b0, true).unwrap();
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        batch.replay(&graph).unwrap();
        batch.commit().unwrap().finish().unwrap();
        assert_eq!(unsafe { [out_b0_ptr.read_volatile(), out_b0_ptr.add(1).read_volatile()] }, [110, 220]);

        // Request 2b: disable node 0 via `bind(..., false)`, drop/retire B0,
        // re-enable node 1 on B1 -> replay must succeed with zero freed pointers in node 0.
        graph.bind(&device, 0, &launch_b0, false).unwrap();
        assert!(graph.nodes[0].launch == graph.nodes[0].placeholder);
        drop(launch_b0);
        drop(bufs_b0);
        drop((src_b0, out_b0));

        let src_b1 = device.allocate_mapped(8, &entry).unwrap();
        let out_b1 = device.allocate_mapped(8, &entry).unwrap();
        let out_b1_ptr = out_b1.host_address().unwrap().cast::<u32>().as_ptr();
        unsafe {
            src_b1.host_address().unwrap().cast::<u32>().as_ptr().write(30);
            src_b1.host_address().unwrap().cast::<u32>().as_ptr().add(1).write(40);
        }
        let bufs_b1 = [(&src_b1, 0u64), (&out_b1, 0u64)];
        let launch_b1 = DirectLaunch {
            module: &module,
            function: 0,
            buffers: &bufs_b1,
            words: &words,
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };
        graph.bind(&device, 1, &launch_b1, true).unwrap();
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        batch.replay(&graph).unwrap();
        batch.commit().unwrap().finish().unwrap();
        assert_eq!(unsafe { [out_b1_ptr.read_volatile(), out_b1_ptr.add(1).read_volatile()] }, [130, 240]);
    }

    /// Queuing many distinct host-gated `DirectGraph`s (exceeding CUDA's
    /// default 8 hardware work queues) with pre-wait forks, two-stage
    /// `land_gate` / `host_done` / `file_gate` barriers, and independent
    /// post-wait launches must NOT exhaust hardware compute queues or deadlock
    /// a kernel + gate signal issued on a separate `TransferQueue` stream
    /// (BUG-047 regression: Amazon Ergo 63-layer `SplitWave` decode + GPU
    /// `repack_weight` on `dma.transfer`).
    #[test]
    fn queued_host_gated_graphs_with_independent_post_wait_launches_do_not_deadlock_transfer_kernel() {
        let Some((
            _exclusive,
            crate::OpenedCuda {
                service: device,
                info: description,
            },
        )) = graph_device()
        else {
            return;
        };
        const NOOP_SOURCE: &str = r#"
struct Words { unsigned long long tag; };
extern "C" __global__ void touch(unsigned int* out, Words words, unsigned int* scalars) {
    out[words.tag] = (unsigned int)(words.tag + 1);
}
"#;
        let capability = description.compute_capability;
        let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
        let cubin =
            crate::nvrtc::compile_cubin_named(NOOP_SOURCE, "post_wait_dag.cu", architecture, &["touch"])
                .unwrap();
        let module =
            DirectModule::load(&device, &cubin.image, &[cubin.lowered_names[0].as_str()]).unwrap();
        let entry = crate::test_entry();
        const GRAPHS: usize = 16;
        const SLOTS_PER_GRAPH: usize = 9;
        let total_slots = GRAPHS * SLOTS_PER_GRAPH + GRAPHS;
        let out = device.allocate_mapped(total_slots as u64 * 4, &entry).unwrap();
        let scalars = device.allocate_mapped(4, &entry).unwrap();
        let upload_dst = device.allocate_device(64, 4, &entry).unwrap();
        let out_ptr = out.host_address().unwrap().cast::<u32>().as_ptr();
        // SAFETY: `out` is unused until graphs launch.
        unsafe { out_ptr.write_bytes(0, total_slots) };
        let land_gate = HostWord::new(&device).unwrap();
        let host_done = HostWord::new(&device).unwrap();
        let file_gate = HostWord::new(&device).unwrap();
        let bufs = [(&out, 0u64)];
        let word_table: Vec<[u8; 8]> = (0..total_slots)
            .map(|slot| (slot as u64).to_le_bytes())
            .collect();
        let make_launch = |slot: usize| DirectLaunch {
            module: &module,
            function: 0,
            buffers: &bufs,
            words: &word_table[slot],
            scalar_results: Some((&scalars, 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };

        let mut graphs = Vec::with_capacity(GRAPHS);
        for gi in 0..GRAPHS {
            let base = gi * SLOTS_PER_GRAPH;
            let mut builder = DirectGraphBuilder::new(&device).unwrap();
            builder.upload(upload_dst.pointer(), land_gate.host_pointer(), 4).unwrap();
            // Root kernel followed by a 4-way pre-wait fan-out + join (mirrors
            // Ergo's routed_select -> [site_req, stage_host, shared, hits] -> join).
            builder.launch(&make_launch(base), &[], true).unwrap();
            builder.launch(&make_launch(base + 1), &[0], true).unwrap();
            builder.launch(&make_launch(base + 2), &[0], true).unwrap();
            builder.launch(&make_launch(base + 3), &[0], true).unwrap();
            builder.launch(&make_launch(base + 4), &[0], true).unwrap();
            builder.launch(&make_launch(base + 5), &[1, 2, 3, 4], true).unwrap();
            // Stage 1: WAIT(land_gate) -> DecodeBack_Host -> WRITE(host_done).
            builder.wait_word(&land_gate, (gi + 1) as u32).unwrap();
            builder.launch(&make_launch(base + 6), &[], true).unwrap();
            builder.write_word(&host_done, (gi + 1) as u32).unwrap();
            // Stage 2: WAIT(file_gate) -> independent post-wait launches.
            builder.wait_word(&file_gate, (gi + 1) as u32).unwrap();
            builder.launch(&make_launch(base + 7), &[], true).unwrap();
            builder.launch(&make_launch(base + 8), &[], true).unwrap();
            graphs.push(builder.instantiate().unwrap());
        }

        let transfer = crate::transfer::TransferQueue::new_high_priority(&device).unwrap();
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        for g in &graphs {
            batch.replay(g).unwrap();
        }
        let submission = batch.commit().unwrap();

        // Step every layer exactly like DecodeReactor: open land_gate, wait for
        // host_done, launch a kernel (repack_weight) on the high-priority
        // transfer stream, then write file_gate.
        for gi in 0..GRAPHS {
            let gen = (gi + 1) as u32;
            transfer.write_word(land_gate.device_address(), gen).unwrap();
            if !host_done.wait(|v| v >= gen, std::time::Duration::from_secs(5)) {
                land_gate.store(GRAPHS as u32);
                file_gate.store(GRAPHS as u32);
                let _ = submission.finish();
                panic!("compute stream stalled before host_done={gen}");
            }
            let xfer_slot = GRAPHS * SLOTS_PER_GRAPH + gi;
            transfer
                .with_direct_batch_signaled(gen, &[], false, |tb| tb.launch(&make_launch(xfer_slot)))
                .unwrap();
            transfer.write_word(file_gate.device_address(), gen).unwrap();
            if !transfer.wait(gen, std::time::Duration::from_secs(5)).unwrap() {
                land_gate.store(GRAPHS as u32);
                file_gate.store(GRAPHS as u32);
                let _ = submission.finish();
                panic!("transfer kernel deadlocked behind queued host-gated graphs at gen={gen}");
            }
        }
        submission.finish().unwrap();
        for slot in 0..total_slots {
            let got = unsafe { out_ptr.add(slot).read_volatile() };
            assert_eq!(got, (slot + 1) as u32, "slot {slot} mismatch");
        }
    }

    /// Small synchronous uploads (`<= 64` bytes, such as an 8-byte record table
    /// for `repack_weight` or a slab table for `stored_rows`) MUST be visible
    /// in device memory before `driver::upload` returns, so an immediate kernel
    /// launch on `NativeStream::Compute` (`CU_STREAM_NON_BLOCKING`) never reads
    /// zero/stale pointer bytes and faults with `CUDA_ERROR_ILLEGAL_ADDRESS`
    /// (BUG-062 regression).
    #[test]
    fn small_upload_record_table_is_immediately_visible_to_non_blocking_compute_stream() {
        // DeviceService trait removed; Device has inherent allocate/write/read methods.

        let Some((
            _exclusive,
            crate::OpenedCuda {
                service: device,
                info: description,
            },
        )) = crate::test_device()
        else {
            return;
        };
        const DEREF_SOURCE: &str = r#"
struct Words { unsigned long long tag; };
extern "C" __global__ void write_through_table(
    const unsigned int* table,
    Words words,
    unsigned int* scalars
) {
    unsigned long long addr = (unsigned long long)table[0] | ((unsigned long long)table[1] << 32);
    unsigned int* dst = reinterpret_cast<unsigned int*>(addr);
    dst[0] = (unsigned int)words.tag;
}
"#;
        let capability = description.compute_capability;
        let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
        let cubin = crate::nvrtc::compile_cubin_named(
            DEREF_SOURCE,
            "record_table_visibility.cu",
            architecture,
            &["write_through_table"],
        )
        .unwrap();
        let module =
            DirectModule::load(&device, &cubin.image, &[cubin.lowered_names[0].as_str()]).unwrap();
        let entry = crate::test_entry();

        let target_a = device.allocate_device(256, 256, &entry).unwrap();
        let target_b = device.allocate_device(256, 256, &entry).unwrap();
        let scalars = device.allocate_mapped(4, &entry).unwrap();

        // Allocate fresh 8-byte record tables (carved from Blocks and populated
        // via 8-byte `device.write`) and immediately dereference each in a
        // kernel on the non-blocking compute stream — identical to
        // `record_table()` + `repack_weight` during qualification and resident
        // weight import.
        const ITERS: u64 = 512;
        for iter in 0..ITERS {
            let target = if iter % 2 == 0 { &target_a } else { &target_b };
            let tag = iter + 1;
            let table = device.allocate_device(8, 8, &entry).unwrap();
            // Poison with zero before writing the valid 8-byte address so any
            // race against the 8-byte upload deterministically dereferences
            // NULL (or stale value) and faults with CUDA_ERROR_ILLEGAL_ADDRESS.
            device.write(&table, 0, &0u64.to_le_bytes()).unwrap();
            device
                .write(&table, 0, &target.pointer().to_le_bytes())
                .unwrap();

            let bufs = [(&table, 0u64)];
            let word_bytes = tag.to_le_bytes();
            let launch = DirectLaunch {
                module: &module,
                function: 0,
                buffers: &bufs,
                words: &word_bytes,
                scalar_results: Some((&scalars, 0)),
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared_bytes: 0,
            };
            let mut batch =
                DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
            batch.launch(&launch).unwrap();
            batch
                .commit()
                .unwrap()
                .finish()
                .unwrap_or_else(|e| {
                    panic!(
                        "iter {iter}: compute stream faulted reading 8-byte uploaded record table: {e}"
                    )
                });

            let mut readback = [0u8; 4];
            device.read(target, 0, &mut readback).unwrap();
            assert_eq!(
                u32::from_le_bytes(readback),
                tag as u32,
                "iter {iter}: target value mismatch after 8-byte table upload"
            );
            drop(table);
        }
    }

    /// Stress test mirroring Amazon Ergo's 63-layer `SplitWave` decode: 64
    /// distinct host-gated `DirectGraph`s, each with a 4-way pre-wait kernel
    /// fork joining directly at `WAIT_VALUE_32(land_gate)` + `DecodeBack_Host`
    /// + `WRITE_VALUE_32(host_done)` + `WAIT_VALUE_32(file_gate)` + independent
    /// post-wait launches, replayed onto `NativeStream::Compute` while a
    /// concurrent reactor thread executes kernels and gate writes on a
    /// high-priority `TransferQueue`. Single-kernel-root anchoring
    /// (`segment_root`) prevents direct non-kernel barrier fan-out deadlocks
    /// while preserving full pre-wait kernel DAG concurrency.
    #[test]
    #[allow(clippy::disallowed_methods)]
    fn queued_64_host_gated_graphs_with_pre_wait_forks_do_not_deadlock_transfer_kernel() {
        let Some((
            _exclusive,
            crate::OpenedCuda {
                service: device,
                info: description,
            },
        )) = graph_device()
        else {
            return;
        };
        const NOOP_SOURCE: &str = r#"
struct Words { unsigned long long tag; };
extern "C" __global__ void touch(unsigned int* out, Words words, unsigned int* scalars) {
    out[words.tag] = (unsigned int)(words.tag + 1);
}
"#;
        let capability = description.compute_capability;
        let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
        let cubin =
            crate::nvrtc::compile_cubin_named(NOOP_SOURCE, "stress_64_dag.cu", architecture, &["touch"])
                .unwrap();
        let module = std::sync::Arc::new(
            DirectModule::load(&device, &cubin.image, &[cubin.lowered_names[0].as_str()]).unwrap(),
        );
        let entry = crate::test_entry();
        const GRAPHS: usize = 64;
        const SLOTS_PER_GRAPH: usize = 8;
        let total_slots = GRAPHS * SLOTS_PER_GRAPH + GRAPHS;
        let out = std::sync::Arc::new(device.allocate_mapped(total_slots as u64 * 4, &entry).unwrap());
        let scalars = std::sync::Arc::new(device.allocate_mapped(4, &entry).unwrap());
        let upload_dst = device.allocate_device(64, 4, &entry).unwrap();
        let out_ptr = out.host_address().unwrap().cast::<u32>().as_ptr();
        // SAFETY: `out` is unused until graphs launch.
        unsafe { out_ptr.write_bytes(0, total_slots) };
        let land_gate = std::sync::Arc::new(HostWord::new(&device).unwrap());
        let host_done = std::sync::Arc::new(HostWord::new(&device).unwrap());
        let file_gate = std::sync::Arc::new(HostWord::new(&device).unwrap());
        let bufs = [(out.as_ref(), 0u64)];
        let word_table: Vec<[u8; 8]> = (0..total_slots)
            .map(|slot| (slot as u64).to_le_bytes())
            .collect();
        let make_launch = |slot: usize| DirectLaunch {
            module: &module,
            function: 0,
            buffers: &bufs,
            words: &word_table[slot],
            scalar_results: Some((scalars.as_ref(), 0)),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
        };

        let mut graphs = Vec::with_capacity(GRAPHS);
        for gi in 0..GRAPHS {
            let base = gi * SLOTS_PER_GRAPH;
            let mut builder = DirectGraphBuilder::new(&device).unwrap();
            builder.upload(upload_dst.pointer(), land_gate.host_pointer(), 4).unwrap();
            // Root kernel + 4-way pre-wait fork joining directly at `WAIT(land_gate)`.
            builder.launch(&make_launch(base), &[], true).unwrap();
            builder.launch(&make_launch(base + 1), &[0], true).unwrap();
            builder.launch(&make_launch(base + 2), &[0], true).unwrap();
            builder.launch(&make_launch(base + 3), &[0], true).unwrap();
            builder.launch(&make_launch(base + 4), &[0], true).unwrap();
            let gen = (gi + 1) as u32;
            builder.wait_word(&land_gate, gen).unwrap();
            builder.launch(&make_launch(base + 5), &[], true).unwrap();
            builder.write_word(&host_done, gen).unwrap();
            builder.wait_word(&file_gate, gen).unwrap();
            builder.launch(&make_launch(base + 6), &[], true).unwrap();
            builder.launch(&make_launch(base + 7), &[], true).unwrap();
            graphs.push(builder.instantiate().unwrap());
        }

        let transfer = crate::transfer::TransferQueue::new_high_priority(&device).unwrap();
        let ready = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready_t = std::sync::Arc::clone(&ready);
        let lg = std::sync::Arc::clone(&land_gate);
        let hd = std::sync::Arc::clone(&host_done);
        let fg = std::sync::Arc::clone(&file_gate);
        let out_t = std::sync::Arc::clone(&out);
        let scalars_t = std::sync::Arc::clone(&scalars);
        let module_t = std::sync::Arc::clone(&module);
        let wt_t = word_table.clone();

        let reactor = std::thread::spawn(move || -> Result<(), String> {
            struct ReleaseGates {
                land: std::sync::Arc<HostWord>,
                file: std::sync::Arc<HostWord>,
                final_gen: u32,
            }
            impl Drop for ReleaseGates {
                fn drop(&mut self) {
                    self.land.store(self.final_gen);
                    self.file.store(self.final_gen);
                }
            }
            let _release = ReleaseGates {
                land: std::sync::Arc::clone(&lg),
                file: std::sync::Arc::clone(&fg),
                final_gen: GRAPHS as u32,
            };
            while !ready_t.load(std::sync::atomic::Ordering::Acquire) {
                std::thread::yield_now();
            }
            let bufs_t = [(out_t.as_ref(), 0u64)];
            for gi in 0..GRAPHS {
                let gen = (gi + 1) as u32;
                transfer
                    .write_word(lg.device_address(), gen)
                    .map_err(|e| format!("write land_gate {gen}: {e}"))?;
                if !hd.wait(|v| v >= gen, std::time::Duration::from_secs(5)) {
                    return Err(format!("compute stream stalled before host_done={gen}"));
                }
                let xfer_slot = GRAPHS * SLOTS_PER_GRAPH + gi;
                let launch = DirectLaunch {
                    module: &module_t,
                    function: 0,
                    buffers: &bufs_t,
                    words: &wt_t[xfer_slot],
                    scalar_results: Some((scalars_t.as_ref(), 0)),
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    shared_bytes: 0,
                };
                transfer
                    .with_direct_batch_signaled(gen, &[], false, |tb| tb.launch(&launch))
                    .map_err(|e| format!("transfer launch {gen}: {e:?}"))?;
                transfer
                    .write_word(fg.device_address(), gen)
                    .map_err(|e| format!("write file_gate {gen}: {e}"))?;
                if !transfer
                    .wait(gen, std::time::Duration::from_secs(5))
                    .map_err(|e| format!("transfer wait {gen}: {e}"))?
                {
                    return Err(format!(
                        "transfer kernel deadlocked behind 64 queued host-gated graphs at gen={gen}"
                    ));
                }
            }
            Ok(())
        });

        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
        // Producer-side RAII guard declared AFTER `batch` so it drops BEFORE
        // `batch`'s `BatchFence::drop`: if any replay panics before `gi == 16`
        // sets `ready`, unwinding releases both gates and signals `ready` so
        // `BatchFence::drop`'s stream sync cannot deadlock against the reactor.
        struct ReleaseProducer {
            ready: std::sync::Arc<std::sync::atomic::AtomicBool>,
            land: std::sync::Arc<HostWord>,
            file: std::sync::Arc<HostWord>,
            final_gen: u32,
            armed: bool,
        }
        impl Drop for ReleaseProducer {
            fn drop(&mut self) {
                if self.armed {
                    self.land.store(self.final_gen);
                    self.file.store(self.final_gen);
                    self.ready.store(true, std::sync::atomic::Ordering::Release);
                }
            }
        }
        let mut producer_guard = ReleaseProducer {
            ready: std::sync::Arc::clone(&ready),
            land: std::sync::Arc::clone(&land_gate),
            file: std::sync::Arc::clone(&file_gate),
            final_gen: GRAPHS as u32,
            armed: true,
        };
        for (gi, g) in graphs.iter().enumerate() {
            if gi == 16 {
                // Ensure >= 16 distinct host-gated graphs are queued before the
                // reactor opens layer 0, then continue queuing all 64 layers.
                ready.store(true, std::sync::atomic::Ordering::Release);
            }
            batch.replay(g).unwrap();
        }
        let submission = batch.commit().unwrap();
        producer_guard.armed = false;
        match reactor.join() {
            Ok(Ok(())) => submission.finish().unwrap(),
            Ok(Err(err)) => {
                let _ = submission.finish();
                panic!("{err}");
            }
            Err(payload) => {
                let _ = submission.finish();
                std::panic::resume_unwind(payload);
            }
        }
        for slot in 0..total_slots {
            let got = unsafe { out_ptr.add(slot).read_volatile() };
            assert_eq!(got, (slot + 1) as u32, "slot {slot} mismatch");
        }
    }

    /// Regression test: replaying a native timeline `DirectGraph` (with
    /// `wait_word` and NO external CUDA ops) must keep `DirectBatch::is_host_gated()`
    /// true even after `replay()` defers its flight permit onto a stream event,
    /// so `cuda::encode` selects `commit_no_sync` / `abandon_no_sync` and never
    /// synchronously blocks on a parked stream.
    #[test]
    fn replayed_native_timeline_graph_marks_batch_host_gated_for_no_sync_commit() {
        let Some((
            _exclusive,
            crate::OpenedCuda {
                service: device,
                ..
            },
        )) = graph_device()
        else {
            return;
        };
        let gate = std::sync::Arc::new(HostWord::new(&device).expect("gate word"));
        let done = std::sync::Arc::new(HostWord::new(&device).expect("done word"));

        let mut builder = DirectGraphBuilder::new(&device).expect("graph builder");
        builder.wait_word(&gate, 1).expect("wait_word");
        builder.write_word(&done, 1).expect("write_word");
        let graph = builder.instantiate().expect("instantiate timeline graph");
        assert!(graph.is_host_gated(), "timeline wait graph must be host-gated");

        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute)
            .expect("unobserved batch");
        assert!(!batch.is_host_gated(), "fresh batch starts non-host-gated");
        struct ReleaseGate(std::sync::Arc<HostWord>);
        impl Drop for ReleaseGate {
            fn drop(&mut self) {
                self.0.store(1);
            }
        }
        let _release = ReleaseGate(std::sync::Arc::clone(&gate));
        batch.replay(&graph).expect("replay parked timeline graph");
        assert!(
            batch.is_host_gated(),
            "batch must remain is_host_gated() after replaying a native timeline graph"
        );
        // Commit without sync while gate is still closed (0 < 1), then release
        // gate and verify completion finishes cleanly.
        let submission = batch.commit_no_sync().expect("commit_no_sync while parked");
        gate.store(1);
        submission.finish().expect("finish after gate release");
        assert_eq!(done.load(), 1);
    }

    #[test]
    fn explicit_dag_timeline_words_rebind_before_each_replay() {
        let Some((_exclusive, crate::OpenedCuda { service: device, .. })) = graph_device() else {
            return;
        };
        let record = seismic_lang::registry::TestDevice::opened(seismic_lang::registry::BackendName::Cuda);
        let gate = Arc::new(HostWord::new(&device).unwrap());
        let done = Arc::new(HostWord::new(&device).unwrap());
        let mut builder = DirectGraphBuilder::new(&device).unwrap();
        let wait = builder.wait_word_deps(Arc::clone(&gate), 1, &[]).unwrap();
        builder.write_word_deps(Arc::clone(&done), 1, &[wait]).unwrap();
        let mut graph = builder.instantiate().unwrap();
        assert_eq!(graph.words(), 2);
        assert_eq!(graph.nodes(), 0);
        assert!(graph.is_host_gated());
        for epoch in [1, 2, 11] {
            graph.bind_word(0, &gate, epoch).unwrap();
            graph.bind_word(1, &done, epoch).unwrap();
            let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute).unwrap();
            // Even a failed launch may have issued its wait.
            struct Open<'a>(&'a HostWord, u32);
            impl Drop for Open<'_> {
                fn drop(&mut self) { self.0.store(self.1); }
            }
            let open = Open(&gate, epoch);
            batch.replay(&graph).unwrap();
            let flight = batch.commit_no_sync().unwrap();
            let before = done.load();
            drop(open);
            flight.finish().unwrap();
            assert!(before < epoch);
            assert_eq!(done.load(), epoch);
        }
        if let Some(record) = record {
            record.ran();
        }
    }

    /// Regression test: in explicit-DAG mode (`push_batch_mem_op_deps`), a
    /// `WaitEq` start gate followed by sibling `WAIT(flag)` and `WRITE(flag=1)`
    /// nodes (each depending only on the start gate) must preserve caller-declared
    /// cross-lane edges and NEVER chain `WAIT -> WRITE` via global `GraphFrontier`.
    #[test]
    fn explicit_dag_sibling_wait_and_write_after_start_gate_do_not_serialize() {
        let Some((
            _exclusive,
            crate::OpenedCuda {
                service: device,
                ..
            },
        )) = graph_device()
        else {
            return;
        };
        let start_gate = std::sync::Arc::new(HostWord::new(&device).expect("start_gate"));
        let flag = std::sync::Arc::new(HostWord::new(&device).expect("flag"));
        let done = std::sync::Arc::new(HostWord::new(&device).expect("done"));

        let mut builder = DirectGraphBuilder::new(&device).expect("graph builder");
        let entry = builder
            .push_batch_mem_op_deps(
                &[(BatchOpKind::WaitEq, start_gate.device_address(), 1)],
                &[],
            )
            .expect("start gate WaitEq");
        let wait_flag = builder
            .push_batch_mem_op_deps(
                &[(BatchOpKind::WaitEq, flag.device_address(), 1)],
                &[entry],
            )
            .expect("sibling WAIT(flag)");
        let write_flag = builder
            .push_batch_mem_op_deps(
                &[(BatchOpKind::Write, flag.device_address(), 1)],
                &[entry],
            )
            .expect("sibling WRITE(flag=1)");
        let _finish = builder
            .push_batch_mem_op_deps(
                &[(BatchOpKind::Write, done.device_address(), 1)],
                &[wait_flag, write_flag],
            )
            .expect("join WRITE(done=1)");
        let graph = builder.instantiate().expect("instantiate explicit DAG graph");

        struct ReleaseGates {
            start_gate: std::sync::Arc<HostWord>,
            flag: std::sync::Arc<HostWord>,
            armed: bool,
        }
        impl Drop for ReleaseGates {
            fn drop(&mut self) {
                if self.armed {
                    self.start_gate.store(1);
                    self.flag.store(1);
                }
            }
        }
        let mut batch = DirectBatch::unobserved(&device, crate::NativeStream::Compute)
            .expect("unobserved batch");
        let mut batch_guard = ReleaseGates {
            start_gate: std::sync::Arc::clone(&start_gate),
            flag: std::sync::Arc::clone(&flag),
            armed: true,
        };
        batch.replay(&graph).expect("replay explicit DAG graph");
        let submission = batch.commit_no_sync().expect("commit_no_sync");
        batch_guard.armed = false;
        // Declared AFTER `submission` so LIFO drop opens BOTH `start_gate` and
        // `flag` before `submission` drops / synchronizes on timeout panic.
        let _sub_guard = ReleaseGates {
            start_gate: std::sync::Arc::clone(&start_gate),
            flag: std::sync::Arc::clone(&flag),
            armed: true,
        };
        start_gate.store(1);
        assert!(
            done.wait(|v| v == 1, std::time::Duration::from_secs(5)),
            "sibling WAIT(flag) and WRITE(flag=1) deadlocked — explicit DAG edges were serialized"
        );
        submission.finish().expect("finish explicit DAG graph");
        assert_eq!(flag.load(), 1);
        assert_eq!(done.load(), 1);
    }

    #[test]
    fn device_stays_idle_after_drain_and_back_to_back_graph_instantiations() {
        let Some((
            _exclusive,
            crate::OpenedCuda {
                service: device,
                ..
            },
        )) = graph_device()
        else {
            return;
        };
        assert_eq!(
            device.idle_streams().expect("idle_streams after open"),
            (true, true),
            "device streams must be idle after opening (including graph_cost::measure)"
        );
        let word = std::sync::Arc::new(HostWord::new(&device).expect("host word"));
        let mut graphs = Vec::new();
        for iter in 0..16u32 {
            device.drain().expect("drain before graph build");
            assert_eq!(
                device.idle_streams().expect("idle_streams after drain"),
                (true, true),
                "iter {iter}: device streams must be idle immediately after drain()"
            );
            let mut builder = DirectGraphBuilder::new(&device).expect("graph builder");
            builder
                .push_batch_mem_op_deps(
                    &[(BatchOpKind::Write, word.device_address(), iter + 1)],
                    &[],
                )
                .expect("write op");
            let graph = builder.instantiate().expect("instantiate graph");
            assert_eq!(
                device.idle_streams().expect("idle_streams after instantiate"),
                (true, true),
                "iter {iter}: device streams must be idle immediately after DirectGraphBuilder::instantiate()"
            );
            graphs.push(graph);
        }
        drop(graphs);
    }

    #[test]
    fn dynamic_timeline_validation_accepts_valid_wait_and_signal_rebind() {
        let slots = [
            DirectTimelineSlot {
                word_id: 11,
                action: DirectTimelineAction::Wait,
            },
            DirectTimelineSlot {
                word_id: 22,
                action: DirectTimelineAction::Signal,
            },
        ];
        let updates = [
            DirectTimelineUpdate {
                word_id: 11,
                action: DirectTimelineAction::Wait,
                device_address: 0x1000,
                value: 1,
            },
            DirectTimelineUpdate {
                word_id: 22,
                action: DirectTimelineAction::Signal,
                device_address: 0x2000,
                value: 1,
            },
        ];
        assert_eq!(validate_direct_timeline_updates(&slots, &updates, true), Ok(()));
        // Empty graphs with zero timeline slots are valid even without BatchMemOp.
        assert_eq!(validate_direct_timeline_updates(&[], &[], false), Ok(()));
    }

    #[test]
    fn dynamic_timeline_validation_negative_controls_fail_closed() {
        let slots = [
            DirectTimelineSlot {
                word_id: 11,
                action: DirectTimelineAction::Wait,
            },
            DirectTimelineSlot {
                word_id: 22,
                action: DirectTimelineAction::Signal,
            },
        ];
        let valid = [
            DirectTimelineUpdate {
                word_id: 11,
                action: DirectTimelineAction::Wait,
                device_address: 0x1000,
                value: 7,
            },
            DirectTimelineUpdate {
                word_id: 22,
                action: DirectTimelineAction::Signal,
                device_address: 0x2000,
                value: 7,
            },
        ];

        // 1. Driver lacks BatchMemOp support.
        assert_eq!(
            validate_direct_timeline_updates(&slots, &valid, false),
            Err(DirectTimelineBindError::UnsupportedBatchMemOp)
        );

        // 2. Mismatched timeline count (too few / too many).
        assert_eq!(
            validate_direct_timeline_updates(&slots, &valid[..1], true),
            Err(DirectTimelineBindError::CountMismatch {
                expected: 2,
                actual: 1,
            })
        );
        assert_eq!(
            validate_direct_timeline_updates(&slots, &[], true),
            Err(DirectTimelineBindError::CountMismatch {
                expected: 2,
                actual: 0,
            })
        );

        // 3. Missing (null) signal address.
        let mut null_signal = valid;
        null_signal[1].device_address = 0;
        assert_eq!(
            validate_direct_timeline_updates(&slots, &null_signal, true),
            Err(DirectTimelineBindError::MissingDeviceAddress {
                index: 1,
                action: DirectTimelineAction::Signal,
            })
        );

        // 4. Out-of-order / swapped handle IDs.
        let mut swapped_handles = valid;
        swapped_handles[0].word_id = 22;
        swapped_handles[1].word_id = 11;
        assert_eq!(
            validate_direct_timeline_updates(&slots, &swapped_handles, true),
            Err(DirectTimelineBindError::HandleMismatch {
                index: 0,
                expected_word_id: 11,
                actual_word_id: 22,
            })
        );

        // 5. Swapped Wait vs Signal action.
        let mut swapped_actions = valid;
        swapped_actions[0].action = DirectTimelineAction::Signal;
        assert_eq!(
            validate_direct_timeline_updates(&slots, &swapped_actions, true),
            Err(DirectTimelineBindError::ActionMismatch {
                index: 0,
                expected: DirectTimelineAction::Wait,
                actual: DirectTimelineAction::Signal,
            })
        );
    }
}
