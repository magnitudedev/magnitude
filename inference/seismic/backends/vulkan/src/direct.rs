//! Execution of formed modules (§8.3–§8.7), the shape of CUDA's `direct`:
//! batches of launches recorded into one primary command buffer and
//! submitted to the device's queue, graphs recorded once into a secondary
//! command buffer and replayed, and their completion and timing.
//!
//! Every launch reads its arguments from an argument block in upload
//! storage: its buffer addresses, the scalar-result address, then its words.
//! The launch's push constants are the block's address and the device's
//! tables buffer's.

use crate::device::{
    cmd_update_buffer, emit_barrier, memory_call, BarrierScope, Device, Handed, QuerySlice,
    Recording, Retired, RetiredCommand, ARGUMENT_CHUNK_BYTES,
};
use crate::formation::DirectModule;
use crate::memory::{Buffer, Range};
use ash::vk;
use seismic_native_target::direct_launch::{
    DirectLaunchContract, DirectLaunchRequest, LaunchGrid, ValidatedLaunch, WorkgroupContract,
};
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::{GateOpening, ParkAnswer};
use seismic_native_target::graph_cost::GraphCensus;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// One launch as issued. Its workgroup size and group memory are the
/// pipeline's; only the group counts vary per launch.
pub struct DirectLaunch<'a> {
    pub module: &'a DirectModule,
    pub function: usize,
    /// Buffer arguments in ABI order, as `(buffer, byte offset)`.
    pub buffers: &'a [(&'a Buffer, u64)],
    /// The argument words, little-endian.
    pub words: &'a [u8],
    /// Scalar-result slots, addressed after the buffers; address 0 for an
    /// entry without scalar results.
    pub scalar_results: Option<(&'a Buffer, u64)>,
    /// The group counts; with `grid`, the most the grid holds.
    pub groups: [u64; 3],
    /// The three 32-bit group counts an earlier launch wrote, as `(buffer,
    /// byte offset)`, dispatched indirectly.
    pub grid: Option<(&'a Buffer, u64)>,
}

impl DirectLaunch<'_> {
    /// Whether the launch does no device work (an empty direct grid): it is
    /// recorded as nothing. An indirect launch's grid comes from its GPU
    /// buffer, so it is never empty on the host.
    pub fn is_empty(&self) -> bool {
        self.grid.is_none() && self.groups.contains(&0)
    }

    /// The launch's argument block: each buffer's address, the
    /// scalar-result address, then the words, zero-padded to its 16-byte
    /// aligned slot size ([`argument_block_bytes`]) so `vkCmdUpdateBuffer`
    /// always receives a 4-byte-multiple size
    /// (`VUID-vkCmdUpdateBuffer-dataSize-00034`).
    pub fn argument_block(&self) -> Vec<u8> {
        pack_argument_block(
            self.buffers
                .iter()
                .map(|(buffer, offset)| buffer.address() + offset),
            self.scalar_results
                .map_or(0, |(buffer, offset)| buffer.address() + offset),
            self.words,
        )
    }
}

/// Pack a launch's buffer addresses, scalar-result address, and argument words
/// into a zero-padded 16-byte-aligned argument block.
fn pack_argument_block(
    buffers: impl ExactSizeIterator<Item = u64>,
    scalar_results: u64,
    words: &[u8],
) -> Vec<u8> {
    let slot_bytes = argument_block_bytes(buffers.len() as u64, words.len() as u64) as usize;
    let mut block = Vec::with_capacity(slot_bytes);
    for address in buffers {
        block.extend_from_slice(&address.to_le_bytes());
    }
    block.extend_from_slice(&scalar_results.to_le_bytes());
    block.extend_from_slice(words);
    block.resize(slot_bytes, 0);
    block
}

/// Where a recorded launch's argument block lies in its graph's chunks, its
/// reserved slot size, and the bytes it holds now.
struct Block {
    chunk: usize,
    offset: u64,
    slot_bytes: u64,
    bytes: Vec<u8>,
}

/// Argument blocks packed into coherent upload chunks in recording order.
struct Arguments {
    chunks: Vec<Range>,
    /// Bytes used in the last chunk.
    used: u64,
}

impl Arguments {
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            used: ARGUMENT_CHUNK_BYTES,
        }
    }

    /// Write the block of `launch` and return its device address.
    fn write(
        &mut self,
        device: &Device,
        recording: &mut Recording,
        launch: &DirectLaunch<'_>,
    ) -> Result<u64, ExecutionError> {
        write_block_into(&mut self.chunks, &mut self.used, device, recording, launch)
            .map(|(address, _)| address)
    }
}

/// A watchdog split creates more command buffers, not more argument chunks.
/// Promote a private allocation to a shared one only at the first split.
/// Each batch that commits records its own use, so an abandoned suffix can
/// never retire the arguments of an already submitted prefix.
enum BatchArguments {
    Private(Arguments),
    Shared(Arc<SharedArguments>),
}

struct SharedArguments {
    device: Device,
    blocks: Mutex<Arguments>,
    last_use: AtomicU64,
}

impl Drop for SharedArguments {
    fn drop(&mut self) {
        let blocks = self.blocks.get_mut().expect("argument recording lock is never poisoned");
        self.device.retire(Retired {
            value: self.last_use.load(Ordering::Acquire),
            command: None,
            queries: None,
            arguments: std::mem::take(&mut blocks.chunks),
            _wait_owners: Vec::new(),
        });
    }
}

impl BatchArguments {
    fn share(&mut self, device: &Device) -> Self {
        match self {
            Self::Shared(shared) => Self::Shared(Arc::clone(shared)),
            Self::Private(blocks) => {
                let shared = Arc::new(SharedArguments {
                    device: device.clone(),
                    blocks: Mutex::new(std::mem::replace(blocks, Arguments::new())),
                    last_use: AtomicU64::new(0),
                });
                *self = Self::Shared(Arc::clone(&shared));
                Self::Shared(shared)
            }
        }
    }

    fn write(
        &mut self,
        device: &Device,
        recording: &mut Recording,
        launch: &DirectLaunch<'_>,
    ) -> Result<u64, ExecutionError> {
        match self {
            Self::Private(blocks) => blocks.write(device, recording, launch),
            Self::Shared(shared) => shared
                .blocks
                .lock()
                .expect("argument recording lock is never poisoned")
                .write(device, recording, launch),
        }
    }

    fn retire_at(&mut self, value: u64) -> Vec<Range> {
        match self {
            Self::Private(blocks) => std::mem::take(&mut blocks.chunks),
            Self::Shared(shared) => {
                shared.last_use.fetch_max(value, Ordering::AcqRel);
                Vec::new()
            }
        }
    }
}

/// Write the argument block of `launch` into `chunks` (with `used` bytes taken
/// in the last chunk); returns its device address and its recorded slot.
fn write_block_into(
    chunks: &mut Vec<Range>,
    used: &mut u64,
    device: &Device,
    recording: &mut Recording,
    launch: &DirectLaunch<'_>,
) -> Result<(u64, Block), ExecutionError> {
    let block = launch.argument_block();
    let bytes = block.len() as u64;
    if bytes > ARGUMENT_CHUNK_BYTES {
        return Err(ExecutionError::SubmissionFailed(format!(
            "a launch's argument block needs {bytes} bytes; a chunk holds {ARGUMENT_CHUNK_BYTES}"
        )));
    }
    let (chunk_index, start, address) = match chunks.last() {
        Some(chunk) if *used + bytes <= ARGUMENT_CHUNK_BYTES => {
            let start = *used;
            chunk.write_mapped(start, &block);
            *used = start + bytes;
            (chunks.len() - 1, start, chunk.address() + start)
        }
        _ => {
            let chunk = device.argument_chunk(recording)?;
            chunk.write_mapped(0, &block);
            let address = chunk.address();
            chunks.push(chunk);
            *used = bytes;
            (chunks.len() - 1, 0, address)
        }
    };
    Ok((
        address,
        Block {
            chunk: chunk_index,
            offset: start,
            slot_bytes: bytes,
            bytes: block,
        },
    ))
}

/// The bytes `launch`'s argument block takes in its chunk, as Vulkan's
/// layout counts them ([`seismic_native_target::graph_cost::argument_bytes`]).
pub(crate) const fn argument_block_bytes(buffers: u64, words: u64) -> u64 {
    seismic_native_target::graph_cost::argument_bytes(seismic_lang::registry::BackendName::Vulkan, buffers, words)
}

/// A launch's push constants: its argument block's address, then the
/// device's tables buffer's.
fn push_constants(arguments: u64, tables: u64) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&arguments.to_le_bytes());
    bytes[8..].copy_from_slice(&tables.to_le_bytes());
    bytes
}

/// How a validated Vulkan direct launch dispatches.
enum Dispatch<'a> {
    Direct { base: [u32; 3], groups: [u32; 3] },
    Indirect(&'a Buffer, u64),
}

impl Dispatch<'_> {
    fn is_indirect(&self) -> bool {
        matches!(self, Self::Indirect(_, _))
    }
}

/// Record one launch: an optional barrier after prior launches' writes, the
/// pipeline, the argument block and tables addresses, the dispatch.
unsafe fn record_launch(
    device: &Device,
    command: vk::CommandBuffer,
    launch: &DirectLaunch<'_>,
    address: u64,
    dispatch: Dispatch<'_>,
    barrier_before: bool,
) {
    let raw = &device.inner.device;
    if barrier_before {
        match dispatch {
            Dispatch::Direct { .. } => compute_to_compute_barrier(raw, command),
            Dispatch::Indirect(_, _) => compute_to_indirect_barrier(raw, command),
        }
    }
    raw.cmd_bind_pipeline(
        command,
        vk::PipelineBindPoint::COMPUTE,
        launch.module.pipeline_handle(launch.function),
    );
    raw.cmd_push_constants(
        command,
        device.inner.layout,
        vk::ShaderStageFlags::COMPUTE,
        0,
        &push_constants(address, device.tables()),
    );
    match dispatch {
        Dispatch::Indirect(buffer, offset) => {
            let range = buffer.range();
            raw.cmd_dispatch_indirect(command, range.raw(), range.offset() + offset);
        }
        Dispatch::Direct { base: [0, 0, 0], groups: [x, y, z] } => {
            raw.cmd_dispatch(command, x, y, z);
        }
        Dispatch::Direct { base: [bx, by, bz], groups: [x, y, z] } => {
            raw.cmd_dispatch_base(command, bx, by, bz, x, y, z);
        }
    }
}

/// Compute-to-compute barrier for BDA (`PhysicalStorageBuffer`) launches.
///
/// Uses `MEMORY_WRITE -> MEMORY_READ | MEMORY_WRITE` rather than narrow
/// `SHADER_WRITE -> SHADER_READ | SHADER_WRITE`: on AMD RDNA3 (GFX11 / Mesa
/// RADV), narrow `SHADER_WRITE`/`SHADER_READ` skips GL2 writeback/invalidation
/// (`WB_L2` / `INV_L2`), allowing dependent BDA dispatches to observe stale
/// cache lines and fault asynchronously (`VK_ERROR_DEVICE_LOST`) without
/// `RADV_DEBUG=syncshaders`. Still omits `DRAW_INDIRECT` /
/// `INDIRECT_COMMAND_READ` so direct-only dispatches avoid RADV `PFP_SYNC_ME`
/// command-processor stalls.
fn compute_to_compute_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    }
}

/// Compute-to-indirect barrier: extends [`compute_to_compute_barrier_scope`]
/// with `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ` so the command processor
/// observes indirect dispatch grids written by prior compute dispatches.
fn compute_to_indirect_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT,
        dst_access: vk::AccessFlags2::MEMORY_READ
            | vk::AccessFlags2::MEMORY_WRITE
            | vk::AccessFlags2::INDIRECT_COMMAND_READ,
    }
}

/// Leading barrier at the start of a [`DirectBatch`]: orders all prior
/// submission and host writes before this batch's compute and transfer stages.
fn batch_leading_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
        src_access: vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE,
        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
        dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    }
}

/// Deferred `DRAW_INDIRECT` barrier emitted before the first indirect dispatch
/// or indirect graph replay in a [`DirectBatch`], covering both prior device
/// submissions and host writes to mapped indirect command buffers.
fn prior_to_indirect_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
        src_access: vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE,
        dst_stage: vk::PipelineStageFlags2::DRAW_INDIRECT,
        dst_access: vk::AccessFlags2::INDIRECT_COMMAND_READ,
    }
}

/// Pre-transfer barrier inside a [`DirectBatch`] after earlier launches or
/// transfers.
fn transfer_pre_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: vk::PipelineStageFlags2::TRANSFER,
        dst_access: vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
    }
}

/// Post-transfer barrier inside a [`DirectBatch`]: makes `vkCmdCopyBuffer` and
/// `vkCmdUpdateBuffer` writes visible to compute BDA reads/writes, indirect
/// dispatch reads, subsequent transfers, and the host.
fn transfer_post_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::TRANSFER,
        src_access: vk::AccessFlags2::TRANSFER_WRITE,
        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER
            | vk::PipelineStageFlags2::DRAW_INDIRECT
            | vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::MEMORY_READ
            | vk::AccessFlags2::MEMORY_WRITE
            | vk::AccessFlags2::HOST_READ,
    }
}

/// Pre-rebind barrier inside [`DirectBatch::rebind`]: orders prior compute
/// reads (WAR) and any prior transfer/rebind writes (WAW) before
/// `vkCmdUpdateBuffer` overwrites argument blocks.
fn rebind_pre_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: vk::PipelineStageFlags2::TRANSFER,
        dst_access: vk::AccessFlags2::TRANSFER_WRITE,
    }
}

/// Post-rebind barrier inside [`DirectBatch::rebind`]: makes
/// `vkCmdUpdateBuffer` argument-block writes visible to subsequent compute
/// shaders reading them via `PhysicalStorageBuffer` BDA and orders any
/// subsequent transfer writes to the same argument blocks (WAW).
fn rebind_post_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::TRANSFER,
        src_access: vk::AccessFlags2::TRANSFER_WRITE,
        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
        dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::TRANSFER_WRITE,
    }
}

/// Synchronization state of a command buffer (`DirectGraphBuilder` or `DirectBatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BarrierState {
    /// Nothing has been recorded yet (leading barrier already covers prior work).
    Idle,
    /// Compute work has been recorded without a subsequent full barrier.
    ComputePending,
    /// Work has been recorded and already followed by a barrier covering its writes.
    PostBarrier,
}

/// Trailing barrier at the end of a [`DirectBatch`]: makes all compute BDA and
/// transfer writes visible to the host once the submission completes.
fn batch_trailing_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::HOST_READ,
    }
}

/// Each direct launch follows the previous launch's writes, as on a CUDA
/// stream, without `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ` so drivers such
/// as RADV do not emit an unnecessary `PFP_SYNC_ME` stall.
unsafe fn compute_to_compute_barrier(raw: &ash::Device, command: vk::CommandBuffer) {
    emit_barrier(raw, command, compute_to_compute_barrier_scope());
}

/// Each indirect launch follows the previous launch's writes, including its
/// `DRAW_INDIRECT` read of the indirect dispatch grid.
unsafe fn compute_to_indirect_barrier(raw: &ash::Device, command: vk::CommandBuffer) {
    emit_barrier(raw, command, compute_to_indirect_barrier_scope());
}

/// Vulkan requires base + count to fit on every axis. Validate the
/// count against the remaining extent without adding potentially large
/// counts. An exhausted axis permits only an empty (skipped) launch.
fn validate_dispatch(
    limits: [u64; 3],
    grid: LaunchGrid,
    base: [u32; 3],
    param_bytes: u64,
) -> Result<ValidatedLaunch, ExecutionError> {
    if grid == LaunchGrid::Indirect && base != [0; 3] {
        return Err(ExecutionError::SubmissionFailed(
            "Vulkan indirect dispatch cannot specify a workgroup base".into(),
        ));
    }
    DirectLaunchContract {
        max_buffer_slots: None,
        max_grid: std::array::from_fn(|i| limits[i].saturating_sub(u64::from(base[i]))),
        workgroup: WorkgroupContract::FixedInPipeline,
        max_param_bytes: Some(ARGUMENT_CHUNK_BYTES),
    }
    .validate(&DirectLaunchRequest {
        buffer_slots: 0,
        grid,
        group: None,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        param_bytes,
    })
}

/// Validate before opening commands, allocating arguments or recording timings.
fn validate_launch<'a>(
    device: &Device,
    launch: &DirectLaunch<'a>,
    base: [u32; 3],
) -> Result<Option<Dispatch<'a>>, ExecutionError> {
    let grid = match launch.grid {
        Some(_) => LaunchGrid::Indirect,
        None => LaunchGrid::Direct(launch.groups),
    };
    match validate_dispatch(
        device.info().limits.max_group_count,
        grid,
        base,
        argument_block_bytes(launch.buffers.len() as u64, launch.words.len() as u64),
    )? {
        ValidatedLaunch::Empty => Ok(None),
        ValidatedLaunch::Active { grid, .. } => Ok(Some(match (launch.grid, grid) {
            (Some((buffer, offset)), None) => Dispatch::Indirect(buffer, offset),
            (None, Some(groups)) => Dispatch::Direct { base, groups },
            _ => unreachable!("DirectLaunchContract matches LaunchGrid variant"),
        })),
    }
}

fn begin(
    device: &Device,
    command: vk::CommandBuffer,
    flags: vk::CommandBufferUsageFlags,
    inheritance: Option<&vk::CommandBufferInheritanceInfo<'_>>,
) -> Result<(), ExecutionError> {
    let mut info = vk::CommandBufferBeginInfo::default().flags(flags);
    if let Some(inheritance) = inheritance {
        info = info.inheritance_info(inheritance);
    }
    memory_call(
        unsafe { device.inner.device.begin_command_buffer(command, &info) },
        "vkBeginCommandBuffer",
        0,
        &device.inner.memory,
        ExecutionError::SubmissionFailed,
    )
}

/// Allocate and begin the secondary command buffer of one graph segment.
fn open_segment(device: &Device) -> Result<vk::CommandBuffer, ExecutionError> {
    let mut recording = device.recording()?;
    let command = device.command(&mut recording, vk::CommandBufferLevel::SECONDARY)?;
    let inheritance = vk::CommandBufferInheritanceInfo::default();
    let begun = begin(
        device,
        command,
        vk::CommandBufferUsageFlags::SIMULTANEOUS_USE,
        Some(&inheritance),
    );
    if begun.is_ok() {
        // Make every secondary segment self-contained for prior device and
        // host writes (including `graph.arguments`) on entry, without relying
        // on the driver propagating primary CB lazy flush bits across
        // `vkCmdExecuteCommands` into nested IB2 streams (e.g. Mesa RADV GFX11).
        unsafe {
            emit_barrier(&device.inner.device, command, batch_leading_barrier_scope());
        }
    }
    // Released before an error retires the command buffer under this lock.
    drop(recording);
    if let Err(error) = begun {
        device.retire(Retired {
            value: 0,
            command: Some(RetiredCommand::Secondary(command)),
            queries: None,
            arguments: Vec::new(),
            _wait_owners: Vec::new(),
        });
        return Err(error);
    }
    Ok(command)
}

/// Forms a [`DirectGraph`]: the launches of one submission, in order, with
/// their argument blocks fixed, in one or more segments.
pub struct DirectGraphBuilder {
    device: Device,
    /// Heap usage and held memory when recording began.
    mark: (u64, u64),
    /// Becomes the graph; dropping an abandoned builder drops this directly,
    /// retiring its command buffers and argument chunks unsubmitted.
    graph: GraphInner,
    /// The secondary command buffer currently open for recording (also the
    /// last element of `graph.commands`), opened lazily on the first launch
    /// recorded into the current segment so empty segments never allocate or
    /// execute a zero-command secondary command buffer.
    current: Option<vk::CommandBuffer>,
    /// Bytes used in the last chunk of `graph.arguments`.
    arguments_used: u64,
    /// Each launch's argument block, in launch order.
    blocks: Vec<Block>,
    barrier_state: BarrierState,
    /// Compute barriers recorded between launches in this graph.
    barriers: usize,
    /// The launches recorded so far ([`DirectGraph::census`]).
    launches: GraphCensus,
}

impl DirectGraphBuilder {
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        let mark = device.inner.unheld_mark();
        Ok(Self {
            device: device.clone(),
            mark,
            graph: GraphInner {
                device: device.clone(),
                commands: vec![None],
                arguments: Vec::new(),
                blocks: Mutex::new(Vec::new()),
                pipelines: Vec::new(),
                pipeline_handles: Vec::new(),
                last_use: AtomicU64::new(0),
            },
            current: None,
            arguments_used: ARGUMENT_CHUNK_BYTES,
            blocks: Vec::new(),
            barrier_state: BarrierState::Idle,
            barriers: 0,
            launches: GraphCensus::default(),
        })
    }

    fn end_segment(&mut self, command: vk::CommandBuffer) -> Result<(), ExecutionError> {
        let recording = self.device.locked();
        // Flush compute BDA writes before exiting the secondary CB so the
        // primary CB's trailing barrier or next segment never observes stale
        // L2 lines across IB2 boundaries on RADV GFX11.
        if self.barrier_state == BarrierState::ComputePending {
            unsafe {
                emit_barrier(
                    &self.device.inner.device,
                    command,
                    compute_to_compute_barrier_scope(),
                );
            }
            self.barrier_state = BarrierState::PostBarrier;
        }
        let ended = memory_call(
            unsafe { self.device.inner.device.end_command_buffer(command) },
            "vkEndCommandBuffer",
            0,
            &self.device.inner.memory,
            ExecutionError::SubmissionFailed,
        );
        drop(recording);
        ended
    }

    /// End the current segment and begin the next: launches added from now
    /// on can be replayed apart from those added before, in their own queue
    /// submission. Segments share the graph's argument blocks, and a
    /// segment's first launch still follows the previous launch's writes.
    pub fn segment(&mut self) -> Result<(), ExecutionError> {
        if let Some(command) = self.current.take() {
            self.end_segment(command)?;
        }
        self.graph.commands.push(None);
        Ok(())
    }

    /// Append a launch after a compute barrier (serialized after every launch
    /// added before it); an empty direct grid adds nothing.
    pub fn launch(&mut self, launch: &DirectLaunch<'_>) -> Result<(), ExecutionError> {
        self.launch_at(launch, [0; 3])
    }

    /// Dispatch a direct grid starting at the specified workgroup IDs.
    /// Shader workgroup counts describe this dispatch's extent.
    pub fn launch_at(
        &mut self,
        launch: &DirectLaunch<'_>,
        base: [u32; 3],
    ) -> Result<(), ExecutionError> {
        self.launch_at_with_barrier(launch, base, true)
    }

    /// Append a launch, emitting a compute barrier before it when
    /// `barrier_before` is true and an earlier launch has been recorded;
    /// an empty direct grid adds nothing.
    pub fn launch_with_barrier(
        &mut self,
        launch: &DirectLaunch<'_>,
        barrier_before: bool,
    ) -> Result<(), ExecutionError> {
        self.launch_at_with_barrier(launch, [0; 3], barrier_before)
    }

    /// Apply the same synchronization policy as [`Self::launch_with_barrier`]
    /// to a dispatch with an explicit workgroup origin.
    pub fn launch_at_with_barrier(
        &mut self,
        launch: &DirectLaunch<'_>,
        base: [u32; 3],
        barrier_before: bool,
    ) -> Result<(), ExecutionError> {
        let Some(dispatch) = validate_launch(&self.device, launch, base)? else {
            return Ok(());
        };
        let is_indirect = dispatch.is_indirect();
        let current = match self.current {
            Some(command) => command,
            None => {
                let command = open_segment(&self.device)?;
                *self
                    .graph
                    .commands
                    .last_mut()
                    .expect("a graph builder always has a current segment") = Some(Segment {
                    command,
                    has_indirect: false,
                });
                self.current = Some(command);
                // `open_segment` emits `batch_leading_barrier_scope()` at entry.
                self.barrier_state = BarrierState::PostBarrier;
                command
            }
        };
        if is_indirect {
            self.graph
                .commands
                .last_mut()
                .expect("a graph builder always has a current segment")
                .as_mut()
                .expect("current segment is open")
                .has_indirect = true;
        }
        let mut recording = self.device.locked();
        let (address, block) = write_block_into(
            &mut self.graph.arguments,
            &mut self.arguments_used,
            &self.device,
            &mut recording,
            launch,
        )?;
        self.blocks.push(block);
        let emit_barrier = self.barrier_state == BarrierState::ComputePending && barrier_before;
        if emit_barrier {
            self.barriers += 1;
        }
        let owner = launch.module.owner();
        if !self
            .graph
            .pipelines
            .iter()
            .any(|existing| std::sync::Arc::ptr_eq(existing, &owner))
        {
            self.graph.pipelines.push(owner);
        }
        let pipeline_handle = launch.module.pipeline_handle(launch.function);
        if !self.graph.pipeline_handles.contains(&pipeline_handle) {
            self.graph.pipeline_handles.push(pipeline_handle);
        }
        unsafe {
            record_launch(
                &self.device,
                current,
                launch,
                address,
                dispatch,
                emit_barrier,
            )
        };
        self.barrier_state = BarrierState::ComputePending;
        let census = GraphCensus::launch(argument_block_bytes(launch.buffers.len() as u64, launch.words.len() as u64));
        self.launches = self
            .launches
            .plus(census)
            .ok_or_else(|| ExecutionError::SubmissionFailed("a graph's launch census overflows".into()))?;
        Ok(())
    }

    /// Finish recording. The device memory recording took beyond blocks
    /// (command memory) and its argument chunks are the graph's; the device
    /// keeps both after the graph is dropped, for the graphs recorded after
    /// it (command buffers it reuses, chunks it hands out again), so they
    /// stay held. Only the command memory is the driver's: the chunks are
    /// charged as the upload blocks they lie in.
    pub fn instantiate(mut self) -> Result<DirectGraph, ExecutionError> {
        if let Some(command) = self.current.take() {
            self.end_segment(command)?;
        }
        let census = GraphCensus::graph(self.launches)
            .ok_or_else(|| ExecutionError::SubmissionFailed("a graph's census overflows".into()))?;
        let inner = &self.device.inner;
        let command = inner.unheld_since(self.mark);
        inner.graphs.fetch_add(command, Ordering::Relaxed);
        let arguments = self.graph.arguments.iter().map(Range::bytes).sum::<u64>();
        let launch_count = self.blocks.len();
        *self.graph.blocks.get_mut().expect("fresh graph blocks lock") = self.blocks;
        Ok(DirectGraph {
            inner: std::sync::Arc::new(self.graph),
            launch_count,
            barriers: self.barriers,
            device_bytes: command + arguments,
            census,
        })
    }
}

/// Recorded secondary command buffers (its segments, in launch order) of
/// launches with fixed arguments. One replay replaces its launches'
/// individual recording.
pub struct DirectGraph {
    inner: std::sync::Arc<GraphInner>,
    launch_count: usize,
    /// Compute barriers recorded between launches in this graph.
    barriers: usize,
    device_bytes: u64,
    /// What the graph is made of, as its memory follows it.
    census: GraphCensus,
}

impl DirectGraph {
    pub fn segments(&self) -> usize {
        self.inner.commands.len()
    }

    /// Its launches (each not [`DirectLaunch::is_empty`]).
    pub fn launches(&self) -> usize {
        self.launch_count
    }

    /// Compute barriers recorded between launches in this graph.
    pub fn barriers(&self) -> usize {
        self.barriers
    }

    /// Forget what its argument blocks hold, after a rewrite queued in a
    /// batch that never committed ([`DirectBatch::rebind`]): the next
    /// rebind rewrites every block.
    pub fn unbind(&mut self) {
        let mut blocks = self.inner.blocks.lock().expect("graph blocks lock is never poisoned");
        for block in blocks.iter_mut() {
            block.bytes.clear();
        }
    }

    /// Its launches and their argument blocks' bytes
    /// ([`argument_block_bytes`]).
    pub fn census(&self) -> GraphCensus {
        self.census
    }

    /// The driver's command memory recording it took: what it holds less
    /// its argument chunks.
    pub(crate) fn command_bytes(&self) -> u64 {
        self.device_bytes - self.inner.arguments.iter().map(Range::bytes).sum::<u64>()
    }
}


/// One recorded graph segment: its secondary command buffer and whether any
/// launch in it dispatches indirectly (so a barrier before replaying it must
/// cover `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ`).
struct Segment {
    command: vk::CommandBuffer,
    has_indirect: bool,
}

/// Shared by the graph and the submissions replaying it, so its buffers,
/// argument blocks, and referenced pipelines outlive every replay.
struct GraphInner {
    device: Device,
    commands: Vec<Option<Segment>>,
    arguments: Vec<Range>,
    /// Each launch's argument block as committed on the device once all
    /// submitted batches up to this point run ([`DirectBatch::rebind`]).
    /// Updated only after `vkQueueSubmit` succeeds.
    blocks: Mutex<Vec<Block>>,
    /// Pipeline owners referenced by recorded secondary command buffers,
    /// retired with the graph's last submission on drop.
    pipelines: Vec<std::sync::Arc<crate::formation::PipelineOwner>>,
    /// Deduplicated `vk::Pipeline` handles referenced by recorded secondary
    /// command buffers; bound on the primary command buffer before
    /// `vkCmdExecuteCommands` so drivers (e.g. Mesa RADV) aggregate
    /// `compute_scratch_size_per_wave_needed` / `compute_scratch_waves_wanted`
    /// and emit the compute scratch preamble on the primary queue.
    pipeline_handles: Vec<vk::Pipeline>,
    /// Timeline value of the latest submission that replays it.
    last_use: AtomicU64,
}

impl Drop for GraphInner {
    fn drop(&mut self) {
        let value = self.last_use.load(Ordering::Acquire);
        let mut arguments = std::mem::take(&mut self.arguments);
        let mut owners: Vec<std::sync::Arc<dyn std::any::Any + Send + Sync>> = self
            .pipelines
            .drain(..)
            .map(|owner| owner as std::sync::Arc<dyn std::any::Any + Send + Sync>)
            .collect();
        for segment in self.commands.drain(..).flatten() {
            self.device.retire(Retired {
                value,
                command: Some(RetiredCommand::Secondary(segment.command)),
                queries: None,
                arguments: std::mem::take(&mut arguments),
                _wait_owners: std::mem::take(&mut owners),
            });
        }
        if !arguments.is_empty() || !owners.is_empty() {
            self.device.retire(Retired {
                value,
                command: None,
                queries: None,
                arguments,
                _wait_owners: owners,
            });
        }
    }
}

/// Launches recorded into one primary command buffer and submitted to the
/// device's queue. A leading barrier orders the batch after every earlier
/// submission (its writes to every later read, indirect grids included);
/// each launch follows the previous launch's writes; a trailing barrier
/// makes results visible to the host. Whether it writes device timestamps is
/// its type ([`Timing`]): a [`Measured`] batch resets its queries and
/// stamps its start and end, a [`Timed`] batch also stamps each launch and
/// never replays graphs, and an [`Unmeasured`] one writes none.
pub struct DirectBatch<T: Timing = Measured> {
    device: Device,
    command: vk::CommandBuffer,
    timing: T,
    arguments: BatchArguments,
    /// Current synchronization state of commands recorded into this batch.
    barrier_state: BarrierState,
    /// Whether earlier submissions' writes have been made visible to
    /// `DRAW_INDIRECT` (`INDIRECT_COMMAND_READ`) in this batch. Deferred out of
    /// `DirectBatch::create`'s leading barrier so direct-only batches avoid
    /// RADV `PFP_SYNC_ME` stalls at batch start.
    indirect_synced: bool,
    /// Graphs replayed by this batch; the submission keeps them alive and
    /// records itself as their last use.
    replayed: Vec<std::sync::Arc<GraphInner>>,
    /// Staged argument-block updates recorded via [`Self::rebind`]; committed
    /// into each graph's `blocks` only after `vkQueueSubmit` succeeds.
    pending_rebinds: Vec<(std::sync::Arc<GraphInner>, Vec<Vec<u8>>)>,
    /// Host timelines the batch's queue submission waits on before it runs,
    /// device-signalled timeline semaphores it waits on (e.g. `TransferQueue`
    /// on `side_family`) together with their retained owners, and the ones it
    /// signals once it completes.
    waits: Vec<(vk::Semaphore, u64)>,
    device_waits: Vec<(vk::Semaphore, u64)>,
    device_wait_owners: Vec<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    signals: Vec<(vk::Semaphore, u64)>,
    /// Set by `commit`; an uncommitted batch returns its resources on drop.
    committed: bool,
}

mod sealed {
    pub trait Sealed {}
}

/// Whether a batch writes device timestamps (see [`DirectBatch`]).
pub trait Timing: sealed::Sealed + Sized {
    /// What its submission keeps of them.
    type Stamps;

    /// Its query slice, returned if the batch is dropped uncommitted.
    #[doc(hidden)]
    fn queries(&self) -> Option<QuerySlice>;

    /// Its query slice, returned when the submission is dropped.
    #[doc(hidden)]
    fn stamps_queries(stamps: &Self::Stamps) -> Option<QuerySlice>;

    /// Reset its queries, before the leading barrier.
    #[doc(hidden)]
    fn reset(&self, raw: &ash::Device, command: vk::CommandBuffer);

    /// Stamp the batch's start, after the leading barrier.
    #[doc(hidden)]
    fn start(&mut self, raw: &ash::Device, command: vk::CommandBuffer);

    /// Stamp the batch's end, after the trailing barrier, and keep what its
    /// submission reads.
    #[doc(hidden)]
    fn end(&mut self, raw: &ash::Device, command: vk::CommandBuffer) -> Self::Stamps;

    /// For a timed batch, stamp a launch's start, after the previous
    /// launch's writes where one was recorded, and keep its mark: whether
    /// it did (the launch then needs no barrier of its own).
    #[doc(hidden)]
    fn mark(
        &mut self,
        raw: &ash::Device,
        command: vk::CommandBuffer,
        launched: bool,
        indirect: bool,
    ) -> bool;

    /// For a timed batch, keep an empty launch's place.
    #[doc(hidden)]
    fn skip(&mut self);
}

/// A batch timing mode that can replay recorded graphs ([`Measured`] or
/// [`Unmeasured`]): a [`Timed`] batch times each individual launch and never
/// replays.
pub trait Replayable: Timing {}

/// A batch timing mode that writes start and end device timestamps
/// ([`Measured`] or [`Timed`]).
pub trait HasTimestamps: Timing {
    #[doc(hidden)]
    fn pool(stamps: &Self::Stamps) -> vk::QueryPool;

    #[doc(hidden)]
    fn first_query(stamps: &Self::Stamps) -> u32;

    #[doc(hidden)]
    fn end_query(stamps: &Self::Stamps) -> u32;
}

/// Device timestamps at marks of work on the device's queue
/// ([`DirectBatch::stamp`]): a query of a pool of their own per mark, each
/// reset and written as the queue passes its mark, so the device time
/// between two marks is read once the work has passed both. Marks may lie
/// in different batches of one queue: its timestamps share one domain.
pub struct Stamps {
    device: Device,
    pool: vk::QueryPool,
    marks: u32,
    created_at: Instant,
    recorded_at: Mutex<Vec<Option<Instant>>>,
}

impl Stamps {
    /// The stamps of `marks` marks on `device`.
    pub fn new(device: &Device, marks: usize) -> Result<Self, ExecutionError> {
        let marks = u32::try_from(marks).map_err(|_| ExecutionError::SubmissionFailed("too many timestamp marks".into()))?;
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(marks.max(1));
        let pool = device.inner.vk("vkCreateQueryPool", |raw| unsafe {
            raw.create_query_pool(&info, None)
        })?;
        Ok(Self {
            device: device.clone(),
            pool,
            marks,
            created_at: Instant::now(),
            recorded_at: Mutex::new(vec![None; marks as usize]),
        })
    }

    /// The device seconds from mark `from` to mark `to`, once the queue has
    /// passed both.
    pub fn seconds(&self, from: usize, to: usize) -> Result<f64, ExecutionError> {
        let values = self
            .device
            .inner
            .query_timestamps_after_completion(self.pool, 0, self.marks)?;
        let observed_at = Instant::now();
        let started_at = self
            .recorded_at
            .lock()
            .expect("stamp recording lock is never poisoned")[from]
            .unwrap_or(self.created_at);
        let limits = self.device.info().limits;
        let domain =
            TimestampDomain::from_limits(limits.timestamp_valid_bits, limits.timestamp_period)?;
        domain.unsigned_seconds(
            values[from],
            values[to],
            observed_at.saturating_duration_since(started_at),
        )
    }
}

impl Drop for Stamps {
    fn drop(&mut self) {
        // The work that wrote them has completed or never ran: its owner
        // retires it before the stamps it holds.
        unsafe { self.device.inner.device.destroy_query_pool(self.pool, None) };
    }
}

/// Query slice and write cursor shared by [`Measured`] and [`Timed`] batches.
struct TimestampQueries {
    slice: QuerySlice,
    /// Queries written so far relative to `slice.first` (0 is the batch start).
    written: u32,
}

impl TimestampQueries {
    fn open_measured(device: &Device, recording: &mut Recording) -> Result<Self, ExecutionError> {
        Ok(Self {
            slice: device.measured_queries(recording)?,
            written: 0,
        })
    }

    fn open(device: &Device, recording: &mut Recording, count: u32) -> Result<Self, ExecutionError> {
        Ok(Self {
            slice: device.queries(recording, count)?,
            written: 0,
        })
    }

    fn reset(&self, raw: &ash::Device, command: vk::CommandBuffer) {
        unsafe { raw.cmd_reset_query_pool(command, self.slice.pool(), self.slice.first(), self.slice.count()) };
    }

    fn stamp(&mut self, raw: &ash::Device, command: vk::CommandBuffer) -> u32 {
        let relative = self.written;
        unsafe {
            raw.cmd_write_timestamp2(
                command,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.slice.pool(),
                self.slice.first() + relative,
            )
        };
        self.written += 1;
        relative
    }
}

/// A batch that writes its start and end timestamps: its submission's device
/// interval is known.
pub struct Measured {
    queries: TimestampQueries,
}

/// A measurement batch that writes its start and end timestamps and one before
/// each launch: each launch's device interval is known. Never replays graphs.
pub struct Timed {
    queries: TimestampQueries,
    /// Per `launch` call, the query written just before the launch (absent for
    /// an empty launch).
    marks: Vec<Option<u32>>,
}

/// A batch that writes no timestamp and resets no query.
pub struct Unmeasured;

/// What a [`Measured`] submission reads: its query slice and end query
/// relative to `slice.first` (the start is 0).
pub struct MeasuredStamps {
    slice: QuerySlice,
    end: u32,
}

/// What a [`Timed`] submission reads: its query slice, end query relative to
/// `slice.first` (the start is 0), and per-launch marks.
pub struct TimedStamps {
    slice: QuerySlice,
    end: u32,
    marks: Vec<Option<u32>>,
}

impl sealed::Sealed for Measured {}
impl sealed::Sealed for Timed {}
impl sealed::Sealed for Unmeasured {}

impl Replayable for Measured {}
impl Replayable for Unmeasured {}

impl HasTimestamps for Measured {
    fn pool(stamps: &MeasuredStamps) -> vk::QueryPool {
        stamps.slice.pool()
    }

    fn first_query(stamps: &MeasuredStamps) -> u32 {
        stamps.slice.first()
    }

    fn end_query(stamps: &MeasuredStamps) -> u32 {
        stamps.end
    }
}

impl HasTimestamps for Timed {
    fn pool(stamps: &TimedStamps) -> vk::QueryPool {
        stamps.slice.pool()
    }

    fn first_query(stamps: &TimedStamps) -> u32 {
        stamps.slice.first()
    }

    fn end_query(stamps: &TimedStamps) -> u32 {
        stamps.end
    }
}

impl Measured {
    fn open(device: &Device, recording: &mut Recording) -> Result<Self, ExecutionError> {
        Ok(Self {
            queries: TimestampQueries::open_measured(device, recording)?,
        })
    }
}

impl Timed {
    fn open(device: &Device, recording: &mut Recording, launches: usize) -> Result<Self, ExecutionError> {
        let queries = launches
            .checked_add(2)
            .and_then(|count| u32::try_from(count).ok())
            .ok_or_else(|| ExecutionError::SubmissionFailed("too many timed launches".into()))?;
        Ok(Self {
            queries: TimestampQueries::open(device, recording, queries)?,
            marks: Vec::with_capacity(launches),
        })
    }
}

impl Timing for Measured {
    type Stamps = MeasuredStamps;

    fn queries(&self) -> Option<QuerySlice> {
        Some(self.queries.slice)
    }

    fn stamps_queries(stamps: &MeasuredStamps) -> Option<QuerySlice> {
        Some(stamps.slice)
    }

    fn reset(&self, raw: &ash::Device, command: vk::CommandBuffer) {
        self.queries.reset(raw, command);
    }

    fn start(&mut self, raw: &ash::Device, command: vk::CommandBuffer) {
        self.queries.stamp(raw, command);
    }

    fn end(&mut self, raw: &ash::Device, command: vk::CommandBuffer) -> MeasuredStamps {
        MeasuredStamps {
            slice: self.queries.slice,
            end: self.queries.stamp(raw, command),
        }
    }

    fn mark(&mut self, _: &ash::Device, _: vk::CommandBuffer, _: bool, _: bool) -> bool {
        false
    }

    fn skip(&mut self) {}
}

impl Timing for Timed {
    type Stamps = TimedStamps;

    fn queries(&self) -> Option<QuerySlice> {
        Some(self.queries.slice)
    }

    fn stamps_queries(stamps: &TimedStamps) -> Option<QuerySlice> {
        Some(stamps.slice)
    }

    fn reset(&self, raw: &ash::Device, command: vk::CommandBuffer) {
        self.queries.reset(raw, command);
    }

    fn start(&mut self, raw: &ash::Device, command: vk::CommandBuffer) {
        self.queries.stamp(raw, command);
    }

    fn end(&mut self, raw: &ash::Device, command: vk::CommandBuffer) -> TimedStamps {
        TimedStamps {
            slice: self.queries.slice,
            end: self.queries.stamp(raw, command),
            marks: std::mem::take(&mut self.marks),
        }
    }

    fn mark(
        &mut self,
        raw: &ash::Device,
        command: vk::CommandBuffer,
        launched: bool,
        indirect: bool,
    ) -> bool {
        if launched {
            unsafe {
                if indirect {
                    compute_to_indirect_barrier(raw, command);
                } else {
                    compute_to_compute_barrier(raw, command);
                }
            }
        }
        let mark = self.queries.stamp(raw, command);
        self.marks.push(Some(mark));
        true
    }

    fn skip(&mut self) {
        self.marks.push(None);
    }
}

impl Timing for Unmeasured {
    type Stamps = ();

    fn queries(&self) -> Option<QuerySlice> {
        None
    }

    fn stamps_queries(_: &()) -> Option<QuerySlice> {
        None
    }

    fn reset(&self, _: &ash::Device, _: vk::CommandBuffer) {}

    fn start(&mut self, _: &ash::Device, _: vk::CommandBuffer) {}

    fn end(&mut self, _: &ash::Device, _: vk::CommandBuffer) {}

    fn mark(&mut self, _: &ash::Device, _: vk::CommandBuffer, _: bool, _: bool) -> bool {
        false
    }

    fn skip(&mut self) {}
}

/// Which side raises a host timeline, so a batch can only wait on what the
/// host raises and only signal what the host waits on: a gate no device
/// signal can satisfy, by type.
pub trait Side: sealed::Sealed {}

/// The host raises the timeline ([`HostTimeline::signal`]) and the device's
/// submissions wait on it ([`DirectBatch::wait_timeline`]): a gate.
pub enum Gate {}

/// The device's submissions raise the timeline
/// ([`DirectBatch::signal_timeline`]) and the host waits on it
/// ([`HostTimeline::wait`]).
pub enum Reached {}

impl sealed::Sealed for Gate {}
impl sealed::Sealed for Reached {}
impl Side for Gate {}
impl Side for Reached {}

/// A timeline semaphore between the host and the device's queue
/// submissions, raised by side `S`.
pub struct HostTimeline<S: Side> {
    device: Device,
    semaphore: vk::Semaphore,
    side: std::marker::PhantomData<fn() -> S>,
}

impl<S: Side> HostTimeline<S> {
    /// A timeline at 0.
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        let mut timeline = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let semaphore = device.inner.vk("vkCreateSemaphore", |raw| unsafe {
            raw.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                None,
            )
        })?;
        Ok(Self {
            device: device.clone(),
            semaphore,
            side: std::marker::PhantomData,
        })
    }

    /// Raise the timeline to `value` from the host; a value it has reached
    /// already changes nothing. A device's timeline ([`Reached`]) is raised
    /// so only by a host that plays the device (a test). Precondition: no
    /// other signal of the timeline runs at once (`vkSignalSemaphore`'s
    /// value must exceed the semaphore's, which a concurrent signal may
    /// pass between this one's read and its signal).
    ///
    /// Host writes made before the signal are visible to the device work
    /// that waits on `value` (`DirectBatch::wait_timeline`):
    /// - the writes are to `HOST_COHERENT` memory (every upload allocation,
    ///   `Memory::new`, which host-shared tensors are), so they are
    ///   available in the host domain without `vkFlushMappedMemoryRanges`
    ///   (spec, "Host Access to Device Memory Objects": a flush is required
    ///   only of memory without `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`);
    /// - `vkSignalSemaphore`'s first synchronization scope includes every
    ///   host operation that happened-before it (spec, "Semaphore Signaling",
    ///   `vkSignalSemaphore`), and the waiting batch's semaphore wait
    ///   operation's second synchronization and access scopes include every
    ///   command of the batch and all its device memory accesses, at the
    ///   stages of its wait mask (spec, "Semaphore Waiting"), which is
    ///   `COMPUTE_SHADER | ALL_COMMANDS` (`Device::submit_with`).
    pub fn signal(&self, value: u64) -> Result<(), ExecutionError> {
        self.raise(value, GateOpening::Signalled)
    }

    fn raise(&self, value: u64, opening: GateOpening) -> Result<(), ExecutionError> {
        if self.value()? >= value {
            return Ok(());
        }
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(value);
        self.device.inner.vk("vkSignalSemaphore", |device| unsafe {
            device.signal_semaphore(&info)
        })?;
        // The submissions held on this gate go to the queue now
        // (`Device::submit_with`).
        self.device.release(opening);
        Ok(())
    }

    /// The value reached; the device's loss where it cannot say.
    pub fn value(&self) -> Result<u64, ExecutionError> {
        self.device
            .inner
            .vk("vkGetSemaphoreCounterValue", |device| unsafe {
                device.get_semaphore_counter_value(self.semaphore)
            })
    }

    /// Wait at most `timeout` for the timeline to reach `value`; whether it
    /// did, or the device's loss where it cannot say.
    pub fn wait(&self, value: u64, timeout: std::time::Duration) -> Result<bool, ExecutionError> {
        self.device.inner.wait_semaphore(self.semaphore, value, timeout)
    }
}

impl HostTimeline<Gate> {
    /// [`Self::signal`] as a park's answer: the submission waiting on it in
    /// the driver records when it opened and `answer`
    /// ([`DirectSubmission::opened`]).
    pub fn answer(&self, value: u64, answer: ParkAnswer) -> Result<(), ExecutionError> {
        self.raise(value, GateOpening::Answered(answer))
    }
}

impl<S: Side> Drop for HostTimeline<S> {
    /// A submission may still wait on or signal the semaphore: every one
    /// submitted so far completes first. Precondition: every value a
    /// submission waits on was signaled, or is signaled by one before it.
    /// Where the wait fails (the device is lost) the semaphore is never
    /// destroyed: a submission may still use it.
    fn drop(&mut self) {
        if self.device.ended(self.device.submitted()).is_ok() {
            unsafe { self.device.inner.device.destroy_semaphore(self.semaphore, None) };
        }
    }
}

impl DirectBatch<Measured> {
    /// A batch that stamps its start and end.
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        Self::create(device, Measured::open)
    }
}

impl DirectBatch<Timed> {
    /// A measurement batch that writes a timestamp before every launch, so
    /// each launch's device interval is known; `launches` bounds the calls
    /// of `launch` and `skip`. A timed batch attributes time but does not
    /// measure production, and never replays.
    pub fn timed(device: &Device, launches: usize) -> Result<Self, ExecutionError> {
        Self::create(device, |device, recording| Timed::open(device, recording, launches))
    }
}

impl DirectBatch<Unmeasured> {
    /// A batch that writes no timestamp.
    pub fn unmeasured(device: &Device) -> Result<Self, ExecutionError> {
        Self::create(device, |_, _| Ok(Unmeasured))
    }

    /// A batch that writes no timestamp, returning `Ok(None)` immediately
    /// without blocking on `wait_held_room` if a host-gated submission is
    /// already parked on `device`. Paired with [`Self::commit_if_unheld`] for
    /// atomic non-blocking submission (`Slots::adopt` copies).
    pub fn unmeasured_if_unheld(device: &Device) -> Result<Option<Self>, ExecutionError> {
        if device.has_parked_host_gate() {
            return Ok(None);
        }
        Self::create_with_backpressure(device, false, |_, _| Ok(Unmeasured)).map(Some)
    }

    /// A batch that writes no timestamp and never blocks on `wait_held_room`:
    /// used by `Slots::adopt` Phase 4 table-pointer updates while `AdoptFence`
    /// is in `Pending`, so table repoints cannot stall behind a full host hold.
    pub fn unmeasured_without_held_wait(device: &Device) -> Result<Self, ExecutionError> {
        Self::create_with_backpressure(device, false, |_, _| Ok(Unmeasured))
    }
}

impl<T: Timing> DirectBatch<T> {
    /// Pack the next slice into the same argument storage as `previous`.
    /// A single batch keeps its allocation local and pays no sharing cost.
    pub fn continue_arguments_from<U: Timing>(&mut self, previous: &mut DirectBatch<U>) {
        assert!(Arc::ptr_eq(&self.device.inner, &previous.device.inner), "a split stays on one Vulkan device");
        assert!(
            self.barrier_state == BarrierState::Idle && matches!(&self.arguments, BatchArguments::Private(a) if a.chunks.is_empty()),
            "only an empty primary can join another batch's argument storage"
        );
        self.arguments = previous.arguments.share(&previous.device);
    }

    fn create(
        device: &Device,
        open: impl FnOnce(&Device, &mut Recording) -> Result<T, ExecutionError>,
    ) -> Result<Self, ExecutionError> {
        Self::create_with_backpressure(device, true, open)
    }

    fn create_with_backpressure(
        device: &Device,
        wait_held_room: bool,
        open: impl FnOnce(&Device, &mut Recording) -> Result<T, ExecutionError>,
    ) -> Result<Self, ExecutionError> {
        // Apply backpressure before allocating driver command buffers when the
        // host hold behind a shut gate is full.
        if wait_held_room {
            device.wait_held_room()?;
        }
        let mut recording = device.recording()?;
        let command = device.command(&mut recording, vk::CommandBufferLevel::PRIMARY)?;
        let timing = match open(device, &mut recording) {
            Ok(timing) => timing,
            Err(error) => {
                recording.free_command(&device.inner.device, command);
                return Err(error);
            }
        };
        let mut batch = Self {
            device: device.clone(),
            command,
            timing,
            arguments: BatchArguments::Private(Arguments::new()),
            barrier_state: BarrierState::Idle,
            indirect_synced: false,
            replayed: Vec::new(),
            pending_rebinds: Vec::new(),
            waits: Vec::new(),
            device_waits: Vec::new(),
            device_wait_owners: Vec::new(),
            signals: Vec::new(),
            committed: false,
        };
        let begun = begin(
            device,
            command,
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            None,
        );
        if begun.is_ok() {
            let raw = &device.inner.device;
            batch.timing.reset(raw, command);
            // After every earlier submission's and host's writes (whose
            // trailing barrier reaches only the host; host writes to mapped
            // `Contract::Shared` / `Upload` / `Words` pool ranges need explicit
            // `HOST | HOST_WRITE` visibility so GPU L0/L1/L2 caches do not
            // serve stale lines), for compute and transfer reads and writes of
            // this batch. `DRAW_INDIRECT` visibility is deferred until the
            // first indirect dispatch or replay (`indirect_synced`) so
            // direct-only batches avoid RADV `PFP_SYNC_ME` stalls.
            unsafe {
                emit_barrier(raw, command, batch_leading_barrier_scope());
            }
            batch.timing.start(raw, command);
        }
        // Released before an error drops the batch, which retires under it.
        drop(recording);
        begun.map(|()| batch)
    }

    /// The batch's queue submission waits, before any of its work, until
    /// `timeline` reaches `value`: the host gate, which only the host raises
    /// ([`HostTimeline::signal`]); until then the submission waits in the
    /// driver, or, behind another that does, on the host, as every one
    /// after it does (`Device::submit_with`). Precondition:
    /// nothing is recorded in the batch yet.
    pub fn wait_timeline(&mut self, timeline: &HostTimeline<Gate>, value: u64) {
        assert!(
            self.barrier_state == BarrierState::Idle,
            "DirectBatch::wait_timeline precondition: the batch records nothing yet"
        );
        self.waits.push((timeline.semaphore, value));
    }

    /// Wait on a device-signalled timeline semaphore (such as `TransferQueue`'s
    /// timeline on `side_family`) before this batch's compute shaders, indirect
    /// dispatch reads, or transfers execute (`vkQueueSubmit2` wait at
    /// `COMPUTE_SHADER | DRAW_INDIRECT | TRANSFER`). Because the producer's
    /// signal is already submitted on the device, this wait does not trigger
    /// the host-gate hold. Precondition: nothing is recorded in the batch yet.
    pub fn wait_device_semaphore(&mut self, semaphore: vk::Semaphore, value: u64) {
        assert!(
            self.barrier_state == BarrierState::Idle,
            "DirectBatch::wait_device_semaphore precondition: the batch records nothing yet"
        );
        if let Some((_, existing)) = self.device_waits.iter_mut().find(|(sem, _)| *sem == semaphore) {
            *existing = (*existing).max(value);
        } else {
            self.device_waits.push((semaphore, value));
        }
    }

    /// [`Self::wait_device_semaphore`], also retaining `owner` (e.g.
    /// `Arc<TransferQueue>`) until this submission retires on the GPU so the
    /// waited `vk::Semaphore` stays alive even if the caller drops its own
    /// handle while the batch is parked behind a host gate or in flight.
    pub fn wait_device_semaphore_owned(
        &mut self,
        semaphore: vk::Semaphore,
        value: u64,
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) {
        self.wait_device_semaphore(semaphore, value);
        if !self
            .device_wait_owners
            .iter()
            .any(|existing| std::sync::Arc::ptr_eq(existing, &owner))
        {
            self.device_wait_owners.push(owner);
        }
    }

    /// `timeline` reaches `value` once the batch's queue submission
    /// completes. Precondition: the batch records nothing after this.
    pub fn signal_timeline(&mut self, timeline: &HostTimeline<Reached>, value: u64) {
        self.signals.push((timeline.semaphore, value));
    }

    /// Record a launch that does no device work (inactive, or an empty
    /// grid): nothing is recorded, and a timed batch keeps its place with no
    /// interval.
    pub fn skip(&mut self) {
        self.timing.skip();
    }

    pub fn launch(&mut self, launch: &DirectLaunch<'_>) -> Result<(), ExecutionError> {
        self.launch_at(launch, [0; 3])
    }

    /// Dispatch a direct grid starting at the specified workgroup IDs.
    /// Shader workgroup counts describe this dispatch's extent.
    pub fn launch_at(
        &mut self,
        launch: &DirectLaunch<'_>,
        base: [u32; 3],
    ) -> Result<(), ExecutionError> {
        self.launch_at_with_barrier(launch, base, true)
    }

    /// Record a launch, emitting a compute barrier before it when
    /// `barrier_before` is true and an earlier launch has been recorded. A
    /// [`Timed`] batch always barriers and stamps before each launch.
    pub fn launch_with_barrier(
        &mut self,
        launch: &DirectLaunch<'_>,
        barrier_before: bool,
    ) -> Result<(), ExecutionError> {
        self.launch_at_with_barrier(launch, [0; 3], barrier_before)
    }

    /// Apply the same synchronization policy as [`Self::launch_with_barrier`]
    /// to a dispatch with an explicit workgroup origin.
    pub fn launch_at_with_barrier(
        &mut self,
        launch: &DirectLaunch<'_>,
        base: [u32; 3],
        barrier_before: bool,
    ) -> Result<(), ExecutionError> {
        let Some(dispatch) = validate_launch(&self.device, launch, base)? else {
            self.skip();
            return Ok(());
        };
        let mut recording = self.device.locked();
        let address = self.arguments.write(&self.device, &mut recording, launch)?;
        let owner: std::sync::Arc<dyn std::any::Any + Send + Sync> = launch.module.owner();
        if !self
            .device_wait_owners
            .iter()
            .any(|existing| std::sync::Arc::ptr_eq(existing, &owner))
        {
            self.device_wait_owners.push(owner);
        }
        if dispatch.is_indirect() && !self.indirect_synced {
            unsafe {
                emit_barrier(
                    &self.device.inner.device,
                    self.command,
                    prior_to_indirect_barrier_scope(),
                );
            }
            self.indirect_synced = true;
        }
        let need_barrier = self.barrier_state == BarrierState::ComputePending;
        if self.timing.mark(
            &self.device.inner.device,
            self.command,
            need_barrier,
            dispatch.is_indirect(),
        ) {
            unsafe { record_launch(&self.device, self.command, launch, address, dispatch, false) };
        } else {
            unsafe {
                record_launch(
                    &self.device,
                    self.command,
                    launch,
                    address,
                    dispatch,
                    need_barrier && barrier_before,
                )
            };
        }
        self.barrier_state = BarrierState::ComputePending;
        Ok(())
    }

    /// Copy each of `copies` (`bytes` bytes of a source end into a
    /// destination end, `vkCmdCopyBuffer`) and then set each of `words` (the
    /// 8-byte word at an end, its value carried in the command buffer,
    /// `vkCmdUpdateBuffer`), in queue order: after every earlier
    /// submission's work (the batch's leading barrier) and this batch's
    /// launches, before every later use, the host's included once the
    /// submission completes. Nothing is written through a mapping, which
    /// work in flight may still read. A copy or word outside its buffer, or
    /// a word not 8-byte aligned, is refused before anything is recorded.
    pub fn transfer(
        &mut self,
        copies: &[(crate::transfer::TransferEnd<'_>, crate::transfer::TransferEnd<'_>, u64)],
        words: &[(crate::transfer::TransferEnd<'_>, u64)],
    ) -> Result<(), ExecutionError> {
        let copies = copies
            .iter()
            .filter(|(_, _, bytes)| *bytes > 0)
            .map(|(source, destination, bytes)| {
                let ((source, source_offset), (destination, destination_offset)) = (source.span(*bytes)?, destination.span(*bytes)?);
                Ok((source, destination, vk::BufferCopy { src_offset: source_offset, dst_offset: destination_offset, size: *bytes }))
            })
            .collect::<Result<Vec<_>, ExecutionError>>()?;
        let words = words
            .iter()
            .map(|(end, value)| {
                let (buffer, offset) = end.span(8)?;
                if offset % 8 != 0 {
                    return Err(ExecutionError::SubmissionFailed("a transferred word is not 8-byte aligned".into()));
                }
                Ok((buffer, offset, value.to_le_bytes()))
            })
            .collect::<Result<Vec<_>, ExecutionError>>()?;
        let _recording = self.device.locked();
        let raw = &self.device.inner.device;
        unsafe {
            if self.barrier_state == BarrierState::ComputePending {
                emit_barrier(raw, self.command, transfer_pre_barrier_scope());
            }
            let mut tracker = crate::transfer::TransferBarrierTracker::new();
            for (source, destination, region) in &copies {
                tracker.before_copy(raw, self.command, *source, *destination, *region);
                raw.cmd_copy_buffer(self.command, *source, *destination, std::slice::from_ref(region));
            }
            for (buffer, offset, bytes) in &words {
                tracker.before_signal(raw, self.command, *buffer, *offset, bytes.len() as u64);
                cmd_update_buffer(raw, self.command, *buffer, *offset, bytes);
            }
            // The copies' and words' writes to what follows: this batch's
            // launches (indirect dispatch grids included), and the host once
            // the submission completes (a later submission's own leading
            // barrier orders its reads).
            emit_barrier(raw, self.command, transfer_post_barrier_scope());
        }
        if self.barrier_state == BarrierState::Idle {
            self.barrier_state = BarrierState::PostBarrier;
        }
        Ok(())
    }

    /// Stamp mark `mark` of `stamps` once the queue's preceding work
    /// completes ([`Stamps`]).
    pub fn stamp(&mut self, stamps: &Stamps, mark: usize) {
        let _recording = self.device.locked();
        let raw = &self.device.inner.device;
        let query = u32::try_from(mark).expect("a mark of its stamps");
        stamps
            .recorded_at
            .lock()
            .expect("stamp recording lock is never poisoned")[mark] = Some(Instant::now());
        unsafe {
            raw.cmd_reset_query_pool(self.command, stamps.pool, query, 1);
            raw.cmd_write_timestamp2(self.command, vk::PipelineStageFlags2::ALL_COMMANDS, stamps.pool, query);
        }
    }

    /// Submit without waiting.
    pub fn commit(self) -> Result<DirectSubmission<T>, ExecutionError> {
        self.commit_by(|device, command, waits, device_waits, signals, handed| {
            device.submit_with(command, waits, device_waits, signals, handed).map(Some)
        }).map(|submission| submission.expect("unconditional submission"))
    }

    /// Submit without waiting iff no host-gated submission is currently parked
    /// in `queue.waiting` or holding entries in `queue.held`. When a host gate
    /// is parked, returns `Ok(None)` and immediately recycles the primary
    /// command buffer on drop without enqueueing anything behind the gate.
    pub fn commit_if_unheld(self) -> Result<Option<DirectSubmission<T>>, ExecutionError> {
        self.commit_by(Device::submit_with_if_unheld)
    }

    fn commit_by(
        mut self,
        submit: impl FnOnce(
            &Device,
            vk::CommandBuffer,
            &[(vk::Semaphore, u64)],
            &[(vk::Semaphore, u64)],
            &[(vk::Semaphore, u64)],
            Handed,
        ) -> Result<Option<u64>, ExecutionError>,
    ) -> Result<Option<DirectSubmission<T>>, ExecutionError> {
        let stamps = self.end_command()?;
        let handed = Handed::default();
        match submit(&self.device, self.command, &self.waits, &self.device_waits, &self.signals, handed.clone()) {
            Ok(Some(value)) => Ok(Some(self.finalize_committed(value, stamps, handed))),
            Ok(None) => Ok(None),
            Err(error) => {
                if error.is_unfenced() {
                    // GPU state of any staged argument-block rebinds is unknown;
                    // clear committed snapshots so future rebinds rewrite them.
                    for (inner, _) in &self.pending_rebinds {
                        let mut blocks = inner.blocks.lock().expect("graph blocks lock is never poisoned");
                        for block in blocks.iter_mut() {
                            block.bytes.clear();
                        }
                    }
                    // No timeline point is safe for recycling the primary,
                    // argument buffers, graphs or foreign wait semaphores.
                    std::mem::forget(self);
                }
                Err(error)
            }
        }
    }

    fn end_command(&mut self) -> Result<T::Stamps, ExecutionError> {
        let recording = self.device.locked();
        let raw = &self.device.inner.device;
        // The batch's writes to the host. A later submission's reads follow
        // them by its own leading barrier.
        unsafe {
            emit_barrier(raw, self.command, batch_trailing_barrier_scope());
        }
        let stamps = self.timing.end(raw, self.command);
        let ended = self.device.inner.vk("vkEndCommandBuffer", |raw| unsafe {
            raw.end_command_buffer(self.command)
        });
        drop(recording);
        ended?;
        Ok(stamps)
    }

    fn finalize_committed(&mut self, value: u64, stamps: T::Stamps, handed: Handed) -> DirectSubmission<T> {
        for (inner, staged) in self.pending_rebinds.drain(..) {
            let mut blocks = inner.blocks.lock().expect("graph blocks lock is never poisoned");
            for (held, bytes) in blocks.iter_mut().zip(staged) {
                held.bytes = bytes;
            }
        }
        for graph in &self.replayed {
            graph.last_use.fetch_max(value, Ordering::AcqRel);
        }
        self.committed = true;
        // Retire the primary command buffer and argument chunks immediately at
        // `value` rather than waiting for `DirectSubmission::drop`: neither is
        // read after submission, so completed work recycles its command buffer
        // even while callers retain completion handles.
        self.device.retire(Retired {
            value,
            command: Some(RetiredCommand::Primary(self.command)),
            queries: None,
            arguments: self.arguments.retire_at(value),
            _wait_owners: std::mem::take(&mut self.device_wait_owners),
        });
        DirectSubmission {
            device: self.device.clone(),
            value,
            _graphs: std::mem::take(&mut self.replayed),
            stamps,
            handed,
            completed_at: OnceLock::new(),
        }
    }
}

impl<T: Replayable> DirectBatch<T> {
    /// Rewrite, in queue order, the argument blocks of `graph` whose bytes
    /// differ from `blocks` (each launch's [`DirectLaunch::argument_block`],
    /// in launch order), so the graph's launches replayed after this in the
    /// batch, or in a later submission, take them: a graph is recorded once
    /// for its shape and bound to the storage of each replay. The rewrite
    /// follows every earlier use of the blocks (the batch's leading barrier
    /// orders it after earlier submissions, a barrier here after this
    /// batch's launches) and precedes every later one. The bytes are
    /// carried in the command buffer (`vkCmdUpdateBuffer`): nothing is
    /// written through the mapping, which work in flight may still read.
    pub fn rebind(&mut self, graph: &mut DirectGraph, blocks: Vec<Vec<u8>>) -> Result<(), ExecutionError> {
        let graph_blocks = graph.inner.blocks.lock().expect("graph blocks lock is never poisoned");
        assert_eq!(blocks.len(), graph_blocks.len(), "a shape's launches are its graph's");
        for (held, block) in graph_blocks.iter().zip(&blocks) {
            assert!(
                block.len() as u64 <= held.slot_bytes,
                "DirectBatch::rebind precondition: argument block ({} bytes) exceeds its recorded slot ({} bytes)",
                block.len(),
                held.slot_bytes,
            );
            assert_eq!(
                block.len() % 4,
                0,
                "DirectBatch::rebind precondition: argument block ({} bytes) must be a multiple of 4 bytes",
                block.len(),
            );
        }
        let staged_pos = self
            .pending_rebinds
            .iter()
            .position(|(inner, _)| std::sync::Arc::ptr_eq(inner, &graph.inner));
        let unchanged = match staged_pos {
            Some(pos) => self.pending_rebinds[pos]
                .1
                .iter()
                .zip(&blocks)
                .all(|(staged, block)| staged == block),
            None => graph_blocks
                .iter()
                .zip(&blocks)
                .all(|(held, block)| held.bytes == *block),
        };
        if unchanged {
            return Ok(());
        }
        let _recording = self.device.locked();
        let raw = &self.device.inner.device;
        unsafe {
            if self.barrier_state == BarrierState::ComputePending {
                emit_barrier(raw, self.command, rebind_pre_barrier_scope());
            }
            for (idx, (held, block)) in graph_blocks.iter().zip(&blocks).enumerate() {
                let current = match staged_pos {
                    Some(pos) => self.pending_rebinds[pos].1[idx].as_slice(),
                    None => held.bytes.as_slice(),
                };
                if current != block.as_slice() {
                    let chunk = &graph.inner.arguments[held.chunk];
                    cmd_update_buffer(raw, self.command, chunk.raw(), chunk.offset() + held.offset, block);
                }
            }
            emit_barrier(raw, self.command, rebind_post_barrier_scope());
        }
        drop(graph_blocks);
        if let Some(pos) = staged_pos {
            self.pending_rebinds[pos].1 = blocks;
        } else {
            self.pending_rebinds.push((graph.inner.clone(), blocks));
        }
        if self.barrier_state == BarrierState::Idle {
            self.barrier_state = BarrierState::PostBarrier;
        }
        if !self
            .replayed
            .iter()
            .any(|replayed| std::sync::Arc::ptr_eq(replayed, &graph.inner))
        {
            self.replayed.push(graph.inner.clone());
        }
        Ok(())
    }

    /// Execute every launch of `graph` in its order.
    pub fn replay(&mut self, graph: &DirectGraph) -> Result<(), ExecutionError> {
        self.execute(graph, &graph.inner.commands)
    }

    /// Execute the launches of the segments `segments` of `graph`, in order.
    pub fn replay_segments(
        &mut self,
        graph: &DirectGraph,
        segments: std::ops::Range<usize>,
    ) -> Result<(), ExecutionError> {
        self.execute(graph, &graph.inner.commands[segments])
    }

    fn execute(
        &mut self,
        graph: &DirectGraph,
        commands: &[Option<Segment>],
    ) -> Result<(), ExecutionError> {
        let mut active = Vec::new();
        let mut has_indirect = false;
        for segment in commands.iter().flatten() {
            active.push(segment.command);
            has_indirect |= segment.has_indirect;
        }
        if active.is_empty() {
            return Ok(());
        }
        let _recording = self.device.locked();
        let raw = &self.device.inner.device;
        unsafe {
            for &pipeline in &graph.inner.pipeline_handles {
                raw.cmd_bind_pipeline(self.command, vk::PipelineBindPoint::COMPUTE, pipeline);
            }
            if has_indirect && !self.indirect_synced {
                emit_barrier(raw, self.command, prior_to_indirect_barrier_scope());
                self.indirect_synced = true;
            }
            if self.barrier_state == BarrierState::ComputePending {
                if has_indirect {
                    compute_to_indirect_barrier(raw, self.command);
                } else {
                    compute_to_compute_barrier(raw, self.command);
                }
            }
            raw.cmd_execute_commands(self.command, &active);
        }
        self.barrier_state = BarrierState::ComputePending;
        if !self
            .replayed
            .iter()
            .any(|replayed| std::sync::Arc::ptr_eq(replayed, &graph.inner))
        {
            self.replayed.push(graph.inner.clone());
        }
        Ok(())
    }
}

impl<T: Timing> Drop for DirectBatch<T> {
    fn drop(&mut self) {
        if !self.committed {
            // Nothing was submitted: everything is reusable at once.
            self.device.retire(Retired {
                value: 0,
                command: Some(RetiredCommand::Primary(self.command)),
                queries: self.timing.queries(),
                arguments: self.arguments.retire_at(0),
                _wait_owners: Vec::new(),
            });
        }
    }
}

/// Vulkan queue timestamp counter domain derived from `timestampValidBits`
/// and `timestampPeriod`.
///
/// Post-hoc bit masking (`(end - start) & mask`) resolves a single counter
/// wrap but cannot detect multiple wraps or a signed delta crossing half the
/// counter modulus. Every timestamp interpretation therefore requires an
/// independent enclosing host duration:
/// - Unsigned forward intervals (`end - start`) require `host_elapsed < 2^validBits * period`.
/// - Signed relative mapping against a [`TimelineAnchor`] requires `max_separation < 0.5 * 2^validBits * period`.
#[derive(Clone, Copy, Debug)]
struct TimestampDomain {
    valid_bits: u32,
    period_ns: f64,
    mask: u64,
    wrap_seconds: f64,
}

impl TimestampDomain {
    fn from_limits(valid_bits: u32, period_ns: f64) -> Result<Self, ExecutionError> {
        if valid_bits == 0 {
            return Err(ExecutionError::SubmissionFailed(
                "Vulkan queue does not support timestamps (timestampValidBits == 0)".into(),
            ));
        }
        if !period_ns.is_finite() || period_ns <= 0.0 {
            return Err(ExecutionError::SubmissionFailed(format!(
                "invalid Vulkan timestampPeriod ({period_ns} ns)"
            )));
        }
        let bits = valid_bits.min(64);
        let wrap_seconds = 2.0_f64.powi(bits as i32) * (period_ns / 1e9);
        if !wrap_seconds.is_finite() || wrap_seconds <= 0.0 {
            return Err(ExecutionError::SubmissionFailed(format!(
                "invalid Vulkan timestamp wrap period ({wrap_seconds}s for {valid_bits}-bit, {period_ns} ns)"
            )));
        }
        Ok(Self {
            valid_bits: bits,
            period_ns,
            mask: mask(bits),
            wrap_seconds,
        })
    }

    fn half_range_seconds(self) -> f64 {
        0.5 * self.wrap_seconds
    }

    fn unsigned_seconds(
        self,
        start: u64,
        end: u64,
        host_elapsed: Duration,
    ) -> Result<f64, ExecutionError> {
        let host_seconds = host_elapsed.as_secs_f64();
        if host_seconds >= self.wrap_seconds {
            return Err(ExecutionError::SubmissionFailed(format!(
                "Vulkan {}-bit timestamp interval may have wrapped: enclosing host duration {:.6}s >= wrap period {:.6}s (timestampPeriod = {} ns)",
                self.valid_bits, host_seconds, self.wrap_seconds, self.period_ns,
            )));
        }
        let ticks = end.wrapping_sub(start) & self.mask;
        Ok(ticks as f64 * self.period_ns / 1e9)
    }

    fn check_signed_separation(self, max_host_separation: Duration) -> Result<(), ExecutionError> {
        let sep_seconds = max_host_separation.as_secs_f64();
        let half_range = self.half_range_seconds();
        if sep_seconds >= half_range {
            return Err(ExecutionError::SubmissionFailed(format!(
                "Vulkan {}-bit timestamp anchor mapping may have wrapped: enclosing host separation {:.6}s >= half-range {:.6}s (timestampPeriod = {} ns)",
                self.valid_bits, sep_seconds, half_range, self.period_ns,
            )));
        }
        Ok(())
    }

    fn signed_offset_seconds(self, anchor_ticks: u64, ticks: u64) -> f64 {
        let elapsed = ticks.wrapping_sub(anchor_ticks) & self.mask;
        // A tick before the anchor wraps to a huge value: take it negative.
        let signed = if elapsed > self.mask / 2 {
            -(((anchor_ticks.wrapping_sub(ticks)) & self.mask) as f64)
        } else {
            elapsed as f64
        };
        signed * self.period_ns / 1e9
    }
}

/// Exact upper bound on `|t_b - t_a|` for `t_a in [a.0, a.1]` and `t_b in [b.0, b.1]`.
fn enclosing_separation(a: (Instant, Instant), b: (Instant, Instant)) -> Duration {
    b.1.saturating_duration_since(a.0)
        .max(a.1.saturating_duration_since(b.0))
}

/// The samples of a [`TimelineAnchor`].
const ANCHOR_SAMPLES: usize = 16;

/// A batch's device timestamps paired with the host clock: the origin that
/// places device times on the host timeline. Recorded on the idle queue,
/// polled to its completion and paired with the host clock read at once: a
/// blocking wait returns tens of microseconds after the value is reached,
/// which would place every device time as late. The pair read soonest after
/// its batch's end, of [`ANCHOR_SAMPLES`], is the anchor.
pub struct TimelineAnchor {
    ticks: u64,
    host_seconds: f64,
    host_window: (Instant, Instant),
    domain: TimestampDomain,
}

/// Witness that a submission's enclosing host window lies strictly within
/// [`TimelineAnchor`]'s unambiguous signed half-range (`0.5 * 2^validBits * period`).
struct CheckedAnchor<'a>(&'a TimelineAnchor);

impl CheckedAnchor<'_> {
    fn place(&self, ticks: u64) -> f64 {
        self.0.host_seconds + self.0.domain.signed_offset_seconds(self.0.ticks, ticks)
    }
}

impl TimelineAnchor {
    pub fn record(device: &Device, host_clock: impl Fn() -> f64) -> Result<Self, ExecutionError> {
        let limits = device.info().limits;
        let domain =
            TimestampDomain::from_limits(limits.timestamp_valid_bits, limits.timestamp_period)?;
        let mut anchor: Option<Self> = None;
        for _ in 0..ANCHOR_SAMPLES {
            let submission = DirectBatch::new(device)?.commit()?;
            while !submission.completed()? {
                std::hint::spin_loop();
            }
            let host_seconds = host_clock();
            let ticks = submission.timestamps(2)?[1];
            let host_window = submission.enclosing_host_window();
            let sample = Self {
                ticks,
                host_seconds,
                host_window,
                domain,
            };
            // Read before the anchor so far places its end: read sooner
            // after it.
            let sooner = match &anchor {
                None => true,
                Some(anchor) => sample.host_seconds < anchor.verify(sample.host_window)?.place(sample.ticks),
            };
            if sooner {
                anchor = Some(sample);
            }
        }
        Ok(anchor.expect("an anchor takes samples"))
    }

    fn verify(&self, window: (Instant, Instant)) -> Result<CheckedAnchor<'_>, ExecutionError> {
        self.domain
            .check_signed_separation(enclosing_separation(self.host_window, window))?;
        Ok(CheckedAnchor(self))
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Submitted launches, observed through the device's timeline semaphore; a
/// [`Measured`] or [`Timed`] one's timestamps read once it completes.
pub struct DirectSubmission<T: Timing = Measured> {
    device: Device,
    value: u64,
    /// The graphs it replays, alive until it is.
    _graphs: Vec<std::sync::Arc<GraphInner>>,
    stamps: T::Stamps,
    handed: Handed,
    /// First host instant at which completion was observed (`completed() == true` or `finish()`).
    completed_at: OnceLock<Instant>,
}

impl<T: Timing> DirectSubmission<T> {
    /// When the batch was handed to the queue, before and after the call
    /// that took it: at its commit, or, where it was held behind a host
    /// gate, when the gate's raising released it (`None` while it is held,
    /// or where the queue refused it).
    pub fn handed(&self) -> Option<(Instant, Instant)> {
        self.handed.handed.get().copied()
    }

    /// When the host raised the last gate the batch was handed to the queue
    /// waiting on, and why; `None` where it was handed over with its gates
    /// raised (or none), or the queue refused it.
    pub fn opened(&self) -> Option<(Instant, GateOpening)> {
        self.handed.opened.get().copied()
    }

    /// Whether the batch completed, without waiting: `Ok(false)` while it
    /// runs, and its error where the queue refused it or the device is
    /// lost.
    pub fn completed(&self) -> Result<bool, ExecutionError> {
        let done = self.device.reached(self.value)?;
        if done {
            let _ = self.completed_at.set(Instant::now());
        }
        Ok(done)
    }

    /// Wait for the batch to end and report its outcome.
    pub fn finish(&self) -> Result<(), ExecutionError> {
        self.device.wait(self.value)?;
        let _ = self.completed_at.set(Instant::now());
        Ok(())
    }

    /// The `(semaphore, value)` timeline pair this submission signals on
    /// completion, for cross-queue device waits (`TransferQueue::copy_after`).
    pub fn timeline_wait(&self) -> (vk::Semaphore, u64) {
        (self.device.timeline_semaphore(), self.value)
    }

    /// Host monotonic window `[handed_before, completed_at]` that strictly
    /// encloses the submission's GPU execution after `finish()` succeeds.
    fn enclosing_host_window(&self) -> (Instant, Instant) {
        let completed = *self.completed_at.get_or_init(Instant::now);
        let started = self
            .handed()
            .map(|(before, _)| before)
            .expect("completed Vulkan submission has a handover timestamp");
        (started, completed)
    }
}

impl<T: HasTimestamps> DirectSubmission<T> {
    /// The first `count` timestamps of the completed batch.
    fn timestamps(&self, count: u32) -> Result<Vec<u64>, ExecutionError> {
        self.finish()?;
        let pool = T::pool(&self.stamps);
        let first = T::first_query(&self.stamps);
        self.device
            .inner
            .query_timestamps_after_completion(pool, first, count)
    }

    /// Device execution time between the batch's start and end timestamps.
    pub fn device_seconds(&self) -> Result<f64, ExecutionError> {
        let end = T::end_query(&self.stamps);
        let values = self.timestamps(end + 1)?;
        let (started, completed) = self.enclosing_host_window();
        let limits = self.device.info().limits;
        let domain =
            TimestampDomain::from_limits(limits.timestamp_valid_bits, limits.timestamp_period)?;
        domain.unsigned_seconds(
            values[0],
            values[end as usize],
            completed.saturating_duration_since(started),
        )
    }

    /// The completed batch's device interval on the anchor's host clock.
    pub fn device_interval(&self, anchor: &TimelineAnchor) -> Result<(f64, f64), ExecutionError> {
        let end = T::end_query(&self.stamps);
        let values = self.timestamps(end + 1)?;
        let placed = anchor.verify(self.enclosing_host_window())?;
        Ok((placed.place(values[0]), placed.place(values[end as usize])))
    }
}

impl DirectSubmission<Timed> {
    /// Each `launch` call's device interval on the anchor's host clock, in
    /// launch order (`None` for an empty launch). A launch ends where the
    /// next recorded launch (or the batch) ends.
    pub fn launch_intervals(
        &self,
        anchor: &TimelineAnchor,
    ) -> Result<Vec<Option<(f64, f64)>>, ExecutionError> {
        let marks = &self.stamps.marks;
        let values = self.timestamps(self.stamps.end + 1)?;
        let placed = anchor.verify(self.enclosing_host_window())?;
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
                .copied()
                .unwrap_or(self.stamps.end);
            intervals.push(Some((
                placed.place(values[*mark as usize]),
                placed.place(values[end as usize]),
            )));
        }
        Ok(intervals)
    }
}

impl<T: Timing> Drop for DirectSubmission<T> {
    fn drop(&mut self) {
        if let Some(queries) = T::stamps_queries(&self.stamps) {
            self.device.retire(Retired {
                value: self.value,
                command: None,
                queries: Some(queries),
                arguments: Vec::new(),
                _wait_owners: Vec::new(),
            });
        }
    }
}


#[cfg(test)]
mod park_tests {
    //! A submission behind a host gate the host has not raised (a park)
    //! never reaches the driver: on NVIDIA's driver, with one in the queue,
    //! `vkQueueSubmit2` blocks after ~2,000 more submissions (2,182 plain,
    //! 2,046 that each park; RTX 3090, 2026-11-02), and so does every
    //! queue's, the second's included, until the host raises the gate; a
    //! host whose raising waits on a submission then never raises it.
    //! `vkSignalSemaphore` and counter queries still return.

    use super::*;
    use crate::transfer::{TransferEnd, TransferItem, TransferQueue, TransferRun};
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    /// Submissions queued behind the park: past the driver's depth.
    const DEPTH: u64 = 4096;
    /// The longest any step here may take.
    const BOUND: Duration = Duration::from_secs(5);

    /// Run `call` on a thread of its own and require it to return within
    /// [`BOUND`]; what it returned.
    fn returns<R: Send + 'static>(label: &str, call: impl FnOnce() -> R + Send + 'static) -> R {
        let (send, receive) = mpsc::channel();
        let start = Instant::now();
        std::thread::spawn(move || {
            let _ = send.send(call());
        });
        match receive.recv_timeout(BOUND) {
            Ok(returned) => {
                eprintln!("  {label}: {:?}", start.elapsed());
                returned
            }
            Err(_) => {
                eprintln!("{label}: BLOCKED past {BOUND:?}");
                // A driver call that never returns: no unwinding ends it.
                std::process::abort();
            }
        }
    }

    /// A park, then `DEPTH` submissions behind it (each itself a park on a
    /// second timeline where `chained`), a copy on the second queue, then
    /// the answers: every call returns, and the work completes in order.
    fn case(device: &Device, chained: bool) {
        eprintln!("{}:", if chained { "submissions that each park" } else { "plain submissions" });
        let (arrived, park) = (Arc::new(HostTimeline::new(device).unwrap()), Arc::new(HostTimeline::new(device).unwrap()));
        let (chain_arrived, chain) = (Arc::new(HostTimeline::new(device).unwrap()), Arc::new(HostTimeline::new(device).unwrap()));
        let mut reached = DirectBatch::new(device).unwrap();
        reached.signal_timeline(&arrived, 1);
        let _reached = reached.commit().unwrap();
        let mut held = DirectBatch::new(device).unwrap();
        held.wait_timeline(&park, 2);
        let held = held.commit().unwrap();
        assert!(arrived.wait(1, BOUND).unwrap(), "the device reaches the park");

        let queued = Arc::new(AtomicU64::new(0));
        let (sub_tx, sub_rx) = mpsc::channel();
        let submitter = {
            let (device, chain, chain_arrived, queued) =
                (device.clone(), chain.clone(), chain_arrived.clone(), Arc::clone(&queued));
            std::thread::spawn(move || {
                let submissions = (0..DEPTH)
                    .map(|index| {
                        let mut batch = DirectBatch::new(&device).unwrap();
                        if chained {
                            // Park `index` of the chain: the device reaches
                            // 2·index + 1, the next waits for 2·index + 2.
                            if index > 0 {
                                batch.wait_timeline(&chain, 2 * index);
                            }
                            batch.signal_timeline(&chain_arrived, 2 * index + 1);
                        }
                        let submission = batch.commit().unwrap();
                        queued.fetch_add(1, Ordering::Release);
                        submission
                    })
                    .collect::<Vec<_>>();
                let _ = sub_tx.send(submissions);
            })
        };
        let fill_deadline = Instant::now() + BOUND;
        let fill_target = (crate::device::MAX_HELD_SUBMISSIONS as u64).min(DEPTH);
        while queued.load(Ordering::Acquire) < fill_target {
            if Instant::now() >= fill_deadline {
                eprintln!("queued behind the park: BLOCKED past {BOUND:?}");
                std::process::abort();
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        if device.has_side_queue() {
            let (queue, source, destination) = (
                TransferQueue::new(device).unwrap(),
                device.allocate_upload(4096, 256, &device.own()).unwrap(),
                device.allocate_upload(4096, 256, &device.own()).unwrap(),
            );
            assert!(returns("a copy on the second queue while parked", move || {
                let run = TransferRun { source: TransferEnd(&source, 0), destination: TransferEnd(&destination, 0), bytes: 4096 };
                queue.copy(&[TransferItem::Run(run)], 1).unwrap();
                queue.wait(1, BOUND).unwrap()
            }));
        }
        assert!(!held.completed().unwrap(), "the parked submission waits for its answer");
        returns("the park's answer", {
            let park = park.clone();
            move || park.signal(2).unwrap()
        });
        if chained {
            returns("the chain's answers, each as the device reaches it", {
                let (chain, chain_arrived) = (chain.clone(), chain_arrived.clone());
                move || {
                    for index in 0..DEPTH {
                        assert!(chain_arrived.wait(2 * index + 1, BOUND).unwrap(), "the device reaches park {index}");
                        chain.signal(2 * index + 2).unwrap();
                    }
                }
            });
        }
        let submissions = match sub_rx.recv_timeout(BOUND) {
            Ok(submissions) => submissions,
            Err(_) => {
                eprintln!("queued behind the park: BLOCKED past {BOUND:?}");
                std::process::abort();
            }
        };
        submitter.join().unwrap();
        returns("the work completes", move || {
            held.finish().unwrap();
            for submission in &submissions {
                submission.finish().unwrap();
            }
        });
    }

    /// How the keeper's wait on the park timeline (`HostTimeline::wait`,
    /// `vkWaitSemaphores`) spends its thread while the device works toward
    /// the value, by how long the device takes: the share of the wait the
    /// thread ran (1.0 is a spin), and how long after the device reached
    /// the value (as a polling thread first reads it) it returned. A
    /// measurement, which asserts nothing of its figures: run it by name
    /// with `--ignored`. Its thread's run time is Linux's
    /// (`/proc/thread-self/schedstat`).
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "a measurement: run it by name with --ignored"]
    fn the_keepers_wait_is_measured() {
        const WAITS: u64 = 100;
        let Ok(devices) = crate::discover() else {
            return;
        };
        // This thread's run time so far (`/proc/thread-self/schedstat`).
        let ran = || -> f64 {
            let text = std::fs::read_to_string("/proc/thread-self/schedstat").expect("schedstat");
            text.split_whitespace().next().unwrap().parse::<f64>().unwrap() / 1e9
        };
        for description in devices.into_iter().filter(|description| description.floor.is_ok()) {
            let device = Device::open(description.info.uuid, crate::unbounded_stores(&description.info), &Default::default()).expect("a device meeting the floor opens");
            for work in [Duration::from_micros(50), Duration::from_micros(300), Duration::from_millis(2)] {
                let gate = Arc::new(HostTimeline::new(&device).unwrap());
                let reached = Arc::new(HostTimeline::new(&device).unwrap());
                let (mut ran_share, mut late) = (0.0, 0.0);
                for index in 1..=WAITS {
                    let mut batch = DirectBatch::new(&device).unwrap();
                    batch.wait_timeline(&gate, index);
                    batch.signal_timeline(&reached, index);
                    let submission = batch.commit().unwrap();
                    let (raiser, poller) = {
                        let (gate, reached) = (gate.clone(), reached.clone());
                        let raiser = std::thread::spawn(move || {
                            let until = Instant::now() + work;
                            while Instant::now() < until {
                                std::hint::spin_loop();
                            }
                            gate.signal(index).unwrap();
                        });
                        let poller = std::thread::spawn(move || {
                            while reached.value().unwrap() < index {
                                std::hint::spin_loop();
                            }
                            Instant::now()
                        });
                        (raiser, poller)
                    };
                    let (start, cpu) = (Instant::now(), ran());
                    assert!(reached.wait(index, BOUND).unwrap(), "the device reaches {index}");
                    let (returned, spent) = (Instant::now(), ran() - cpu);
                    raiser.join().unwrap();
                    let seen = poller.join().unwrap();
                    ran_share += spent / (returned - start).as_secs_f64();
                    late += returned.saturating_duration_since(seen).as_secs_f64();
                    submission.finish().unwrap();
                }
                eprintln!(
                    "{}: device reaching the value {work:?} after the wait began: the wait ran {:.0}% of it and returned {:.1} µs after a polling thread saw it",
                    description.info.name,
                    100.0 * ran_share / WAITS as f64,
                    late / WAITS as f64 * 1e6
                );
            }
        }
    }

    /// What a park costs the device's timeline: `PARKS` empty submissions,
    /// each after a park the host answers as the keeper does (a blocking
    /// wait on the timeline, then the answer), against the same submissions
    /// ungated. Prints the line the cost function prices a park at: the
    /// difference per park, which holds the submission boundary, the host's
    /// wake and its answer's submission. A measurement: run it by name with
    /// `--ignored`.
    #[test]
    #[ignore = "a measurement: run it by name with --ignored"]
    fn a_parks_cost_is_measured() {
        const PARKS: u64 = 2000;
        let Ok(devices) = crate::discover() else {
            return;
        };
        for description in devices.into_iter().filter(|description| description.floor.is_ok()) {
            let device = Device::open(description.info.uuid, crate::unbounded_stores(&description.info), &Default::default()).expect("a device meeting the floor opens");
            let run = |parked: bool| {
                let (reached, gate) = (Arc::new(HostTimeline::new(&device).unwrap()), Arc::new(HostTimeline::new(&device).unwrap()));
                let answerer = parked.then(|| {
                    let (reached, gate) = (reached.clone(), gate.clone());
                    std::thread::spawn(move || {
                        for index in 0..PARKS {
                            assert!(reached.wait(2 * index + 1, BOUND).unwrap(), "the device reaches park {index}");
                            gate.signal(2 * index + 2).unwrap();
                        }
                    })
                });
                let start = Instant::now();
                let submissions = (0..=PARKS)
                    .map(|index| {
                        let mut batch = DirectBatch::new(&device).unwrap();
                        if parked && index > 0 {
                            batch.wait_timeline(&gate, 2 * index);
                        }
                        if parked && index < PARKS {
                            batch.signal_timeline(&reached, 2 * index + 1);
                        }
                        batch.commit().unwrap()
                    })
                    .collect::<Vec<_>>();
                submissions.last().unwrap().finish().unwrap();
                let seconds = start.elapsed().as_secs_f64();
                if let Some(answerer) = answerer {
                    answerer.join().unwrap();
                }
                seconds
            };
            // Warm the queue and the driver, then the median of five each.
            run(false);
            run(true);
            let median = |parked: bool| {
                let mut seconds = (0..5).map(|_| run(parked)).collect::<Vec<_>>();
                seconds.sort_by(f64::total_cmp);
                seconds[2]
            };
            let (plain, parked) = (median(false), median(true));
            eprintln!(
                "{}: {PARKS} submissions {:.1} µs each ungated, {:.1} µs each after a park: a park costs {:.1} µs",
                description.info.name,
                plain / PARKS as f64 * 1e6,
                parked / PARKS as f64 * 1e6,
                (parked - plain) / PARKS as f64 * 1e6
            );
        }
    }

    #[test]
    fn a_park_holds_what_follows_it_on_the_host() {
        for description in crate::test_devices() {
            eprintln!("{}:", description.info.name);
            let device = Device::open(description.info.uuid, crate::unbounded_stores(&description.info), &Default::default()).expect("a device meeting the floor opens");
            case(&device, false);
            case(&device, true);
        }
    }

    /// Device loss observed anywhere on the logical device immediately wakes
    /// waiters blocked on held or gated submissions and propagates to every
    /// timeline and submission without deadlocking.
    #[test]
    fn device_loss_unblocks_waiters_held_behind_a_shut_park() {
        for description in crate::test_devices() {
            let device = Device::open_isolated(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Default::default(),
            )
            .expect("a device meeting the floor opens");
            let reached = Arc::new(HostTimeline::<Reached>::new(&device).unwrap());
            let park = Arc::new(HostTimeline::<Gate>::new(&device).unwrap());
            let mut gated = DirectBatch::new(&device).unwrap();
            gated.wait_timeline(&park, 2);
            let gated = gated.commit().unwrap();
            let mut held = DirectBatch::new(&device).unwrap();
            held.signal_timeline(&reached, 1);
            let held = held.commit().unwrap();

            let (entered_tx, entered_rx) = mpsc::channel();
            *device
                .inner
                .on_handover_wait
                .lock()
                .expect("handover hook lock is never poisoned") = Some(entered_tx);

            let (done_tx, done_rx) = mpsc::channel();
            let waiter = std::thread::spawn(move || {
                let result = held.finish();
                let _ = done_tx.send(result);
            });
            entered_rx
                .recv_timeout(BOUND)
                .expect("waiter must enter the handover wait behind the shut park");
            assert!(
                done_rx.try_recv().is_err(),
                "waiter must remain blocked behind the shut park before device loss"
            );

            // Simulate VK_ERROR_DEVICE_LOST reported by any queue/call on this device.
            let lost = device
                .inner
                .lose(ExecutionError::DeviceLost("simulated device loss".into()));
            assert!(matches!(lost, ExecutionError::DeviceLost(_)));

            let held_result = done_rx
                .recv_timeout(BOUND)
                .expect("device loss must unblock waiters held behind a shut park");
            assert!(
                matches!(held_result, Err(ExecutionError::DeviceLost(_))),
                "expected DeviceLost for held submission, got {held_result:?}"
            );
            waiter.join().unwrap();

            let gated_result = returns("gated submission fails promptly on device loss", move || {
                gated.finish()
            });
            assert!(
                matches!(gated_result, Err(ExecutionError::DeviceLost(_))),
                "expected DeviceLost for gated submission, got {gated_result:?}"
            );
            assert!(matches!(reached.value(), Err(ExecutionError::DeviceLost(_))));
            assert!(matches!(reached.wait(1, BOUND), Err(ExecutionError::DeviceLost(_))));
            assert!(matches!(park.signal(2), Err(ExecutionError::DeviceLost(_))));

            // Unblock the real Vulkan semaphore before device teardown since
            // this test simulated loss on a healthy driver.
            let info = vk::SemaphoreSignalInfo::default()
                .semaphore(park.semaphore)
                .value(2);
            unsafe { device.inner.device.signal_semaphore(&info) }
                .expect("unblock simulated-loss test semaphore before teardown");
        }
    }
}

#[cfg(test)]
mod argument_block_tests {
    use super::*;

    #[test]
    fn argument_block_pads_with_zeros_to_16_byte_slot_size() {
        // 0 buffers, 0 words: 8-byte scalar_results padded to 16 bytes.
        let empty = pack_argument_block(std::iter::empty(), 0x1122_3344_5566_7788, &[]);
        assert_eq!(empty.len() as u64, argument_block_bytes(0, 0));
        assert_eq!(empty.len(), 16);
        assert_eq!(&empty[..8], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&empty[8..], &[0u8; 8]);

        // 1 buffer + 3 word bytes (not a multiple of 4): 19 bytes padded to 32 bytes.
        let unaligned = pack_argument_block([0x1000u64].into_iter(), 0x2000, &[0xAA, 0xBB, 0xCC]);
        assert_eq!(unaligned.len() as u64, argument_block_bytes(1, 3));
        assert_eq!(unaligned.len(), 32);
        assert_eq!(unaligned.len() % 16, 0);
        assert_eq!(unaligned.len() % 4, 0);
        assert_eq!(&unaligned[0..8], &0x1000u64.to_le_bytes());
        assert_eq!(&unaligned[8..16], &0x2000u64.to_le_bytes());
        assert_eq!(&unaligned[16..19], &[0xAA, 0xBB, 0xCC]);
        assert!(unaligned[19..].iter().all(|&b| b == 0));

        // 2 buffers + 8 word bytes: already 32 bytes (exact multiple of 16).
        let words = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let aligned = pack_argument_block([0x10u64, 0x20u64].into_iter(), 0, &words);
        assert_eq!(aligned.len() as u64, argument_block_bytes(2, 8));
        assert_eq!(aligned.len(), 32);
        assert_eq!(&aligned[0..8], &0x10u64.to_le_bytes());
        assert_eq!(&aligned[8..16], &0x20u64.to_le_bytes());
        assert_eq!(&aligned[16..24], &0u64.to_le_bytes());
        assert_eq!(&aligned[24..32], &words);
    }

    #[test]
    fn split_primaries_hold_one_argument_arena_through_the_last_committed_slice() {
        for description in crate::test_devices() {
            let device = Device::open(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Default::default(),
            ).expect("a device meeting the floor opens");
            let mut first = DirectBatch::new(&device).unwrap();
            let mut middle = DirectBatch::unmeasured(&device).unwrap();
            let mut abandoned = DirectBatch::timed(&device, 1).unwrap();
            let BatchArguments::Private(arguments) = &mut first.arguments else {
                panic!("a single primary starts with private storage");
            };
            let mut recording = device.recording().unwrap();
            arguments.chunks.push(device.argument_chunk(&mut recording).unwrap());
            drop(recording);
            middle.continue_arguments_from(&mut first);
            abandoned.continue_arguments_from(&mut middle);
            let BatchArguments::Shared(shared) = &abandoned.arguments else {
                panic!("mixed timing modes share an arena");
            };
            let shared = Arc::clone(shared);
            assert_eq!(Arc::strong_count(&shared), 4);
            assert_eq!(shared.blocks.lock().unwrap().chunks.len(), 1);
            let first = first.commit().unwrap();
            let middle = middle.commit().unwrap();
            drop(abandoned);
            assert!(first.timeline_wait().1 < middle.timeline_wait().1);
            assert_eq!(shared.last_use.load(Ordering::Acquire), middle.timeline_wait().1);
            assert_eq!(Arc::strong_count(&shared), 1);
            drop(shared);
            middle.finish().unwrap();
        }
    }

    #[test]
    fn empty_graph_segments_allocate_and_execute_no_secondary_command_buffers() {
        let Ok(devices) = crate::discover() else {
            return;
        };
        for description in devices.into_iter().filter(|d| d.floor.is_ok()) {
            let device = Device::open(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Default::default(),
            )
            .expect("a device meeting the floor opens");
            let mut builder = DirectGraphBuilder::new(&device).unwrap();
            builder.segment().unwrap();
            builder.segment().unwrap();
            let graph = builder.instantiate().unwrap();
            assert_eq!(graph.segments(), 3);
            assert!(
                graph.inner.commands.iter().all(Option::is_none),
                "empty segments must not allocate secondary command buffers"
            );
            let mut batch = DirectBatch::new(&device).unwrap();
            batch.replay(&graph).unwrap();
            batch.replay_segments(&graph, 0..0).unwrap();
            batch.replay_segments(&graph, 1..2).unwrap();
            assert_eq!(
                batch.barrier_state,
                BarrierState::Idle,
                "replaying empty segments must not execute commands"
            );
            batch.commit().unwrap().finish().unwrap();
        }
    }
}

#[test]
fn dispatch_base_bounds_preserve_counts_and_indirect_semantics() {
    let limits = [11, 13, 17];
    let base = [9, 10, 13];
    let counts = [2, 3, 4];
    let validate = |grid, base| validate_dispatch(limits, grid, base, 16);
    assert_eq!(
        validate(LaunchGrid::Direct(counts), base).unwrap(),
        ValidatedLaunch::Active { grid: Some([2, 3, 4]), group: None },
    );
    for axis in 0..3 {
        let mut overflow = counts;
        overflow[axis] += 1;
        assert!(validate(LaunchGrid::Direct(overflow), base).is_err());
        let mut distant = [0; 3];
        distant[axis] = u32::MAX;
        assert!(validate(LaunchGrid::Direct([1; 3]), distant).is_err());
    }
    assert!(validate(LaunchGrid::Direct([u64::MAX, 1, 1]), base).is_err());
    assert_eq!(
        validate(LaunchGrid::Direct([0, 1, 1]), base).unwrap(),
        ValidatedLaunch::Empty,
    );
    assert!(validate(LaunchGrid::Indirect, base).is_err());
    assert_eq!(
        validate(LaunchGrid::Indirect, [0; 3]).unwrap(),
        ValidatedLaunch::Active { grid: None, group: None },
    );
}

#[cfg(test)]
mod barrier_tests {
    use super::*;

    #[test]
    fn compute_to_compute_barrier_uses_memory_visibility_and_omits_draw_indirect() {
        let direct = compute_to_compute_barrier_scope();
        assert_eq!(direct.src_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(direct.src_access, vk::AccessFlags2::MEMORY_WRITE);
        assert_eq!(direct.dst_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(
            direct.dst_access,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
        );
        assert!(!direct.dst_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        assert!(!direct.dst_access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));

        let indirect = compute_to_indirect_barrier_scope();
        assert_eq!(indirect.src_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(indirect.src_access, vk::AccessFlags2::MEMORY_WRITE);
        assert!(indirect.dst_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(indirect.dst_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        assert!(indirect.dst_access.contains(vk::AccessFlags2::MEMORY_READ));
        assert!(indirect.dst_access.contains(vk::AccessFlags2::MEMORY_WRITE));
        assert!(indirect.dst_access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));
    }

    #[test]
    fn transfer_rebind_and_batch_barriers_cover_bda_and_host_visibility() {
        let leading = batch_leading_barrier_scope();
        assert!(leading.src_stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS));
        assert!(leading.src_stage.contains(vk::PipelineStageFlags2::HOST));
        assert!(leading.src_access.contains(vk::AccessFlags2::MEMORY_WRITE));
        assert!(leading.src_access.contains(vk::AccessFlags2::HOST_WRITE));
        assert!(leading.dst_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(leading.dst_stage.contains(vk::PipelineStageFlags2::TRANSFER));
        assert!(leading.dst_access.contains(vk::AccessFlags2::MEMORY_READ));
        assert!(leading.dst_access.contains(vk::AccessFlags2::MEMORY_WRITE));

        let prior_indirect = prior_to_indirect_barrier_scope();
        assert!(prior_indirect.src_stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS));
        assert!(prior_indirect.src_stage.contains(vk::PipelineStageFlags2::HOST));
        assert!(prior_indirect.src_access.contains(vk::AccessFlags2::MEMORY_WRITE));
        assert!(prior_indirect.src_access.contains(vk::AccessFlags2::HOST_WRITE));
        assert_eq!(prior_indirect.dst_stage, vk::PipelineStageFlags2::DRAW_INDIRECT);
        assert_eq!(prior_indirect.dst_access, vk::AccessFlags2::INDIRECT_COMMAND_READ);

        let transfer_pre = transfer_pre_barrier_scope();
        assert!(transfer_pre.src_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(transfer_pre.src_stage.contains(vk::PipelineStageFlags2::TRANSFER));
        assert_eq!(transfer_pre.src_access, vk::AccessFlags2::MEMORY_WRITE);
        assert_eq!(transfer_pre.dst_stage, vk::PipelineStageFlags2::TRANSFER);
        assert_eq!(
            transfer_pre.dst_access,
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE
        );

        let transfer_post = transfer_post_barrier_scope();
        assert_eq!(transfer_post.src_stage, vk::PipelineStageFlags2::TRANSFER);
        assert_eq!(transfer_post.src_access, vk::AccessFlags2::TRANSFER_WRITE);
        assert!(transfer_post.dst_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(transfer_post.dst_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        assert!(transfer_post.dst_stage.contains(vk::PipelineStageFlags2::HOST));
        assert!(transfer_post.dst_access.contains(vk::AccessFlags2::MEMORY_READ));
        assert!(transfer_post.dst_access.contains(vk::AccessFlags2::MEMORY_WRITE));
        assert!(transfer_post.dst_access.contains(vk::AccessFlags2::HOST_READ));

        let rebind_pre = rebind_pre_barrier_scope();
        assert!(rebind_pre.src_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(rebind_pre.src_stage.contains(vk::PipelineStageFlags2::TRANSFER));
        assert_eq!(rebind_pre.src_access, vk::AccessFlags2::MEMORY_WRITE);
        assert_eq!(rebind_pre.dst_stage, vk::PipelineStageFlags2::TRANSFER);
        assert_eq!(rebind_pre.dst_access, vk::AccessFlags2::TRANSFER_WRITE);

        let rebind_post = rebind_post_barrier_scope();
        assert_eq!(rebind_post.src_stage, vk::PipelineStageFlags2::TRANSFER);
        assert_eq!(rebind_post.src_access, vk::AccessFlags2::TRANSFER_WRITE);
        assert_eq!(rebind_post.dst_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(rebind_post.dst_access, vk::AccessFlags2::MEMORY_READ);

        let trailing = batch_trailing_barrier_scope();
        assert!(trailing.src_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(trailing.src_stage.contains(vk::PipelineStageFlags2::TRANSFER));
        assert_eq!(trailing.src_access, vk::AccessFlags2::MEMORY_WRITE);
        assert_eq!(trailing.dst_stage, vk::PipelineStageFlags2::HOST);
        assert_eq!(trailing.dst_access, vk::AccessFlags2::HOST_READ);
    }

    #[test]
    fn timestamp_domain_enforces_enclosing_host_duration_wrap_guards() {
        // 32-bit counter at 1 ns/tick: wrap = 4.294967296 s, half-range = 2.147483648 s.
        let d32 = TimestampDomain::from_limits(32, 1.0).expect("valid 32-bit domain");
        assert!((d32.wrap_seconds - 4.294967296).abs() < 1e-12);
        assert!((d32.half_range_seconds() - 2.147483648).abs() < 1e-12);

        // Single counter wrap across 0xFFFF_FF00 -> 0x0000_0100 is unambiguous when
        // enclosing host duration < 2^32 * period.
        let secs = d32
            .unsigned_seconds(0xFFFF_FF00, 0x0000_0100, Duration::from_millis(10))
            .expect("below full wrap period succeeds");
        assert!((secs - 512e-9).abs() < 1e-15);

        // Just below full wrap period succeeds; at/above wrap period rejects even
        // when masked tick delta looks tiny (cannot distinguish 0 vs >=1 wraps).
        assert!(d32
            .unsigned_seconds(100, 200, Duration::from_nanos(4_294_967_295))
            .is_ok());
        let err = d32
            .unsigned_seconds(100, 200, Duration::from_nanos(4_294_967_296))
            .expect_err("enclosing duration >= wrap period must reject");
        assert!(matches!(err, ExecutionError::SubmissionFailed(ref m) if m.contains("may have wrapped")));
        assert!(d32
            .unsigned_seconds(100, 200, Duration::from_secs(5))
            .is_err());

        // Signed relative mapping (`TimelineAnchor`) requires enclosing separation < half-range.
        let base = Instant::now();
        let anchor = TimelineAnchor {
            ticks: 0xFFFF_FF00,
            host_seconds: 10.0,
            host_window: (base, base + Duration::from_micros(50)),
            domain: d32,
        };
        // Forward within half-range (wrap across 2^32 -> +512 ns).
        let fwd_window = (
            base + Duration::from_millis(100),
            base + Duration::from_millis(101),
        );
        let placed = anchor.verify(fwd_window).expect("within half-range");
        assert!((placed.place(0x0000_0100) - (10.0 + 512e-9)).abs() < 1e-15);

        // Backward within half-range (tick before anchor -> negative offset).
        let placed_back = anchor
            .verify((base, base + Duration::from_millis(1)))
            .expect("overlapping window within half-range");
        assert!((placed_back.place(0xFFFF_FE00) - (10.0 - 256e-9)).abs() < 1e-15);

        // Enclosing separation at or above half-range (2.147483648 s) rejects.
        let exact_half = (
            base + Duration::from_nanos(2_147_483_000),
            base + Duration::from_nanos(2_147_483_648),
        );
        assert!(anchor.verify(exact_half).is_err());

        // Pre-anchor window whose earliest bound is >= half-range before anchor end rejects.
        let early_base = base + Duration::from_secs(3);
        let late_anchor = TimelineAnchor {
            ticks: 1000,
            host_seconds: 13.0,
            host_window: (early_base, early_base + Duration::from_micros(50)),
            domain: d32,
        };
        assert!(late_anchor
            .verify((base, base + Duration::from_millis(1)))
            .is_err());

        // 64-bit counter at 1 ns/tick allows long host durations without false rejection.
        let d64 = TimestampDomain::from_limits(64, 1.0).expect("valid 64-bit domain");
        let secs64 = d64
            .unsigned_seconds(u64::MAX - 99, 100, Duration::from_secs(3600))
            .expect("64-bit counter does not wrap in 1 hour");
        assert!((secs64 - 200e-9).abs() < 1e-15);

        // Unsupported / invalid limits fail explicitly.
        assert!(TimestampDomain::from_limits(0, 1.0).is_err());
        assert!(TimestampDomain::from_limits(32, 0.0).is_err());
        assert!(TimestampDomain::from_limits(32, -1.0).is_err());
        assert!(TimestampDomain::from_limits(32, f64::NAN).is_err());
    }
}
