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
    barrier, call, cmd_update_buffer, memory_call, Device, Handed, QuerySlice, Recording, Retired,
    RetiredCommand, ARGUMENT_CHUNK_BYTES,
};
use crate::formation::DirectModule;
use crate::memory::{Buffer, Range};
use ash::vk::{self, Handle};
use seismic_native_target::direct_launch::{
    DirectLaunchContract, DirectLaunchRequest, LaunchGrid, ValidatedLaunch, WorkgroupContract,
};
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::{GateOpening, ParkAnswer};
use seismic_native_target::graph_cost::GraphCensus;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// What fixes a launch's device work apart from the values it reads: its
/// pipeline and group counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaunchKind {
    pipeline: u64,
    groups: [u64; 3],
}

impl DirectLaunch<'_> {
    pub fn kind(&self) -> LaunchKind {
        LaunchKind {
            pipeline: self.module.pipeline_handle(self.function).as_raw(),
            groups: self.groups,
        }
    }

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

/// Argument blocks written into upload chunks for one command buffer.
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
    Direct([u32; 3]),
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
            Dispatch::Direct(_) => compute_to_compute_barrier(raw, command),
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
        Dispatch::Direct(groups) => raw.cmd_dispatch(command, groups[0], groups[1], groups[2]),
    }
}

/// Stage and access masks for a global memory barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BarrierScope {
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
}

fn compute_to_compute_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access: vk::AccessFlags2::SHADER_WRITE,
        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        dst_access: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
    }
}

fn compute_to_indirect_barrier_scope() -> BarrierScope {
    BarrierScope {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access: vk::AccessFlags2::SHADER_WRITE,
        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT,
        dst_access: vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::INDIRECT_COMMAND_READ,
    }
}

unsafe fn emit_barrier_scope(
    raw: &ash::Device,
    command: vk::CommandBuffer,
    scope: BarrierScope,
) {
    barrier(
        raw,
        command,
        scope.src_stage,
        scope.src_access,
        scope.dst_stage,
        scope.dst_access,
    );
}

/// Each direct launch follows the previous launch's writes, as on a CUDA
/// stream, without `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ` so drivers such
/// as RADV do not emit an unnecessary `PFP_SYNC_ME` stall.
unsafe fn compute_to_compute_barrier(raw: &ash::Device, command: vk::CommandBuffer) {
    emit_barrier_scope(raw, command, compute_to_compute_barrier_scope());
}

/// Each indirect launch follows the previous launch's writes, including its
/// `DRAW_INDIRECT` read of the indirect dispatch grid.
unsafe fn compute_to_indirect_barrier(raw: &ash::Device, command: vk::CommandBuffer) {
    emit_barrier_scope(raw, command, compute_to_indirect_barrier_scope());
}

/// Validate a launch against the device's limits and return its dispatch mode
/// (`None` when an empty direct launch should be skipped).
fn validate_launch<'a>(
    device: &Device,
    launch: &DirectLaunch<'a>,
) -> Result<Option<Dispatch<'a>>, ExecutionError> {
    let contract = DirectLaunchContract {
        max_buffer_slots: None,
        max_grid: device.info().limits.max_group_count,
        workgroup: WorkgroupContract::FixedInPipeline,
        max_param_bytes: Some(ARGUMENT_CHUNK_BYTES),
    };
    let request = DirectLaunchRequest {
        buffer_slots: 0,
        grid: match launch.grid {
            Some(_) => LaunchGrid::Indirect,
            None => LaunchGrid::Direct(launch.groups),
        },
        group: None,
        static_shared_bytes: 0,
        dynamic_shared_bytes: 0,
        param_bytes: argument_block_bytes(launch.buffers.len() as u64, launch.words.len() as u64),
    };
    match contract.validate(&request)? {
        ValidatedLaunch::Empty => Ok(None),
        ValidatedLaunch::Active { grid, .. } => Ok(Some(match (launch.grid, grid) {
            (Some((buffer, offset)), None) => Dispatch::Indirect(buffer, offset),
            (None, Some(groups)) => Dispatch::Direct(groups),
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
    launched: bool,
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
                pipelines: Vec::new(),
                last_use: AtomicU64::new(0),
            },
            current: None,
            arguments_used: ARGUMENT_CHUNK_BYTES,
            blocks: Vec::new(),
            launched: false,
            barriers: 0,
            launches: GraphCensus::default(),
        })
    }

    fn end_segment(&self, command: vk::CommandBuffer) -> Result<(), ExecutionError> {
        let recording = self.device.locked();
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
        self.launch_with_barrier(launch, true)
    }

    /// Append a launch, emitting a compute barrier before it when
    /// `barrier_before` is true and an earlier launch has been recorded;
    /// an empty direct grid adds nothing.
    pub fn launch_with_barrier(
        &mut self,
        launch: &DirectLaunch<'_>,
        barrier_before: bool,
    ) -> Result<(), ExecutionError> {
        let Some(dispatch) = validate_launch(&self.device, launch)? else {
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
        let mut recording = self.device.recording()?;
        let (address, block) = write_block_into(
            &mut self.graph.arguments,
            &mut self.arguments_used,
            &self.device,
            &mut recording,
            launch,
        )?;
        self.blocks.push(block);
        let emit_barrier = self.launched && barrier_before;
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
        self.launched = true;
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
        Ok(DirectGraph {
            inner: std::sync::Arc::new(self.graph),
            blocks: self.blocks,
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
    /// Each launch's argument block as the device holds it once the work
    /// queued so far ran ([`DirectBatch::rebind`]).
    blocks: Vec<Block>,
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
        self.blocks.len()
    }

    /// Compute barriers recorded between launches in this graph.
    pub fn barriers(&self) -> usize {
        self.barriers
    }

    /// Forget what its argument blocks hold, after a rewrite queued in a
    /// batch that never committed ([`DirectBatch::rebind`]): the next
    /// rebind rewrites every block.
    pub fn unbind(&mut self) {
        for block in &mut self.blocks {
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
    /// Pipeline owners referenced by recorded secondary command buffers,
    /// retired with the graph's last submission on drop.
    pipelines: Vec<std::sync::Arc<crate::formation::PipelineOwner>>,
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
    arguments: Arguments,
    /// Whether a dispatch or replay has been recorded (the next one needs a
    /// barrier).
    launched: bool,
    /// Whether earlier submissions' writes have been made visible to
    /// `DRAW_INDIRECT` (`INDIRECT_COMMAND_READ`) in this batch. Deferred out of
    /// `DirectBatch::create`'s leading barrier so direct-only batches avoid
    /// RADV `PFP_SYNC_ME` stalls at batch start.
    indirect_synced: bool,
    /// Graphs replayed by this batch; the submission keeps them alive and
    /// records itself as their last use.
    replayed: Vec<std::sync::Arc<GraphInner>>,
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
}

impl Stamps {
    /// The stamps of `marks` marks on `device`.
    pub fn new(device: &Device, marks: usize) -> Result<Self, ExecutionError> {
        let marks = u32::try_from(marks).map_err(|_| ExecutionError::SubmissionFailed("too many timestamp marks".into()))?;
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(marks.max(1));
        let pool = call(unsafe { device.inner.device.create_query_pool(&info, None) }, "vkCreateQueryPool")?;
        Ok(Self { device: device.clone(), pool, marks })
    }

    /// The device seconds from mark `from` to mark `to`, once the queue has
    /// passed both (waited for here).
    pub fn seconds(&self, from: usize, to: usize) -> Result<f64, ExecutionError> {
        let mut values = vec![0u64; self.marks as usize];
        self.device.inner.vk("vkGetQueryPoolResults", |device| unsafe {
            device.get_query_pool_results(
                self.pool,
                0,
                &mut values,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        })?;
        let limits = self.device.info().limits;
        let ticks = values[to].wrapping_sub(values[from]) & mask(limits.timestamp_valid_bits);
        Ok(ticks as f64 * limits.timestamp_period / 1e9)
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
        let semaphore = call(
            unsafe {
                device.inner.device.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                    None,
                )
            },
            "vkCreateSemaphore",
        )?;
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
}

impl<T: Timing> DirectBatch<T> {
    fn create(
        device: &Device,
        open: impl FnOnce(&Device, &mut Recording) -> Result<T, ExecutionError>,
    ) -> Result<Self, ExecutionError> {
        // Apply backpressure before allocating driver command buffers when the
        // host hold behind a shut gate is full.
        device.wait_held_room()?;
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
            arguments: Arguments::new(),
            launched: false,
            indirect_synced: false,
            replayed: Vec::new(),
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
            // After every earlier submission's writes (whose trailing
            // barrier reaches only the host), for compute and transfer reads
            // and writes of this one. `DRAW_INDIRECT` visibility is deferred
            // until the first indirect dispatch or replay (`indirect_synced`)
            // so direct-only batches avoid RADV `PFP_SYNC_ME` stalls.
            unsafe {
                barrier(
                    raw,
                    command,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                );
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
            !self.launched,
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
            !self.launched,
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
        self.launch_with_barrier(launch, true)
    }

    /// Record a launch, emitting a compute barrier before it when
    /// `barrier_before` is true and an earlier launch has been recorded. A
    /// [`Timed`] batch always barriers and stamps before each launch.
    pub fn launch_with_barrier(
        &mut self,
        launch: &DirectLaunch<'_>,
        barrier_before: bool,
    ) -> Result<(), ExecutionError> {
        let Some(dispatch) = validate_launch(&self.device, launch)? else {
            self.skip();
            return Ok(());
        };
        let device = self.device.clone();
        let mut recording = device.recording()?;
        let address = self.arguments.write(&device, &mut recording, launch)?;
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
                barrier(
                    &device.inner.device,
                    self.command,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                    vk::PipelineStageFlags2::DRAW_INDIRECT,
                    vk::AccessFlags2::INDIRECT_COMMAND_READ,
                );
            }
            self.indirect_synced = true;
        }
        if self
            .timing
            .mark(&device.inner.device, self.command, self.launched, dispatch.is_indirect())
        {
            unsafe { record_launch(&device, self.command, launch, address, dispatch, false) };
        } else {
            unsafe {
                record_launch(
                    &device,
                    self.command,
                    launch,
                    address,
                    dispatch,
                    self.launched && barrier_before,
                )
            };
        }
        self.launched = true;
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
            if self.launched {
                barrier(
                    raw,
                    self.command,
                    vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::MEMORY_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                );
            }
            for (source, destination, region) in &copies {
                raw.cmd_copy_buffer(self.command, *source, *destination, std::slice::from_ref(region));
            }
            for (buffer, offset, bytes) in &words {
                cmd_update_buffer(raw, self.command, *buffer, *offset, bytes);
            }
            // The copies' and words' writes to what follows: this batch's
            // launches (indirect dispatch grids included), and the host once
            // the submission completes (a later submission's own leading
            // barrier orders its reads).
            barrier(
                raw,
                self.command,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER
                    | vk::PipelineStageFlags2::DRAW_INDIRECT
                    | vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::MEMORY_READ
                    | vk::AccessFlags2::MEMORY_WRITE
                    | vk::AccessFlags2::HOST_READ,
            );
        }
        self.launched = true;
        Ok(())
    }

    /// Stamp mark `mark` of `stamps` once the queue's preceding work
    /// completes ([`Stamps`]).
    pub fn stamp(&mut self, stamps: &Stamps, mark: usize) {
        let _recording = self.device.locked();
        let raw = &self.device.inner.device;
        let query = u32::try_from(mark).expect("a mark of its stamps");
        unsafe {
            raw.cmd_reset_query_pool(self.command, stamps.pool, query, 1);
            raw.cmd_write_timestamp2(self.command, vk::PipelineStageFlags2::ALL_COMMANDS, stamps.pool, query);
        }
    }

    /// Submit without waiting.
    pub fn commit(self) -> Result<DirectSubmission<T>, ExecutionError> {
        self.commit_by(Device::submit_with)
    }

    /// [`Self::commit`] through `submit`, which hands the recorded batch to
    /// the queue (`Device::submit_with`, or a probe's own).
    fn commit_by(
        mut self,
        submit: impl FnOnce(
            &Device,
            vk::CommandBuffer,
            &[(vk::Semaphore, u64)],
            &[(vk::Semaphore, u64)],
            &[(vk::Semaphore, u64)],
            Handed,
        ) -> Result<u64, ExecutionError>,
    ) -> Result<DirectSubmission<T>, ExecutionError> {
        let device = self.device.clone();
        let recording = device.recording()?;
        let raw = &device.inner.device;
        // The batch's writes to the host. A later submission's reads follow
        // them by its own leading barrier.
        unsafe {
            barrier(
                raw,
                self.command,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
        }
        let stamps = self.timing.end(raw, self.command);
        let ended = call(
            unsafe { raw.end_command_buffer(self.command) },
            "vkEndCommandBuffer",
        );
        drop(recording);
        ended?;
        let handed = Handed::default();
        let value = submit(&self.device, self.command, &self.waits, &self.device_waits, &self.signals, handed.clone())?;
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
            arguments: std::mem::take(&mut self.arguments.chunks),
            _wait_owners: std::mem::take(&mut self.device_wait_owners),
        });
        Ok(DirectSubmission {
            device: self.device.clone(),
            value,
            _graphs: std::mem::take(&mut self.replayed),
            stamps,
            handed,
        })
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
        assert_eq!(blocks.len(), graph.blocks.len(), "a shape's launches are its graph's");
        for (held, block) in graph.blocks.iter().zip(&blocks) {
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
        if graph.blocks.iter().zip(&blocks).all(|(held, block)| held.bytes == *block) {
            return Ok(());
        }
        let _recording = self.device.locked();
        let raw = &self.device.inner.device;
        unsafe {
            if self.launched {
                barrier(
                    raw,
                    self.command,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
            }
            for (held, block) in graph.blocks.iter_mut().zip(blocks) {
                if held.bytes != block {
                    let chunk = &graph.inner.arguments[held.chunk];
                    cmd_update_buffer(raw, self.command, chunk.raw(), chunk.offset() + held.offset, &block);
                    held.bytes = block;
                }
            }
            barrier(
                raw,
                self.command,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }
        self.launched = true;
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
            if has_indirect && !self.indirect_synced {
                barrier(
                    raw,
                    self.command,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                    vk::PipelineStageFlags2::DRAW_INDIRECT,
                    vk::AccessFlags2::INDIRECT_COMMAND_READ,
                );
                self.indirect_synced = true;
            }
            if self.launched {
                if has_indirect {
                    compute_to_indirect_barrier(raw, self.command);
                } else {
                    compute_to_compute_barrier(raw, self.command);
                }
            }
            raw.cmd_execute_commands(self.command, &active);
        }
        self.launched = true;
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
                arguments: std::mem::take(&mut self.arguments.chunks),
                _wait_owners: Vec::new(),
            });
        }
    }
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
    period: f64,
    mask: u64,
}

impl TimelineAnchor {
    pub fn record(device: &Device, host_clock: impl Fn() -> f64) -> Result<Self, ExecutionError> {
        let limits = device.info().limits;
        let (period, mask) = (limits.timestamp_period, mask(limits.timestamp_valid_bits));
        let mut anchor: Option<Self> = None;
        for _ in 0..ANCHOR_SAMPLES {
            let submission = DirectBatch::new(device)?.commit()?;
            while !submission.completed()? {
                std::hint::spin_loop();
            }
            let host_seconds = host_clock();
            let sample = Self { ticks: submission.timestamps(2)?[1], host_seconds, period, mask };
            // Read before the anchor so far places its end: read sooner
            // after it.
            if anchor.as_ref().is_none_or(|anchor| sample.host_seconds < anchor.place(sample.ticks)) {
                anchor = Some(sample);
            }
        }
        Ok(anchor.expect("an anchor takes samples"))
    }

    fn place(&self, ticks: u64) -> f64 {
        let elapsed = ticks.wrapping_sub(self.ticks) & self.mask;
        // A tick before the anchor wraps to a huge value: take it negative.
        let signed = if elapsed > self.mask / 2 {
            -(((self.ticks.wrapping_sub(ticks)) & self.mask) as f64)
        } else {
            elapsed as f64
        };
        self.host_seconds + signed * self.period / 1e9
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
}

impl<T: Timing> DirectSubmission<T> {
    /// When the batch was handed to the queue, before and after the call
    /// that took it: at its commit, or, where it was held behind a host
    /// gate, when the gate's raising released it (`None` while it is held,
    /// or where the queue refused it).
    pub fn handed(&self) -> Option<(std::time::Instant, std::time::Instant)> {
        self.handed.handed.get().copied()
    }

    /// When the host raised the last gate the batch was handed to the queue
    /// waiting on, and why; `None` where it was handed over with its gates
    /// raised (or none), or the queue refused it.
    pub fn opened(&self) -> Option<(std::time::Instant, GateOpening)> {
        self.handed.opened.get().copied()
    }

    /// Whether the batch completed, without waiting: `Ok(false)` while it
    /// runs, and its error where the queue refused it or the device is
    /// lost.
    pub fn completed(&self) -> Result<bool, ExecutionError> {
        self.device.reached(self.value)
    }

    /// Wait for the batch to end and report its outcome.
    pub fn finish(&self) -> Result<(), ExecutionError> {
        self.device.wait(self.value)
    }

    /// The `(semaphore, value)` timeline pair this submission signals on
    /// completion, for cross-queue device waits (`TransferQueue::copy_after`).
    pub fn timeline_wait(&self) -> (vk::Semaphore, u64) {
        (self.device.timeline_semaphore(), self.value)
    }
}

impl<T: HasTimestamps> DirectSubmission<T> {
    /// The first `count` timestamps of the completed batch.
    fn timestamps(&self, count: u32) -> Result<Vec<u64>, ExecutionError> {
        self.finish()?;
        let pool = T::pool(&self.stamps);
        let first = T::first_query(&self.stamps);
        let mut values = vec![0u64; count as usize];
        call(
            unsafe {
                self.device.inner.device.get_query_pool_results(
                    pool,
                    first,
                    &mut values,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            },
            "vkGetQueryPoolResults",
        )?;
        Ok(values)
    }

    /// Device execution time between the batch's start and end timestamps.
    pub fn device_seconds(&self) -> Result<f64, ExecutionError> {
        let end = T::end_query(&self.stamps);
        let values = self.timestamps(end + 1)?;
        let limits = self.device.info().limits;
        let ticks =
            values[end as usize].wrapping_sub(values[0]) & mask(limits.timestamp_valid_bits);
        Ok(ticks as f64 * limits.timestamp_period / 1e9)
    }

    /// The completed batch's device interval on the anchor's host clock.
    pub fn device_interval(&self, anchor: &TimelineAnchor) -> Result<(f64, f64), ExecutionError> {
        let end = T::end_query(&self.stamps);
        let values = self.timestamps(end + 1)?;
        Ok((anchor.place(values[0]), anchor.place(values[end as usize])))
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
                anchor.place(values[*mark as usize]),
                anchor.place(values[end as usize]),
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
            assert!(!batch.launched, "replaying empty segments must not execute commands");
            batch.commit().unwrap().finish().unwrap();
        }
    }
}

#[cfg(test)]
mod barrier_tests {
    use super::*;

    #[test]
    fn compute_to_compute_barrier_omits_draw_indirect_flags() {
        let direct = compute_to_compute_barrier_scope();
        assert_eq!(direct.src_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(direct.src_access, vk::AccessFlags2::SHADER_WRITE);
        assert_eq!(direct.dst_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(
            direct.dst_access,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE
        );
        assert!(!direct.dst_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        assert!(!direct.dst_access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));

        let indirect = compute_to_indirect_barrier_scope();
        assert_eq!(indirect.src_stage, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(indirect.src_access, vk::AccessFlags2::SHADER_WRITE);
        assert!(indirect.dst_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(indirect.dst_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        assert!(indirect.dst_access.contains(vk::AccessFlags2::SHADER_READ));
        assert!(indirect.dst_access.contains(vk::AccessFlags2::SHADER_WRITE));
        assert!(indirect.dst_access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));
    }
}
