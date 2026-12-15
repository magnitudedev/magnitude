//! Seismic's I/O layer: positional reads of files on storage volumes, the
//! scheduler every reader's jobs run on, and its accounting per volume.
//!
//! - [`destination`]: what a read lands in ([`Destination`]).
//! - [`disk`]: storage volumes ([`Volume`]), files opened for reads
//!   ([`OpenFile`], [`Reader`]), the platform's direct and cached reads, and
//!   each volume's probe.
//! - [`scheduler`]: the read engine: requests, their pieces, each volume's
//!   link and the pool of workers.
//! - [`accounting`]: what each volume did, due and ahead, never consumed.
//! - [`store`]: shared on-disk stores ([`Store`]): the one way any store
//!   several threads or processes write publishes, locks, updates, appends,
//!   evicts and opens its files.
//!
//! A reader reads by its [`CachePolicy`].
//!
//! **Uncached** reads do not fill the operating system's file cache, so
//! they never grow memory the plan did not charge:
//!
//! - Linux: `O_DIRECT`, whose offsets, lengths and buffers are aligned to
//!   [`ALIGNMENT`].
//! - macOS: `F_NOCACHE`.
//! - Windows: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, aligned as
//!   `O_DIRECT`, with overlapped `ReadFile` so concurrent workers never
//!   serialize on `FO_SYNCHRONOUS_IO`.
//!
//! A filesystem that refuses direct I/O, when the file is opened or at its
//! first direct read (`EINVAL` or `EOPNOTSUPP` on Linux,
//! `ERROR_INVALID_PARAMETER` on Windows), is read through the file cache
//! from then on, as is a file macOS cannot open again (it opens by identity
//! or name, and nothing names a file replaced under its source); the pages
//! each read filled are dropped (Linux `POSIX_FADV_DONTNEED`, macOS
//! `MS_INVALIDATE`).
//!
//! **Cached** reads go through the file cache and keep what they fill. The
//! file is opened with no read-ahead past the ranges named (Linux
//! `POSIX_FADV_RANDOM`, macOS `F_RDAHEAD` off, Windows
//! `FILE_FLAG_RANDOM_ACCESS`), and every piece lands through its worker's
//! buffer, then an exact copy into each destination: reading the cache
//! straight into mapped staging measured slower on Linux.
//!
//! # The read engine
//!
//! Every read a [`Reader`] requests runs on one pool of persistent workers,
//! and every volume has one **link**, the only authority on what of it is
//! in flight. A request names ranges of a file, each landing in a
//! [`Destination`] the request holds, and what it is for, its [`Want`]: a
//! deadline (the instant its consumer would wait from, or none) and a
//! value. It is read in ascending order, ranges whose aligned blocks touch
//! or lie within the coalescing gap (128 KiB) of each other in one aligned
//! read, each read split into pieces of the link's read size (a due
//! request's own, "A volume's curve"). An uncached piece that lies within
//! one range is read straight into its destination where that meets the
//! reader's buffer alignment; any other piece is read into the worker's own
//! aligned buffer and copied into the destinations of the ranges it serves,
//! once the piece has left its link's flight: the copy is the host's time,
//! not the volume's, so the room the read frees admits the next piece
//! while it runs. A [`Handle`] owns the request: [`Handle::reprice`]
//! reorders its pieces not yet taken, and dropping it cancels them (they
//! read nothing, the ranges they serve fail [`Error::Cancelled`], and it
//! ends with the pieces in flight). Its [`Ending`] observes the end, and may
//! outlive it. A failed piece fails only the ranges whose own bytes fail to
//! read: a piece serving several is read again range by range.
//!
//! # Order and depth
//!
//! A link orders its requests by want: due before read ahead, of those due
//! the earlier deadline; of those read ahead the dated before the undated,
//! a dated one by the step expected to park on it, the soonest first, then
//! the greater value (the likelier used); then submission. A request is due
//! while a consumer waits on it, in one of two ways: a step **parks** on it
//! (a decode step's miss, a hint it comes to wait on, repriced so), or a
//! **stream** consumes it at the link's rate (a prompt group's conveyor,
//! which keeps the link at its due depth and parks on no single read). A
//! request read ahead orders by the step expected to park on it (a
//! prediction's), before those wanted at none (a load, a fill): a read
//! ahead saves its step's park only if it lands before it, so the soonest
//! wanted is read first. That step arriving makes it due no more than a
//! wrong prediction would: a parked read never queues behind a prediction. Its depths come from the volume's curve ("A volume's
//! curve"), in bytes in flight:
//!
//! 1. A due piece, parked or streamed, starts whenever the due bytes in
//!    flight leave it room under the due depth.
//! 2. A piece not due starts only while no parked piece is queued, and only
//!    while the parked bytes in flight and those read ahead leave it room
//!    under the knee: below the knee depth still adds rate, so a read ahead
//!    beside parked pieces already in flight runs on throughput they leave
//!    unused, and the knee bounds what a parked read arriving finds in
//!    flight ("A volume's curve"). Holding reads ahead to time no parked
//!    piece is in flight loses that throughput: simulated, a drive-bound
//!    decode took 111 ms a token so against 104 overlapping, a GPU-bound
//!    one 46.9 against 44.2. A stream's bytes are not counted: it takes
//!    the rate it takes, and a read ahead beside it (a bank's fill during a
//!    prompt) shares the device as the stream's own reads do.
//! 3. A request held back at one depth holds back only the requests counted
//!    against it: a due one the due pieces behind it, a parked one
//!    everything read ahead too, a streamed one nothing read ahead.
//!
//! A piece past its depth starts where nothing it is counted against is in
//! flight. So what a wrong read ahead costs a parked read is bounded. One
//! not started when its handle drops costs nothing. One that started and
//! ended while no parked read was outstanding used link time no step was
//! parked on. One in flight when a parked read arrives shares the device
//! with it: the parked read's pieces start at once (rule 1), and its extra
//! time is at most the bytes read ahead in flight over the rate, at most
//! the knee's, which a read ahead adds to only while the parked bytes leave
//! it room under the knee (rule 2): the volume counts that time
//! ([`accounting`], `Totals::shared`). Where no
//! stream runs (decode), these are the rules of a link with one kind of
//! due read.
//!
//! # How reads share the engine
//!
//! A read of `b` bytes the engine serves alone ends `λ + b/D` after it is
//! submitted. Reads queued together overlap their latencies: each read
//! queued behind others holds the engine only for its bytes, `b/D`, so `k`
//! reads submitted at once end `λ + k·b/D` after, and only reads each
//! waited for before the next pay `k·(λ + b/D)`. Here `λ` and `D` are the
//! volume's read line, from a load's own reads: `D` the volume's bytes over
//! its busy time (its [`accounting`]), `λ` what the due reads took beyond
//! that: what the performance model prices every read by. Measured on an
//! RTX 3090 host (EPYC 7313), uncached records at random offsets of Qwen3.6
//! 35B's file (`tests/read_law.rs`): a 1.9 MB record alone 0.53–0.58 ms,
//! sixteen at once 6.69 ms (each more 0.41 ms, 4.7 GB/s), sixteen each
//! waited for 10.97 ms; 256 KiB records 0.29 ms alone and 0.135 ms each more
//! at once (1.9 GB/s), 8 MiB 1.71 ms and 1.61 ms each more (5.3 GB/s). So
//! nothing in the engine serves reads one after another; the queued rate
//! falls with a record's size (a random access per record), which a line
//! through records of the size served carries in its `D`.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

pub mod accounting;
pub mod destination;
pub mod disk;
mod error;
pub mod fabric;
pub mod fence;
pub mod lease;
pub mod metrics;
pub mod plane;
pub mod schedule;
pub mod scheduler;
pub mod store;
pub mod timeline;
pub mod volume;
mod waited;

pub use accounting::{Class, Line, Totals, Waits};
pub use destination::{Buffer, Destination, ALIGNED_HEADROOM, HUGEPAGE_SIZE};
#[cfg(target_os = "linux")]
pub use destination::HugepageBacking;
pub use disk::{adopt_earlier, adopt_volume, cached_pages, is_warm_cache, link_shape, probe_volume, read_cores, CachePolicy, CacheResidency, Curve, EarlierChoice, Lone, OpenError, OpenFile, Point, Reader, ReadWindow, Shape, Urgent, Volume, ALIGNMENT, WARM_CACHE_THRESHOLD_PERCENT};
pub use error::Error;
pub use fabric::{
    BusCoupling, BusDirection, CoupledSetId, CoupledSetSpec, DeviceId, DomainId, Fabric,
    FabricError, FabricSpec, LinkCurve, LinkId, LinkKind, LinkSpec, NumaNodeId, ProducerId,
    RepresentationId, RootComplexId, RoutePlan, RouteStage, SharedBusId, SharedBusSpec, SocId,
    VolumeId,
};
pub use fence::{FenceCapability, FenceError, HostTimeline, MultiProducerTimeline, TimelineObserver, TimelinePoint};
pub use lease::{BufferLease, LeasePool, ReaderPin, ReaderRetirementTracker, SlotKey};
pub use metrics::{
    ActiveDemandPhase, BusLedger, BusMetrics, BusReservation, FabricHorizon, FabricMetricsStore,
    FenceReservationId, FluidRelaxationQuote, LinkHeadroom, LinkLedger, LinkMetrics, TransferQuote,
};
pub use plane::{
    global_plane, BatchId, BlockingClearedHook, BlockingClearedHookGuard, ClaimedBatch, ClaimedOp,
    DemandClaimGuard, DemandPhaseGuard, IntermediateSlotGuard, IntermediateSlotReserve, IoPlane,
    OpState, OwnerTag, PhysicalOpId, PipelineHandle, SubmitError, SubscriberId, TransferHandle,
    TransferOutcome, TransferRequest, TransformTask, BUS_HOST_DDR, BUS_PCIE_ROOT,
    BUS_UNIFIED_FABRIC, DOMAIN_DEVICE_VRAM, DOMAIN_HOST_RAM, DOMAIN_STORAGE, LINK_COPY_D2H,
    LINK_COPY_H2D, LINK_STORAGE_NVME,
};
pub use schedule::{
    BatchCompatibility, ContentKey, GlobalUrgency, LocalDeadline, PlacementRequirement,
    PriorityClass, ScheduleKey,
};
pub use store::{Durability, Eviction, Examining, Exclusive, Held, Layout, Lease, OwnedRecord, Privacy, Record, Shared, Staged, Store, StoreError, Temporary, ABANDONED};
pub use scheduler::{engine_work, io_uring_active, read_buffers, read_workers, register_staging_buffers, AlignedRange, Deadline, Ended, Ending, EngineWork, Flight, Handle, Outstanding, Panic, Range, RegisteredBuffers, Want};
pub use volume::{volume_space, VolumeSpace};
pub use waited::waited_on;

#[cfg(test)]
mod tests;
