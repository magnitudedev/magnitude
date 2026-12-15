//! Linux `io_uring` batched `O_DIRECT` read engine.
//!
//! Replaces up to 32 blocking `pread` worker threads with a single dedicated
//! ring thread (`seismic-uring`) that:
//! - Batches multiple ready pieces from [`crate::scheduler::Queue`] (preserving
//!   exact priority ordering: demand `Parked` before `Streamed` before
//!   `Expected` before `None`) into a single `io_uring_enter` syscall.
//! - Uses `IORING_OP_READ` for single-part direct or bounced reads and
//!   `IORING_OP_READV` for coalesced multi-part zero-bounce scatter-gather reads.
//! - Issues `IORING_OP_ASYNC_CANCEL` for in-flight speculative reads whose
//!   [`crate::Handle`] was dropped, while keeping destinations and bounce
//!   buffers pinned until the read CQE arrives.
//! - Wakes with zero polling via an `eventfd` armed with `IORING_OP_POLL_ADD`.
//! - Falls back transparently to the `pread` worker pool if `io_uring_setup` is
//!   unavailable (`ENOSYS` / `EPERM` / `EACCES`) or disabled via
//!   `SEISMIC_IO_DISABLE_URING=1`.

use super::engine::{Engine, Flight};
use super::fixed::{FixedBufferTable, ReadDispatch, MAX_REGISTERED_BUFFERS};
use super::queue::Taken;
use super::UringSizing;
use crate::disk::{build_iovecs, refuses_direct, refuses_direct_sink, truncated, Shape, SourceFile};
use crate::{Buffer, Destination, Error, ALIGNMENT, HUGEPAGE_SIZE};
use std::collections::{BTreeSet, HashSet};
use std::io;
use std::mem::size_of;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Raw Linux `io_uring` UAPI definitions (zero external crate dependencies)
// ---------------------------------------------------------------------------

const IORING_OFF_SQ_RING: i64 = 0;
const IORING_OFF_CQ_RING: i64 = 0x8000_0000;
const IORING_OFF_SQES: i64 = 0x1000_0000;

const IORING_SETUP_SQPOLL: u32 = 1 << 1;
const IORING_SETUP_R_DISABLED: u32 = 1 << 6;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;

const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_SQ_TASKRUN: u32 = 1 << 1;

const IORING_REGISTER_BUFFERS: libc::c_uint = 0;
const IORING_UNREGISTER_BUFFERS: libc::c_uint = 1;
const IORING_REGISTER_FILES: libc::c_uint = 2;
const IORING_UNREGISTER_FILES: libc::c_uint = 3;
const IORING_REGISTER_FILES_UPDATE: libc::c_uint = 6;
const IORING_REGISTER_PROBE: libc::c_uint = 8;
const IORING_REGISTER_ENABLE_RINGS: libc::c_uint = 12;
const IO_URING_OP_SUPPORTED: u16 = 1 << 0;

const IOSQE_FIXED_FILE: u8 = 1 << 0;

const IORING_OP_READV: u8 = 1;
const IORING_OP_READ_FIXED: u8 = 4;
const IORING_OP_POLL_ADD: u8 = 6;
const IORING_OP_ASYNC_CANCEL: u8 = 14;
const IORING_OP_READ: u8 = 22;

/// Number of sparse fixed-file slots registered per ring via `IORING_REGISTER_FILES`.
const MAX_REGISTERED_FILES: usize = 64;

/// Minimum power-of-two ring size used strictly for kernel `IORING_REGISTER_PROBE`.
const PROBE_RING_ENTRIES: u32 = 8;

/// Reserved `user_data` sentinels (in-flight read ops keep generation < 2^55,
/// so `user_data` never collides with these).
const WAKE_USER_DATA: u64 = u64::MAX;
const CANCEL_USER_DATA: u64 = u64::MAX - 1;

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    op_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    resv: u64,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct IoUringProbeOp {
    op: u8,
    resv: u8,
    flags: u16,
    resv2: u32,
}

const PROBE_OPS_LEN: usize = 32;

#[repr(C)]
struct IoUringProbe {
    last_op: u8,
    ops_len: u8,
    resv: u16,
    resv2: [u32; 3],
    ops: [IoUringProbeOp; PROBE_OPS_LEN],
}

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct IoUringFilesUpdate {
    offset: u32,
    resv: u32,
    fds: u64,
}

const _: () = assert!(size_of::<IoSqringOffsets>() == 40);
const _: () = assert!(size_of::<IoCqringOffsets>() == 40);
const _: () = assert!(size_of::<IoUringParams>() == 120);
const _: () = assert!(size_of::<IoUringSqe>() == 64);
const _: () = assert!(size_of::<IoUringCqe>() == 16);
const _: () = assert!(size_of::<IoUringFilesUpdate>() == 16);

fn sys_io_uring_setup(entries: u32, params: &mut IoUringParams) -> io::Result<OwnedFd> {
    // Never enable `IORING_SETUP_SQPOLL`: it pins a kernel polling thread and
    // adds latency jitter without improving NVMe O_DIRECT throughput.
    debug_assert_eq!(
        params.flags & IORING_SETUP_SQPOLL,
        0,
        "io_uring must never enable SQPOLL"
    );
    // SAFETY: `params` is a valid mutable `IoUringParams` struct for the syscall.
    let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, entries, params as *mut IoUringParams) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `io_uring_setup` returned a fresh file descriptor owned by us.
    Ok(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
}

/// Set up an `io_uring` fd with `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`
/// (plus `IORING_SETUP_R_DISABLED` when `defer_enable` is true so the ring can
/// be moved to its dedicated worker thread before binding `submitter_task`).
/// Falls back cleanly to `flags = 0` ONLY on `EINVAL` (Linux kernels < 6.1);
/// all other errors are returned unmodified.
fn setup_ring_fd(entries: u32, defer_enable: bool) -> io::Result<(OwnedFd, IoUringParams, u32)> {
    let preferred_flags = IORING_SETUP_SINGLE_ISSUER
        | IORING_SETUP_DEFER_TASKRUN
        | if defer_enable { IORING_SETUP_R_DISABLED } else { 0 };
    let mut params = IoUringParams {
        flags: preferred_flags,
        ..IoUringParams::default()
    };
    match sys_io_uring_setup(entries, &mut params) {
        Ok(fd) => Ok((fd, params, preferred_flags)),
        Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
            let mut fallback = IoUringParams::default();
            let fd = sys_io_uring_setup(entries, &mut fallback)?;
            Ok((fd, fallback, 0))
        }
        Err(err) => Err(err),
    }
}

fn sys_io_uring_register_probe(ring_fd: RawFd) -> io::Result<IoUringProbe> {
    let mut probe = IoUringProbe {
        last_op: 0,
        ops_len: 0,
        resv: 0,
        resv2: [0; 3],
        ops: [IoUringProbeOp::default(); PROBE_OPS_LEN],
    };
    // SAFETY: `probe` holds `PROBE_OPS_LEN` trailing `IoUringProbeOp` entries.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_io_uring_register,
            ring_fd,
            IORING_REGISTER_PROBE,
            (&raw mut probe).cast::<libc::c_void>(),
            PROBE_OPS_LEN as libc::c_uint,
        )
    };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(probe)
}

fn probe_supports_required_ops(ring_fd: RawFd) -> io::Result<bool> {
    let probe = sys_io_uring_register_probe(ring_fd)?;
    let supported = |op: u8| -> bool {
        let idx = op as usize;
        idx < usize::from(probe.ops_len)
            && idx < PROBE_OPS_LEN
            && (probe.ops[idx].flags & IO_URING_OP_SUPPORTED) != 0
    };
    if supported(IORING_OP_READ)
        && supported(IORING_OP_READV)
        && supported(IORING_OP_POLL_ADD)
        && supported(IORING_OP_ASYNC_CANCEL)
    {
        Ok(supported(IORING_OP_READ_FIXED))
    } else {
        Err(io::Error::from_raw_os_error(libc::ENOSYS))
    }
}

/// Owned, single-thread Linux `io_uring` instance with mmapped SQ/CQ rings.
pub(crate) struct IoUring {
    fd: OwnedFd,
    sq_ptr: *mut u8,
    sq_size: usize,
    cq_ptr: *mut u8,
    cq_size: usize,
    single_mmap: bool,
    sqes_ptr: *mut IoUringSqe,
    sqes_size: usize,

    sq_head: *const AtomicU32,
    sq_tail_kernel: *const AtomicU32,
    sq_flags: *const AtomicU32,
    sq_mask: u32,
    sq_entries: u32,
    sq_array: *mut u32,
    sq_tail: u32,
    pending_sqes: u32,

    cq_head_kernel: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const IoUringCqe,
    cq_head: u32,

    setup_flags: u32,
    supports_read_fixed: bool,
    buffers_registered: bool,
    files_registered: bool,
}

/// An `IoUring` created on the spawning thread (with `IORING_SETUP_R_DISABLED`
/// when `IORING_SETUP_SINGLE_ISSUER` is active) awaiting handoff to its single
/// owner thread. Calling [`Self::enable`] on the worker thread binds the
/// kernel's `submitter_task` to that thread before any SQE is submitted.
pub(crate) struct PendingRing(IoUring);

// SAFETY: `PendingRing` has not yet been enabled on any thread; it is moved
// exclusively to the single `seismic-uring` thread before [`PendingRing::enable`].
unsafe impl Send for PendingRing {}

impl PendingRing {
    /// Enable the ring on the current thread (`IORING_REGISTER_ENABLE_RINGS`
    /// when created with `IORING_SETUP_R_DISABLED`), binding `SINGLE_ISSUER`
    /// ownership to this thread.
    pub(crate) fn enable(mut self) -> io::Result<IoUring> {
        if (self.0.setup_flags & IORING_SETUP_R_DISABLED) != 0 {
            // SAFETY: enables our owned ring on its dedicated owner thread.
            let ret = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_register,
                    self.0.fd.as_raw_fd(),
                    IORING_REGISTER_ENABLE_RINGS,
                    ptr::null::<libc::c_void>(),
                    0 as libc::c_uint,
                )
            };
            if ret < 0 {
                return Err(io::Error::last_os_error());
            }
            self.0.setup_flags &= !IORING_SETUP_R_DISABLED;
        }
        Ok(self.0)
    }
}

impl IoUring {
    /// Probe whether the kernel supports `io_uring` at our working ring size
    /// with the ops we require (verifying both kernel support and `RLIMIT_MEMLOCK`).
    pub(crate) fn probe() -> io::Result<()> {
        let (fd, _, _) = setup_ring_fd(PROBE_RING_ENTRIES, false)?;
        probe_supports_required_ops(fd.as_raw_fd()).map(|_| ())
    }

    /// Create and mmap a new `io_uring` ring with `entries` SQ slots for
    /// immediate use on the current thread.
    #[cfg(test)]
    pub(crate) fn new(entries: u32) -> io::Result<Self> {
        Self::new_inner(entries, false)
    }

    /// Create and mmap a new `io_uring` ring configured for handoff to a
    /// dedicated worker thread (`IORING_SETUP_R_DISABLED` when `SINGLE_ISSUER`
    /// is active).
    pub(crate) fn new_pending(entries: u32) -> io::Result<PendingRing> {
        Self::new_inner(entries, true).map(PendingRing)
    }

    fn new_inner(entries: u32, defer_enable: bool) -> io::Result<Self> {
        let (fd, params, setup_flags) = setup_ring_fd(entries, defer_enable)?;
        let supports_read_fixed = probe_supports_required_ops(fd.as_raw_fd())?;

        let sq_size = params.sq_off.array as usize + params.sq_entries as usize * size_of::<u32>();
        let cq_size = params.cq_off.cqes as usize + params.cq_entries as usize * size_of::<IoUringCqe>();
        let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        let sq_map_size = if single_mmap { sq_size.max(cq_size) } else { sq_size };

        let mmap_ring = |size: usize, offset: i64| -> io::Result<*mut u8> {
            // SAFETY: mapping kernel-provided io_uring ring region on our owned `fd`.
            let ptr = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    fd.as_raw_fd(),
                    offset,
                )
            };
            if ptr == libc::MAP_FAILED {
                Err(io::Error::last_os_error())
            } else {
                Ok(ptr.cast::<u8>())
            }
        };

        let sq_ptr = mmap_ring(sq_map_size, IORING_OFF_SQ_RING)?;
        let cq_ptr = if single_mmap {
            sq_ptr
        } else {
            match mmap_ring(cq_size, IORING_OFF_CQ_RING) {
                Ok(ptr) => ptr,
                Err(err) => {
                    // SAFETY: `sq_ptr` was just mapped with `sq_map_size`.
                    unsafe { libc::munmap(sq_ptr.cast(), sq_map_size) };
                    return Err(err);
                }
            }
        };

        let sqes_size = params.sq_entries as usize * size_of::<IoUringSqe>();
        let sqes_ptr = match mmap_ring(sqes_size, IORING_OFF_SQES) {
            Ok(ptr) => ptr.cast::<IoUringSqe>(),
            Err(err) => {
                if !single_mmap {
                    // SAFETY: `cq_ptr` was mapped with `cq_size`.
                    unsafe { libc::munmap(cq_ptr.cast(), cq_size) };
                }
                // SAFETY: `sq_ptr` was mapped with `sq_map_size`.
                unsafe { libc::munmap(sq_ptr.cast(), sq_map_size) };
                return Err(err);
            }
        };

        // SAFETY: all offsets are kernel-validated byte offsets inside the mapped ring regions.
        unsafe {
            let sq_head = sq_ptr.add(params.sq_off.head as usize).cast::<AtomicU32>();
            let sq_tail_kernel = sq_ptr.add(params.sq_off.tail as usize).cast::<AtomicU32>();
            let sq_flags = sq_ptr.add(params.sq_off.flags as usize).cast::<AtomicU32>();
            let sq_mask = *sq_ptr.add(params.sq_off.ring_mask as usize).cast::<u32>();
            let sq_entries = *sq_ptr.add(params.sq_off.ring_entries as usize).cast::<u32>();
            let sq_array = sq_ptr.add(params.sq_off.array as usize).cast::<u32>();
            let sq_tail = (*sq_tail_kernel).load(Ordering::Acquire);

            let cq_head_kernel = cq_ptr.add(params.cq_off.head as usize).cast::<AtomicU32>();
            let cq_tail = cq_ptr.add(params.cq_off.tail as usize).cast::<AtomicU32>();
            let cq_mask = *cq_ptr.add(params.cq_off.ring_mask as usize).cast::<u32>();
            let cqes = cq_ptr.add(params.cq_off.cqes as usize).cast::<IoUringCqe>();
            let cq_head = (*cq_head_kernel).load(Ordering::Acquire);

            Ok(Self {
                fd,
                sq_ptr,
                sq_size: sq_map_size,
                cq_ptr,
                cq_size,
                single_mmap,
                sqes_ptr,
                sqes_size,
                sq_head,
                sq_tail_kernel,
                sq_flags,
                sq_mask,
                sq_entries,
                sq_array,
                sq_tail,
                pending_sqes: 0,
                cq_head_kernel,
                cq_tail,
                cq_mask,
                cqes,
                cq_head,
                setup_flags,
                supports_read_fixed,
                buffers_registered: false,
                files_registered: false,
            })
        }
    }

    fn has_defer_taskrun(&self) -> bool {
        (self.setup_flags & IORING_SETUP_DEFER_TASKRUN) != 0
    }

    #[cfg(test)]
    fn has_single_issuer(&self) -> bool {
        (self.setup_flags & IORING_SETUP_SINGLE_ISSUER) != 0
    }

    fn sq_flags_load(&self) -> u32 {
        // SAFETY: `sq_flags` points into the live SQ ring mapping.
        unsafe { (*self.sq_flags).load(Ordering::Acquire) }
    }

    fn supports_read_fixed(&self) -> bool {
        self.supports_read_fixed
    }

    /// Register `iovecs` with the kernel (`IORING_REGISTER_BUFFERS`) after
    /// unregistering any previously active table. Callers must keep every
    /// buffer backing alive until [`Self::unregister_buffers`] or [`Drop`].
    fn register_buffers(&mut self, iovecs: &[libc::iovec]) -> io::Result<()> {
        if self.buffers_registered {
            self.unregister_buffers()?;
        }
        if iovecs.is_empty() {
            return Ok(());
        }
        // SAFETY: `iovecs` points to `iovecs.len()` valid `libc::iovec` structs
        // whose backing allocations remain mapped while registered.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd.as_raw_fd(),
                IORING_REGISTER_BUFFERS,
                iovecs.as_ptr().cast::<libc::c_void>(),
                iovecs.len() as libc::c_uint,
            )
        };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        self.buffers_registered = true;
        Ok(())
    }

    /// Unregister the active fixed buffer table (`IORING_UNREGISTER_BUFFERS`).
    fn unregister_buffers(&mut self) -> io::Result<()> {
        if !self.buffers_registered {
            return Ok(());
        }
        // SAFETY: unregisters fixed buffers on our owned ring `fd`.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd.as_raw_fd(),
                IORING_UNREGISTER_BUFFERS,
                ptr::null::<libc::c_void>(),
                0 as libc::c_uint,
            )
        };
        if ret < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENXIO) {
                // Kernel reports no fixed buffer table is registered.
                self.buffers_registered = false;
                return Ok(());
            }
            return Err(err);
        }
        self.buffers_registered = false;
        Ok(())
    }

    /// Pre-register a sparse fixed-file table of `count` empty slots (`-1`)
    /// via `IORING_REGISTER_FILES`, enabling zero-`fget`/`fput` `IOSQE_FIXED_FILE`
    /// reads updated incrementally via [`Self::update_registered_file`].
    fn register_files_sparse(&mut self, count: usize) -> io::Result<()> {
        if self.files_registered {
            self.unregister_files()?;
        }
        if count == 0 {
            return Ok(());
        }
        let sparse = vec![-1i32; count];
        // SAFETY: `sparse` contains `count` valid `-1` sparse fd entries.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd.as_raw_fd(),
                IORING_REGISTER_FILES,
                sparse.as_ptr().cast::<libc::c_void>(),
                count as libc::c_uint,
            )
        };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        self.files_registered = true;
        Ok(())
    }

    /// Update a single slot in the registered fixed-file table
    /// (`IORING_REGISTER_FILES_UPDATE`). Passing `fd = -1` clears the slot.
    fn update_registered_file(&mut self, slot: u32, fd: RawFd) -> io::Result<()> {
        debug_assert!(self.files_registered, "update_registered_file requires registered file table");
        let fds = [fd];
        let update = IoUringFilesUpdate {
            offset: slot,
            resv: 0,
            fds: fds.as_ptr() as u64,
        };
        // SAFETY: `update` points to a live 1-element `RawFd` array for the syscall.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd.as_raw_fd(),
                IORING_REGISTER_FILES_UPDATE,
                (&raw const update).cast::<libc::c_void>(),
                1 as libc::c_uint,
            )
        };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Unregister the active fixed-file table (`IORING_UNREGISTER_FILES`).
    fn unregister_files(&mut self) -> io::Result<()> {
        if !self.files_registered {
            return Ok(());
        }
        // SAFETY: unregisters fixed files on our owned ring `fd`.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd.as_raw_fd(),
                IORING_UNREGISTER_FILES,
                ptr::null::<libc::c_void>(),
                0 as libc::c_uint,
            )
        };
        self.files_registered = false;
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn sq_space(&self) -> usize {
        // SAFETY: `sq_head` points into the live SQ ring mapping.
        let head = unsafe { (*self.sq_head).load(Ordering::Acquire) };
        self.sq_entries.saturating_sub(self.sq_tail.wrapping_sub(head)) as usize
    }

    fn has_pending_sqes(&self) -> bool {
        self.pending_sqes > 0
    }

    fn push_sqe(&mut self, sqe: IoUringSqe) -> Option<u32> {
        if self.sq_space() == 0 {
            return None;
        }
        let sq_seq = self.sq_tail;
        let idx = (sq_seq & self.sq_mask) as usize;
        // SAFETY: `idx < sq_entries`; we are the sole producer of SQEs.
        unsafe {
            ptr::write(self.sqes_ptr.add(idx), sqe);
            ptr::write(self.sq_array.add(idx), idx as u32);
        }
        self.sq_tail = self.sq_tail.wrapping_add(1);
        self.pending_sqes += 1;
        Some(sq_seq)
    }

    /// Whether the kernel has consumed the SQE written at `sq_seq` from the SQ ring.
    fn sq_consumed(&self, sq_seq: u32) -> bool {
        // SAFETY: `sq_head` points into the live SQ ring mapping.
        let head = unsafe { (*self.sq_head).load(Ordering::Acquire) };
        let unconsumed = self.sq_tail.wrapping_sub(head);
        sq_seq.wrapping_sub(head) >= unconsumed
    }

    /// Wait for at least one already-submitted CQE without submitting any
    /// staged SQEs (`to_submit = 0, min_complete = 1`).
    fn wait_for_cqe(&self) -> io::Result<()> {
        loop {
            // SAFETY: valid `io_uring_enter` syscall on our owned `fd`.
            let ret = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_enter,
                    self.fd.as_raw_fd(),
                    0u32,
                    1u32,
                    IORING_ENTER_GETEVENTS,
                    ptr::null::<libc::sigset_t>(),
                    0usize,
                )
            };
            if ret >= 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
    }

    fn cq_ready(&self) -> u32 {
        // SAFETY: `cq_tail` points into the live CQ ring mapping.
        let tail = unsafe { (*self.cq_tail).load(Ordering::Acquire) };
        tail.wrapping_sub(self.cq_head)
    }

    fn drain_cqes(&mut self, out: &mut Vec<IoUringCqe>) {
        out.clear();
        // SAFETY: `cq_tail` and `cqes` point into the live CQ ring mapping.
        let tail = unsafe { (*self.cq_tail).load(Ordering::Acquire) };
        let mut head = self.cq_head;
        while head != tail {
            let idx = (head & self.cq_mask) as usize;
            // SAFETY: `idx <= cq_mask < cq_entries`.
            let cqe = unsafe { ptr::read(self.cqes.add(idx)) };
            out.push(cqe);
            head = head.wrapping_add(1);
        }
        if head != self.cq_head {
            self.cq_head = head;
            // SAFETY: `cq_head_kernel` points into the live CQ ring mapping.
            unsafe { (*self.cq_head_kernel).store(head, Ordering::Release) };
        }
    }

    fn submit_and_wait(&mut self, min_complete: u32) -> io::Result<u32> {
        if self.pending_sqes > 0 {
            // SAFETY: publishes all SQEs written up to `sq_tail` to the kernel.
            unsafe { (*self.sq_tail_kernel).store(self.sq_tail, Ordering::Release) };
        }
        let to_submit = self.pending_sqes;
        if to_submit == 0 && min_complete == 0 {
            return Ok(0);
        }
        let mut flags = if min_complete > 0 { IORING_ENTER_GETEVENTS } else { 0 };
        if self.has_defer_taskrun() && (self.sq_flags_load() & IORING_SQ_TASKRUN) != 0 {
            flags |= IORING_ENTER_GETEVENTS;
        }
        loop {
            // SAFETY: valid `io_uring_enter` syscall on our owned `fd`.
            let ret = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_enter,
                    self.fd.as_raw_fd(),
                    to_submit,
                    min_complete,
                    flags,
                    ptr::null::<libc::sigset_t>(),
                    0usize,
                )
            };
            if ret >= 0 {
                let submitted = ret as u32;
                self.pending_sqes = self.pending_sqes.saturating_sub(submitted);
                return Ok(submitted);
            }
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::EBUSY | libc::EAGAIN) => return Ok(0),
                _ => return Err(err),
            }
        }
    }
}

impl Drop for IoUring {
    fn drop(&mut self) {
        let _ = self.unregister_files();
        let _ = self.unregister_buffers();
        // SAFETY: all pointers were mapped in `IoUring::new` with these exact sizes.
        unsafe {
            libc::munmap(self.sqes_ptr.cast(), self.sqes_size);
            if !self.single_mmap {
                libc::munmap(self.cq_ptr.cast(), self.cq_size);
            }
            libc::munmap(self.sq_ptr.cast(), self.sq_size);
        }
    }
}

// ---------------------------------------------------------------------------
// Engine control channel (`UringCtl`)
// ---------------------------------------------------------------------------

/// Producer-facing control handle for the Linux `io_uring` ring thread.
pub(crate) struct UringCtl {
    sizing: UringSizing,
    eventfd: OwnedFd,
    wake_pending: AtomicBool,
    failed: AtomicBool,
    cancel_ids: Mutex<Vec<u64>>,
    flights: Mutex<Box<[Option<Flight>]>>,
}

impl UringCtl {
    /// Probe kernel `io_uring` support (honoring `SEISMIC_IO_DISABLE_URING`)
    /// and construct a control channel if available; returns `None` to fall
    /// back cleanly to the `pread` worker pool.
    pub(crate) fn try_new() -> Option<Self> {
        if let Ok(val) = std::env::var("SEISMIC_IO_DISABLE_URING") {
            let trimmed = val.trim();
            if trimmed == "1" || trimmed.eq_ignore_ascii_case("true") {
                tracing::debug!("io_uring disabled via SEISMIC_IO_DISABLE_URING; using pread worker pool");
                return None;
            }
        }
        Self::probe_and_create()
    }

    fn probe_and_create() -> Option<Self> {
        if let Err(err) = IoUring::probe() {
            tracing::info!(
                error = %err,
                "io_uring unavailable; falling back to pread worker pool"
            );
            return None;
        }
        // SAFETY: `eventfd` creates a new non-blocking close-on-exec descriptor.
        let efd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if efd < 0 {
            let err = io::Error::last_os_error();
            tracing::warn!(
                error = %err,
                "eventfd creation failed; falling back to pread worker pool"
            );
            return None;
        }
        // SAFETY: `efd` is a valid fd owned exclusively by `UringCtl`.
        let eventfd = unsafe { OwnedFd::from_raw_fd(efd) };
        let sizing = UringSizing::for_queue_depth(Shape::PENDING.queue_depth());
        Some(Self {
            sizing,
            eventfd,
            wake_pending: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            cancel_ids: Mutex::new(Vec::new()),
            flights: Mutex::new(vec![None; sizing.max_inflight].into_boxed_slice()),
        })
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    pub(crate) fn mark_failed(&self) {
        self.failed.store(true, Ordering::Release);
    }

    /// Create a fresh `PendingRing` for handoff to the dedicated ring thread.
    pub(crate) fn open_ring(&self) -> io::Result<PendingRing> {
        IoUring::new_pending(self.sizing.ring_entries)
    }

    /// Coalesced wakeup: signals `eventfd` at most once until the ring thread
    /// drains it.
    pub(crate) fn wake(&self) {
        if !self.wake_pending.swap(true, Ordering::SeqCst) {
            let val: u64 = 1;
            // SAFETY: `eventfd` is valid for the lifetime of `UringCtl`.
            let _ = unsafe { libc::write(self.eventfd.as_raw_fd(), (&raw const val).cast(), size_of::<u64>()) };
        }
    }

    /// Request asynchronous cancellation of any in-flight reads belonging to
    /// `request_id`.
    pub(crate) fn cancel_inflight(&self, request_id: u64) {
        self.cancel_ids.lock().expect("uring cancel_ids").push(request_id);
        self.wake();
    }

    /// Snapshot live in-flight `Flight`s for [`crate::engine_work`].
    pub(crate) fn snapshot_flights(&self, out: &mut Vec<Flight>) {
        let flights = self.flights.lock().expect("uring flights");
        out.extend(flights.iter().flatten().cloned());
    }

    fn drain_eventfd(&self) {
        let mut buf: u64 = 0;
        loop {
            // SAFETY: `eventfd` is non-blocking; reading 8 bytes drains its counter.
            let n = unsafe { libc::read(self.eventfd.as_raw_fd(), (&raw mut buf).cast(), size_of::<u64>()) };
            if n <= 0 {
                break;
            }
        }
        self.wake_pending.store(false, Ordering::SeqCst);
    }

    fn take_cancels(&self, out: &mut Vec<u64>) {
        out.clear();
        let mut ids = self.cancel_ids.lock().expect("uring cancel_ids");
        out.append(&mut *ids);
    }

    fn insert_flight(&self, slot_idx: usize, flight: Flight) {
        self.flights.lock().expect("uring flights")[slot_idx] = Some(flight);
    }

    fn remove_flight(&self, slot_idx: usize) {
        self.flights.lock().expect("uring flights")[slot_idx] = None;
    }
}

// ---------------------------------------------------------------------------
// In-flight operation state & ring driver loop
// ---------------------------------------------------------------------------

enum OpMode {
    /// Single aligned direct read straight into `taken.piece.parts[0].sink`.
    DirectSingle { sink: NonNull<u8> },
    /// Multi-part contiguous aligned scatter-gather direct read via `IORING_OP_READV`.
    /// `iovecs` is heap-boxed so its pointer stays pinned while in flight.
    DirectVectored { iovecs: Box<[libc::iovec]>, idx: usize },
    /// Read into an aligned host bounce buffer, copied to parts on completion.
    Bounced(Buffer),
    /// Read into the ring's registered 2 MiB hugepage bounce buffer (`READ_FIXED`),
    /// copied to parts on completion.
    FixedBounced(Arc<Buffer>),
}

// SAFETY: `DirectSingle::sink` and `DirectVectored::iovecs` point into
// destinations owned by `InFlightOp::taken.state` until the request ends.
unsafe impl Send for OpMode {}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OpSubmission {
    /// No SQE currently staged or in flight (awaiting re-queue or CQE observed).
    Idle,
    /// SQE written at `sq_seq`; kernel has not been observed consuming it yet.
    Staged { sq_seq: u32 },
    /// Kernel has consumed this op's SQE; buffers/sinks are pinned until its CQE arrives.
    InFlight,
}

/// Ring-local fixed-file table (`IORING_REGISTER_FILES` /
/// `IORING_REGISTER_FILES_UPDATE`) owned exclusively by the `seismic-uring`
/// thread. Keys each slot by `(Arc::as_ptr(&SourceFile), RawFd)` guarded by a
/// `Weak<SourceFile>` so a closed-and-reused OS `RawFd` can never alias a
/// different open file.
struct FileSlot {
    file_ptr: usize,
    weak: Weak<SourceFile>,
    fd: RawFd,
    inflight: u32,
    last_used: u64,
}

impl FileSlot {
    fn empty() -> Self {
        Self {
            file_ptr: 0,
            weak: Weak::new(),
            fd: -1,
            inflight: 0,
            last_used: 0,
        }
    }
}

struct FixedFileTable {
    slots: Vec<FileSlot>,
    clock: u64,
}

impl FixedFileTable {
    fn new(ring: &mut IoUring) -> Self {
        match ring.register_files_sparse(MAX_REGISTERED_FILES) {
            Ok(()) => Self {
                slots: (0..MAX_REGISTERED_FILES).map(|_| FileSlot::empty()).collect(),
                clock: 0,
            },
            Err(err) => {
                tracing::info!(
                    error = %err,
                    count = MAX_REGISTERED_FILES,
                    "io_uring IORING_REGISTER_FILES failed; falling back to unregistered fds"
                );
                Self {
                    slots: Vec::new(),
                    clock: 0,
                }
            }
        }
    }

    /// Acquire a fixed-file slot for `(file, fd)`, registering it lazily via
    /// `IORING_REGISTER_FILES_UPDATE` on cache miss. Returns `None` if fixed
    /// files are unavailable or all slots are currently in flight.
    fn acquire(&mut self, ring: &mut IoUring, file: &Arc<SourceFile>, fd: RawFd) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let file_ptr = Arc::as_ptr(file) as usize;
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;

        // Fast path: already registered and the owning `SourceFile` is still alive.
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.fd == fd && slot.file_ptr == file_ptr && slot.weak.strong_count() > 0 {
                slot.inflight += 1;
                slot.last_used = tick;
                return Some(idx as u32);
            }
        }

        // Pick an idle victim: prefer empty, then dead `Weak`, then LRU idle.
        let mut empty_victim: Option<usize> = None;
        let mut dead_victim: Option<usize> = None;
        let mut lru_victim: Option<(usize, u64)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.inflight > 0 {
                continue;
            }
            if slot.fd == -1 {
                empty_victim = Some(idx);
                break;
            }
            if slot.weak.strong_count() == 0 {
                dead_victim.get_or_insert(idx);
            } else if lru_victim.is_none_or(|(_, best)| slot.last_used < best) {
                lru_victim = Some((idx, slot.last_used));
            }
        }
        let victim = empty_victim.or(dead_victim).or(lru_victim.map(|(idx, _)| idx))?;

        if ring.update_registered_file(victim as u32, fd).is_err() {
            return None;
        }
        let slot = &mut self.slots[victim];
        slot.file_ptr = file_ptr;
        slot.weak = Arc::downgrade(file);
        slot.fd = fd;
        slot.inflight = 1;
        slot.last_used = tick;
        Some(victim as u32)
    }

    fn release(&mut self, slot: Option<u32>) {
        if let Some(idx) = slot {
            let entry = &mut self.slots[idx as usize];
            debug_assert!(entry.inflight > 0, "fixed file slot inflight underflow");
            entry.inflight = entry.inflight.saturating_sub(1);
        }
    }

    /// Release kernel `struct file` references for any idle slots whose
    /// `SourceFile` has already been dropped.
    fn sweep_dead(&mut self, ring: &mut IoUring) {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.fd != -1 && slot.inflight == 0 && slot.weak.strong_count() == 0 {
                if ring.update_registered_file(idx as u32, -1).is_ok() {
                    *slot = FileSlot::empty();
                }
            }
        }
    }
}

struct InFlightOp {
    user_data: u64,
    taken: Taken,
    fd: RawFd,
    fixed_file_slot: Option<u32>,
    span: usize,
    wanted: usize,
    done: usize,
    direct: bool,
    drop_after: bool,
    cancelling: bool,
    is_fixed: bool,
    submission: OpSubmission,
    mode: OpMode,
}

/// Backing retained indefinitely when a fatal `io_uring_enter` error prevents
/// proving kernel quiescence for an already-submitted operation.
#[allow(dead_code)]
enum Quarantined {
    Bounce(Buffer),
    FixedBounce(Arc<Buffer>),
    DirectOp(InFlightOp),
}

static QUARANTINE: Mutex<Vec<Quarantined>> = Mutex::new(Vec::new());

fn quarantine(item: Quarantined) {
    QUARANTINE.lock().unwrap_or_else(|e| e.into_inner()).push(item);
}

fn promote_consumed_sqes(ring: &IoUring, slots: &mut [Option<InFlightOp>]) {
    for op in slots.iter_mut().flatten() {
        if let OpSubmission::Staged { sq_seq } = op.submission {
            if ring.sq_consumed(sq_seq) {
                op.submission = OpSubmission::InFlight;
            }
        }
    }
}

impl InFlightOp {
    /// Build the next SQE for this op (initial submission or short-read / fallback retry),
    /// returning `(sqe, is_fixed)`. When the target slice lies inside a buffer registered
    /// in `fixed_table`, dispatches `IORING_OP_READ_FIXED`; otherwise falls back cleanly
    /// to `IORING_OP_READ` / `IORING_OP_READV`.
    fn build_sqe(&self, fixed_table: &FixedBufferTable) -> io::Result<(IoUringSqe, bool)> {
        let offset = self.taken.piece.start + self.done as u64;
        let remaining = self.span - self.done;
        let len = u32::try_from(remaining)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "read piece exceeds u32::MAX"))?;
        let (sqe_fd, sqe_flags) = match self.fixed_file_slot {
            Some(slot) => (slot as i32, IOSQE_FIXED_FILE),
            None => (self.fd, 0),
        };
        let single_sqe = |ptr: NonNull<u8>| -> (IoUringSqe, bool) {
            match fixed_table.dispatch(ptr, remaining) {
                ReadDispatch::Fixed(slice) => (
                    IoUringSqe {
                        opcode: IORING_OP_READ_FIXED,
                        flags: sqe_flags,
                        fd: sqe_fd,
                        off: offset,
                        addr: slice.addr,
                        len: slice.len,
                        buf_index: slice.buf_index,
                        user_data: self.user_data,
                        ..IoUringSqe::default()
                    },
                    true,
                ),
                ReadDispatch::Unregistered => (
                    IoUringSqe {
                        opcode: IORING_OP_READ,
                        flags: sqe_flags,
                        fd: sqe_fd,
                        off: offset,
                        addr: ptr.as_ptr() as u64,
                        len,
                        user_data: self.user_data,
                        ..IoUringSqe::default()
                    },
                    false,
                ),
            }
        };
        match &self.mode {
            OpMode::DirectSingle { sink } => {
                // SAFETY: `self.done < self.span`, stays within the part's destination slice.
                let ptr = unsafe { NonNull::new_unchecked(sink.as_ptr().add(self.done)) };
                Ok(single_sqe(ptr))
            }
            OpMode::Bounced(buffer) => {
                // SAFETY: `self.done < self.span <= buffer.len()`.
                let base = Destination::region(buffer).0.as_ptr();
                let ptr = unsafe { NonNull::new_unchecked(base.add(self.done)) };
                Ok(single_sqe(ptr))
            }
            OpMode::FixedBounced(buffer) => {
                // SAFETY: `self.done < self.span <= buffer.len()`.
                let base = Destination::region(buffer.as_ref()).0.as_ptr();
                let ptr = unsafe { NonNull::new_unchecked(base.add(self.done)) };
                Ok(single_sqe(ptr))
            }
            OpMode::DirectVectored { iovecs, idx } => {
                let rem = &iovecs[*idx..];
                Ok((
                    IoUringSqe {
                        opcode: IORING_OP_READV,
                        flags: sqe_flags,
                        fd: sqe_fd,
                        off: offset,
                        addr: rem.as_ptr() as u64,
                        len: rem.len() as u32,
                        user_data: self.user_data,
                        ..IoUringSqe::default()
                    },
                    false,
                ))
            }
        }
    }

    fn advance_vectored(&mut self, mut advance: usize) {
        let OpMode::DirectVectored { iovecs, idx } = &mut self.mode else {
            return;
        };
        while advance > 0 && *idx < iovecs.len() {
            if advance >= iovecs[*idx].iov_len {
                advance -= iovecs[*idx].iov_len;
                iovecs[*idx].iov_len = 0;
                *idx += 1;
            } else {
                // SAFETY: `advance < iov_len`, stays within the part's slice.
                iovecs[*idx].iov_base = unsafe { (iovecs[*idx].iov_base as *mut u8).add(advance).cast() };
                iovecs[*idx].iov_len -= advance;
                advance = 0;
            }
        }
    }
}

fn take_scratch(local: &mut Vec<Buffer>, engine: &Engine, span: usize) -> Buffer {
    if let Some(pos) = local.iter().position(|buf| buf.len() >= span) {
        return local.swap_remove(pos);
    }
    engine.buffers.take(span)
}

fn return_scratch(local: &mut Vec<Buffer>, engine: &Engine, buffer: Buffer, max_local_scratch: usize) {
    if local.len() < max_local_scratch {
        local.push(buffer);
    } else {
        engine.buffers.give(buffer);
    }
}

fn drain_scratch(local: &mut Vec<Buffer>, engine: &Engine) {
    for buffer in local.drain(..) {
        engine.buffers.give(buffer);
    }
}

fn complete_success(
    engine: &Engine,
    ctl: &UringCtl,
    op: InFlightOp,
    local_scratch: &mut Vec<Buffer>,
    fixed_bounce_busy: &mut bool,
    fixed_files: &mut FixedFileTable,
) {
    fixed_files.release(op.fixed_file_slot);
    let now = Instant::now();
    let piece = &op.taken.piece;
    crate::timeline::note_at(
        now,
        crate::timeline::Kind::Read,
        0,
        (piece.start as i64, (piece.end - piece.start) as i64, 0),
    );
    let direct = !matches!(op.mode, OpMode::Bounced(_) | OpMode::FixedBounced(_));
    engine.read_returned_uring(op.taken.returned(now, direct));
    ctl.remove_flight((op.user_data & 0xFF) as usize);

    let land_result = match op.mode {
        OpMode::DirectSingle { .. } | OpMode::DirectVectored { .. } => Ok(()),
        OpMode::Bounced(mut buffer) => {
            let res = op.taken.state.submitter.run(|| {
                let bytes = buffer.bytes_mut();
                for part in &piece.parts {
                    // SAFETY: `part.length` bytes of the part's sink, owned by this request until it ends.
                    unsafe {
                        ptr::copy_nonoverlapping(bytes[part.from..].as_ptr(), part.sink.as_ptr(), part.length);
                    }
                }
            });
            return_scratch(local_scratch, engine, buffer, ctl.sizing.max_local_scratch);
            res
        }
        OpMode::FixedBounced(buffer) => {
            let res = op.taken.state.submitter.run(|| {
                // SAFETY: `fixed_bounce_busy` guarantees exclusive ownership of
                // `buffer` for this single completed read.
                let bytes = unsafe { buffer.bytes() };
                for part in &piece.parts {
                    // SAFETY: `part.length` bytes of the part's sink, owned by this request until it ends.
                    unsafe {
                        ptr::copy_nonoverlapping(bytes[part.from..].as_ptr(), part.sink.as_ptr(), part.length);
                    }
                }
            });
            *fixed_bounce_busy = false;
            res
        }
    };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match land_result {
        Ok(()) => op.taken.state.pieces_ended(1, [], None),
        Err(panic) => op.taken.state.pieces_ended(1, [], Some(panic)),
    }));
}

fn complete_cancelled(
    engine: &Engine,
    ctl: &UringCtl,
    op: InFlightOp,
    local_scratch: &mut Vec<Buffer>,
    fixed_bounce_busy: &mut bool,
    fixed_files: &mut FixedFileTable,
) {
    fixed_files.release(op.fixed_file_slot);
    match op.mode {
        OpMode::Bounced(buffer) => {
            return_scratch(local_scratch, engine, buffer, ctl.sizing.max_local_scratch);
        }
        OpMode::FixedBounced(_) => {
            *fixed_bounce_busy = false;
        }
        OpMode::DirectSingle { .. } | OpMode::DirectVectored { .. } => {}
    }
    let now = Instant::now();
    let piece = &op.taken.piece;
    engine.read_returned_uring(op.taken.returned(now, false));
    ctl.remove_flight((op.user_data & 0xFF) as usize);

    let cancelled = Arc::new(Error::Cancelled);
    let failed: Vec<(usize, Arc<Error>)> = piece
        .parts
        .iter()
        .map(|part| part.range)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|range| (range, cancelled.clone()))
        .collect();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        op.taken.state.pieces_ended(1, failed, None);
    }));
}

fn complete_failure(
    engine: &Engine,
    ctl: &UringCtl,
    op: InFlightOp,
    error: Error,
    local_scratch: &mut Vec<Buffer>,
    fixed_bounce_busy: &mut bool,
    fixed_files: &mut FixedFileTable,
) {
    fixed_files.release(op.fixed_file_slot);
    match op.mode {
        OpMode::Bounced(buffer) => {
            return_scratch(local_scratch, engine, buffer, ctl.sizing.max_local_scratch);
        }
        OpMode::FixedBounced(_) => {
            *fixed_bounce_busy = false;
        }
        OpMode::DirectSingle { .. } | OpMode::DirectVectored { .. } => {}
    }
    let piece = &op.taken.piece;
    let file = &op.taken.file;
    // Isolate failures on multi-part pieces by retrying each part alone (matching `work()`).
    let read = op.taken.state.submitter.run(|| {
        if piece.parts.len() == 1 {
            vec![(piece.parts[0].range, Arc::new(error))]
        } else {
            let mut single_scratch = local_scratch.pop();
            let failed: Vec<_> = piece
                .parts_alone()
                .filter_map(|alone| {
                    let range = alone.parts[0].range;
                    file.read_piece(&alone, &mut single_scratch, &engine.buffers)
                        .err()
                        .map(|err| (range, Arc::new(err)))
                })
                .collect();
            if let Some(buf) = single_scratch {
                return_scratch(local_scratch, engine, buf, ctl.sizing.max_local_scratch);
            }
            failed
        }
    });
    let now = Instant::now();
    crate::timeline::note_at(
        now,
        crate::timeline::Kind::Read,
        0,
        (piece.start as i64, (piece.end - piece.start) as i64, 0),
    );
    engine.read_returned_uring(op.taken.returned(now, false));
    ctl.remove_flight((op.user_data & 0xFF) as usize);

    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match read {
        Ok(failed) => op.taken.state.pieces_ended(1, failed, None),
        Err(panic) => op.taken.state.pieces_ended(1, [], Some(panic)),
    }));
}

/// Fail an operation terminally without retrying multi-part pieces via `pread`.
///
/// When `quarantine_bounce` is true, any `OpMode::Bounced(buffer)` is retained
/// in [`QUARANTINE`] instead of being returned to `local_scratch` /
/// `engine.buffers` so a potentially still-running kernel write cannot race
/// buffer reuse.
fn complete_terminal_failure(
    engine: &Engine,
    ctl: &UringCtl,
    mut op: InFlightOp,
    error: Error,
    local_scratch: &mut Vec<Buffer>,
    quarantine_bounce: bool,
) {
    match std::mem::replace(
        &mut op.mode,
        OpMode::DirectSingle {
            sink: NonNull::dangling(),
        },
    ) {
        OpMode::Bounced(buffer) => {
            if quarantine_bounce {
                quarantine(Quarantined::Bounce(buffer));
            } else {
                return_scratch(local_scratch, engine, buffer, ctl.sizing.max_local_scratch);
            }
        }
        OpMode::FixedBounced(buffer) => {
            if quarantine_bounce {
                quarantine(Quarantined::FixedBounce(buffer));
            }
        }
        OpMode::DirectSingle { .. } | OpMode::DirectVectored { .. } => {}
    }
    let now = Instant::now();
    let piece = &op.taken.piece;
    crate::timeline::note_at(
        now,
        crate::timeline::Kind::Read,
        0,
        (piece.start as i64, (piece.end - piece.start) as i64, 0),
    );
    engine.read_returned_uring(op.taken.returned(now, false));
    ctl.remove_flight((op.user_data & 0xFF) as usize);

    let shared_err = Arc::new(error);
    let failed: Vec<(usize, Arc<Error>)> = piece
        .parts
        .iter()
        .map(|part| part.range)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|range| (range, shared_err.clone()))
        .collect();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        op.taken.state.pieces_ended(1, failed, None);
    }));
}

/// Attempt to cancel and drain all already-submitted (`OpSubmission::InFlight`)
/// operations to proven CQE quiescence without submitting any never-submitted
/// (`OpSubmission::Staged`) read SQEs.
fn quiesce_ring_for_fatal(ring: &mut IoUring, slots: &mut [Option<InFlightOp>]) {
    promote_consumed_sqes(ring, slots);

    let mut cqe_buf: Vec<IoUringCqe> = Vec::with_capacity(64);
    let drain_inflight_cqes =
        |ring: &mut IoUring, slots: &mut [Option<InFlightOp>], cqe_buf: &mut Vec<IoUringCqe>| {
            ring.drain_cqes(cqe_buf);
            for cqe in cqe_buf.drain(..) {
                if cqe.user_data == WAKE_USER_DATA || cqe.user_data == CANCEL_USER_DATA {
                    continue;
                }
                let slot_idx = (cqe.user_data & 0xFF) as usize;
                if let Some(op) = slots.get_mut(slot_idx).and_then(Option::as_mut) {
                    if op.user_data == cqe.user_data && op.submission == OpSubmission::InFlight {
                        // CQE observed: kernel has finished touching this op's backing.
                        op.submission = OpSubmission::Idle;
                    }
                }
            }
        };

    drain_inflight_cqes(ring, slots, &mut cqe_buf);

    let has_inflight = |slots: &[Option<InFlightOp>]| -> bool {
        slots
            .iter()
            .flatten()
            .any(|op| op.submission == OpSubmission::InFlight)
    };

    let mut cancel_submit_failed = false;
    while has_inflight(slots) {
        // Only issue `ASYNC_CANCEL` SQEs if no unsubmitted `Staged` read SQEs sit
        // ahead of them in the SQ ring; otherwise wait with `to_submit = 0` so
        // never-submitted ops are never accidentally submitted.
        if !ring.has_pending_sqes() && !cancel_submit_failed {
            let mut pushed_cancel = false;
            for op in slots.iter_mut().flatten() {
                if op.submission == OpSubmission::InFlight && !op.cancelling {
                    let cancel_sqe = IoUringSqe {
                        opcode: IORING_OP_ASYNC_CANCEL,
                        addr: op.user_data,
                        user_data: CANCEL_USER_DATA,
                        ..IoUringSqe::default()
                    };
                    if ring.push_sqe(cancel_sqe).is_some() {
                        op.cancelling = true;
                        pushed_cancel = true;
                    }
                }
            }
            if pushed_cancel {
                match ring.submit_and_wait(1) {
                    Ok(_) => {
                        drain_inflight_cqes(ring, slots, &mut cqe_buf);
                        continue;
                    }
                    Err(_) => {
                        cancel_submit_failed = true;
                    }
                }
            }
        }
        if ring.wait_for_cqe().is_err() {
            break;
        }
        drain_inflight_cqes(ring, slots, &mut cqe_buf);
    }
}

/// Quiesce or quarantine all tracked operations after a fatal `io_uring_enter`
/// error, drop `ring` before any buffer reuse or fallback, and only then signal
/// terminal failure for proven-quiescent / never-submitted ops (plus bounced ops
/// whose bounce buffer was quarantined).
fn abort_ring_fatal(
    engine: &'static Engine,
    ctl: &'static UringCtl,
    mut ring: IoUring,
    mut slots: Vec<Option<InFlightOp>>,
    mut local_scratch: Vec<Buffer>,
    registered_owners: Vec<Arc<dyn Destination>>,
    fixed_bounce: Option<Arc<Buffer>>,
    err: io::Error,
) {
    tracing::error!(
        error = %err,
        "fatal io_uring_enter error; quiescing ring and falling back to thread pool"
    );
    ctl.mark_failed();

    // 1. Drive already-submitted ops to proven CQE quiescence if possible.
    quiesce_ring_for_fatal(&mut ring, &mut slots);

    // 2. Drop the ring (unregistering fixed buffers, unmapping rings, and
    //    closing `ring.fd`) BEFORE releasing registered owners, returning any
    //    scratch buffers, signalling terminal failure, or starting fallback.
    drop(ring);
    drop(registered_owners);
    drop(fixed_bounce);

    // 3. Retire proven-quiescent / never-submitted ops, and quarantine any
    //    unquiesced `InFlight` backing so kernel writes can never race reuse.
    let kind = err.kind();
    let msg = format!("io_uring_enter failed: {err}");
    let mut quarantined_bounced = 0usize;
    let mut quarantined_direct = 0usize;
    for slot in &mut slots {
        let Some(op) = slot.take() else {
            continue;
        };
        match op.submission {
            OpSubmission::Idle | OpSubmission::Staged { .. } => {
                complete_terminal_failure(
                    engine,
                    ctl,
                    op,
                    io::Error::new(kind, msg.clone()).into(),
                    &mut local_scratch,
                    false,
                );
            }
            OpSubmission::InFlight => match &op.mode {
                OpMode::Bounced(_) | OpMode::FixedBounced(_) => {
                    // Kernel only received the bounce buffer, never `part.sink`:
                    // quarantine the bounce buffer and signal terminal failure.
                    quarantined_bounced += 1;
                    complete_terminal_failure(
                        engine,
                        ctl,
                        op,
                        io::Error::new(kind, msg.clone()).into(),
                        &mut local_scratch,
                        true,
                    );
                }
                OpMode::DirectSingle { .. } | OpMode::DirectVectored { .. } => {
                    // Kernel received raw pointers directly into `part.sink` (and
                    // `iovecs`): retain the entire op without signalling
                    // `pieces_ended` so the destination cannot be freed or reused.
                    quarantined_direct += 1;
                    quarantine(Quarantined::DirectOp(op));
                }
            },
        }
    }
    if quarantined_bounced > 0 || quarantined_direct > 0 {
        tracing::error!(
            quarantined_bounced,
            quarantined_direct,
            "io_uring fatal teardown quarantined unquiesced in-flight operations"
        );
    }

    // 4. Return only safe local scratch buffers and start the thread-pool fallback.
    drain_scratch(&mut local_scratch, engine);
    engine.fallback_from_uring();
}

/// Synchronize `ring`'s `IORING_REGISTER_BUFFERS` table with the engine's
/// external staging registry plus the ring's optional 2 MiB hugepage bounce
/// buffer. Caller MUST ensure `inflight_fixed == 0`.
fn sync_registered_buffers(
    ring: &mut IoUring,
    engine: &Engine,
    fixed_bounce: &Option<Arc<Buffer>>,
    fixed_table: &mut FixedBufferTable,
    registered_owners: &mut Vec<Arc<dyn Destination>>,
    registered_gen: &mut u64,
    fixed_dirty: &mut bool,
) {
    let (gen, mut snapshot) = engine.fixed_registry.snapshot();
    if let Some(buf) = fixed_bounce {
        snapshot.push(Arc::clone(buf) as Arc<dyn Destination>);
    }

    let mut owners = Vec::with_capacity(snapshot.len().min(MAX_REGISTERED_BUFFERS));
    let mut regions = Vec::with_capacity(snapshot.len().min(MAX_REGISTERED_BUFFERS));
    let mut iovecs = Vec::with_capacity(snapshot.len().min(MAX_REGISTERED_BUFFERS));
    for owner in snapshot {
        if iovecs.len() >= MAX_REGISTERED_BUFFERS {
            break;
        }
        let (base, len) = owner.region();
        if len == 0 {
            continue;
        }
        iovecs.push(libc::iovec {
            iov_base: base.as_ptr().cast::<libc::c_void>(),
            iov_len: len,
        });
        regions.push((base, len));
        owners.push(owner);
    }

    match ring.register_buffers(&iovecs) {
        Ok(()) => {
            *fixed_table = FixedBufferTable::from_regions(&regions);
            *registered_owners = owners;
            *registered_gen = gen;
            *fixed_dirty = false;
        }
        Err(err) => {
            tracing::info!(
                error = %err,
                count = iovecs.len(),
                buffers_still_registered = ring.buffers_registered,
                "io_uring IORING_REGISTER_BUFFERS failed; falling back to unregistered IORING_OP_READ"
            );
            *fixed_table = FixedBufferTable::default();
            if ring.buffers_registered {
                // `IORING_UNREGISTER_BUFFERS` failed so the kernel still holds
                // pins to the previous table. Retain `registered_owners` to
                // keep those pages mapped and keep `fixed_dirty = true` to
                // retry on the next quiet point.
                *fixed_dirty = true;
            } else {
                registered_owners.clear();
                *registered_gen = gen;
                *fixed_dirty = false;
            }
        }
    }
}

/// Main loop for the dedicated `seismic-uring` thread.
pub(crate) fn run_ring(engine: &'static Engine, ctl: &'static UringCtl, pending_ring: PendingRing) {
    crate::waited_on();

    let mut ring = match pending_ring.enable() {
        Ok(ring) => ring,
        Err(err) => {
            tracing::error!(
                error = %err,
                "io_uring IORING_REGISTER_ENABLE_RINGS failed; falling back to thread pool"
            );
            ctl.mark_failed();
            engine.fallback_from_uring();
            return;
        }
    };

    let max_inflight = ctl.sizing.max_inflight;
    let max_local_scratch = ctl.sizing.max_local_scratch;
    let mut slots: Vec<Option<InFlightOp>> = (0..max_inflight).map(|_| None).collect();
    let mut free_slots: Vec<usize> = (0..max_inflight).rev().collect();
    let mut inflight_count: usize = 0;
    let mut inflight_fixed: usize = 0;
    let mut generation: u64 = 1;
    let mut poll_armed = false;

    let mut cqe_buf: Vec<IoUringCqe> = Vec::with_capacity(64);
    let mut resubmit: Vec<usize> = Vec::with_capacity(16);
    let mut cancels: Vec<u64> = Vec::with_capacity(16);
    let mut cancel_set: HashSet<u64> = HashSet::new();
    let mut batch_taken: Vec<Taken> = Vec::with_capacity(max_inflight);
    let mut local_scratch: Vec<Buffer> = Vec::with_capacity(max_local_scratch);

    // Registered fixed-buffer and fixed-file state (external staging pools +
    // optional 2 MiB hugepage internal bounce buffer + open `SourceFile` fds).
    // Declared before any sync so `ring` is always dropped before
    // `registered_owners` and `fixed_bounce` on exit.
    let mut fixed_files = FixedFileTable::new(&mut ring);
    let mut fixed_table = FixedBufferTable::default();
    let mut registered_owners: Vec<Arc<dyn Destination>> = Vec::new();
    let mut registered_gen: u64 = 0;
    let mut fixed_bounce: Option<Arc<Buffer>> = None;
    let mut fixed_bounce_busy = false;
    let mut fixed_dirty = false;

    if ring.supports_read_fixed() && engine.fixed_registry.generation() != 0 {
        sync_registered_buffers(
            &mut ring,
            engine,
            &fixed_bounce,
            &mut fixed_table,
            &mut registered_owners,
            &mut registered_gen,
            &mut fixed_dirty,
        );
    }

    loop {
        // 1. Drain all completed CQEs from the ring (zero syscalls).
        ring.drain_cqes(&mut cqe_buf);
        resubmit.clear();

        for cqe in cqe_buf.drain(..) {
            if cqe.user_data == WAKE_USER_DATA {
                poll_armed = false;
                ctl.drain_eventfd();
                continue;
            }
            if cqe.user_data == CANCEL_USER_DATA {
                continue;
            }
            let slot_idx = (cqe.user_data & 0xFF) as usize;
            let matches = slots
                .get(slot_idx)
                .and_then(Option::as_ref)
                .is_some_and(|op| op.user_data == cqe.user_data);
            if !matches {
                continue;
            }

            if let Some(op) = slots[slot_idx].as_mut() {
                if op.is_fixed {
                    inflight_fixed -= 1;
                    op.is_fixed = false;
                }
            }

            if cqe.res == -libc::EINTR || cqe.res == -libc::EAGAIN {
                if let Some(op) = slots[slot_idx].as_mut() {
                    op.submission = OpSubmission::Idle;
                }
                resubmit.push(slot_idx);
                continue;
            }
            if cqe.res == -libc::ECANCELED {
                let op = slots[slot_idx].take().expect("matched slot");
                free_slots.push(slot_idx);
                inflight_count -= 1;
                complete_cancelled(engine, ctl, op, &mut local_scratch, &mut fixed_bounce_busy, &mut fixed_files);
                continue;
            }
            if cqe.res < 0 {
                let errno = -cqe.res;
                let io_err = io::Error::from_raw_os_error(errno);
                let op = slots[slot_idx].as_mut().expect("matched slot");

                if op.direct && !(op.done as u64).is_multiple_of(ALIGNMENT) {
                    let op = slots[slot_idx].take().expect("matched slot");
                    free_slots.push(slot_idx);
                    inflight_count -= 1;
                    let err = io::Error::new(
                        io_err.kind(),
                        format!(
                            "a direct read at {}, misaligned {} bytes in by a short read: {io_err}",
                            op.taken.piece.start, op.done
                        ),
                    );
                    complete_failure(
                        engine,
                        ctl,
                        op,
                        err.into(),
                        &mut local_scratch,
                        &mut fixed_bounce_busy,
                        &mut fixed_files,
                    );
                    continue;
                }

                if op.direct
                    && refuses_direct_sink(&io_err)
                    && !matches!(op.mode, OpMode::Bounced(_) | OpMode::FixedBounced(_))
                {
                    // Direct I/O into device-mapped sink (`VM_IO`/`VM_PFNMAP`) failed `EFAULT`;
                    // bounce through aligned host scratch while keeping `O_DIRECT` active.
                    let buf = take_scratch(&mut local_scratch, engine, op.span);
                    op.mode = OpMode::Bounced(buf);
                    op.done = 0;
                    op.submission = OpSubmission::Idle;
                    resubmit.push(slot_idx);
                    continue;
                }

                if op.direct && refuses_direct(&io_err) {
                    match op.taken.file.activate_direct_fallback(&io_err) {
                        Ok(cached) => {
                            let new_fd = cached.as_raw_fd();
                            fixed_files.release(op.fixed_file_slot.take());
                            op.fd = new_fd;
                            op.fixed_file_slot = fixed_files.acquire(&mut ring, &op.taken.file, new_fd);
                            op.direct = false;
                            op.drop_after = true;
                            op.done = 0;
                            op.submission = OpSubmission::Idle;
                            if matches!(op.mode, OpMode::DirectVectored { .. }) {
                                let (arr, count) = build_iovecs(&op.taken.piece.parts);
                                op.mode = OpMode::DirectVectored {
                                    iovecs: arr[..count].to_vec().into_boxed_slice(),
                                    idx: 0,
                                };
                            }
                            resubmit.push(slot_idx);
                            continue;
                        }
                        Err(err) => {
                            let op = slots[slot_idx].take().expect("matched slot");
                            free_slots.push(slot_idx);
                            inflight_count -= 1;
                            complete_failure(
                                engine,
                                ctl,
                                op,
                                err,
                                &mut local_scratch,
                                &mut fixed_bounce_busy,
                                &mut fixed_files,
                            );
                            continue;
                        }
                    }
                }

                let op = slots[slot_idx].take().expect("matched slot");
                free_slots.push(slot_idx);
                inflight_count -= 1;
                complete_failure(
                    engine,
                    ctl,
                    op,
                    io_err.into(),
                    &mut local_scratch,
                    &mut fixed_bounce_busy,
                    &mut fixed_files,
                );
                continue;
            }

            // cqe.res >= 0
            let n = cqe.res as usize;
            let op = slots[slot_idx].as_mut().expect("matched slot");
            if n == 0 {
                if op.done < op.wanted {
                    let op = slots[slot_idx].take().expect("matched slot");
                    free_slots.push(slot_idx);
                    inflight_count -= 1;
                    complete_failure(
                        engine,
                        ctl,
                        op,
                        truncated().into(),
                        &mut local_scratch,
                        &mut fixed_bounce_busy,
                        &mut fixed_files,
                    );
                } else {
                    let op = slots[slot_idx].take().expect("matched slot");
                    free_slots.push(slot_idx);
                    inflight_count -= 1;
                    finish_read(engine, ctl, op, &mut local_scratch, &mut fixed_bounce_busy, &mut fixed_files);
                }
                continue;
            }
            op.done += n;
            op.advance_vectored(n);
            if op.done < op.wanted {
                op.submission = OpSubmission::Idle;
                resubmit.push(slot_idx);
            } else {
                let op = slots[slot_idx].take().expect("matched slot");
                free_slots.push(slot_idx);
                inflight_count -= 1;
                finish_read(engine, ctl, op, &mut local_scratch, &mut fixed_bounce_busy, &mut fixed_files);
            }
        }

        // 1b. Sync `IORING_REGISTER_BUFFERS` whenever no `READ_FIXED` is in flight
        //     and the external staging registry or internal bounce buffer changed.
        if ring.supports_read_fixed()
            && inflight_fixed == 0
            && (fixed_dirty || engine.fixed_registry.generation() != registered_gen)
        {
            sync_registered_buffers(
                &mut ring,
                engine,
                &fixed_bounce,
                &mut fixed_table,
                &mut registered_owners,
                &mut registered_gen,
                &mut fixed_dirty,
            );
        }

        // 2. Re-queue short-read continuations and fallback retries.
        for slot_idx in resubmit.drain(..) {
            if let Some(op) = slots[slot_idx].as_ref() {
                match op.build_sqe(&fixed_table) {
                    Ok((sqe, is_fixed)) => {
                        let sq_seq = match ring.push_sqe(sqe) {
                            Some(seq) => seq,
                            None => {
                                let res = ring.submit_and_wait(0);
                                promote_consumed_sqes(&ring, &mut slots);
                                if let Err(err) = res {
                                    abort_ring_fatal(
                                        engine,
                                        ctl,
                                        ring,
                                        slots,
                                        local_scratch,
                                        registered_owners,
                                        fixed_bounce,
                                        err,
                                    );
                                    return;
                                }
                                ring.push_sqe(sqe)
                                    .expect("io_uring SQ remained full after flush")
                            }
                        };
                        let op_mut = slots[slot_idx].as_mut().expect("slot present");
                        op_mut.submission = OpSubmission::Staged { sq_seq };
                        op_mut.is_fixed = is_fixed;
                        if is_fixed {
                            inflight_fixed += 1;
                        }
                    }
                    Err(err) => {
                        let op = slots[slot_idx].take().expect("slot present");
                        free_slots.push(slot_idx);
                        inflight_count -= 1;
                        complete_failure(
                            engine,
                            ctl,
                            op,
                            err.into(),
                            &mut local_scratch,
                            &mut fixed_bounce_busy,
                            &mut fixed_files,
                        );
                    }
                }
            }
        }

        // 3. Issue `IORING_OP_ASYNC_CANCEL` for any in-flight ops whose `Handle` dropped.
        ctl.take_cancels(&mut cancels);
        if !cancels.is_empty() {
            cancel_set.clear();
            cancel_set.extend(cancels.drain(..));
            for slot_idx in 0..slots.len() {
                let cancel_ud = slots[slot_idx].as_ref().and_then(|op| {
                    (!op.cancelling && cancel_set.contains(&op.taken.id)).then_some(op.user_data)
                });
                let Some(user_data) = cancel_ud else {
                    continue;
                };
                let cancel_sqe = IoUringSqe {
                    opcode: IORING_OP_ASYNC_CANCEL,
                    addr: user_data,
                    user_data: CANCEL_USER_DATA,
                    ..IoUringSqe::default()
                };
                if ring.sq_space() < 2 {
                    let res = ring.submit_and_wait(0);
                    promote_consumed_sqes(&ring, &mut slots);
                    if let Err(err) = res {
                        abort_ring_fatal(
                            engine,
                            ctl,
                            ring,
                            slots,
                            local_scratch,
                            registered_owners,
                            fixed_bounce,
                            err,
                        );
                        return;
                    }
                }
                if ring.push_sqe(cancel_sqe).is_some() {
                    if let Some(op) = slots[slot_idx].as_mut() {
                        op.cancelling = true;
                    }
                }
            }
        }

        // 4. Batch-take ready pieces from `engine.queue()` in priority order.
        batch_taken.clear();
        let mut should_drain_scratch = false;
        {
            let mut queue = engine.queue();
            let room = max_inflight.saturating_sub(inflight_count);
            let sq_budget = ring.sq_space().saturating_sub(2);
            let take_limit = room.min(sq_budget);
            while batch_taken.len() < take_limit {
                let Some(taken) = queue.take() else {
                    break;
                };
                batch_taken.push(taken);
            }
            if batch_taken.is_empty() && inflight_count == 0 {
                if engine.retire_uring(&queue) {
                    drop(queue);
                    drop(ring);
                    drop(registered_owners);
                    if let Some(buf) = fixed_bounce.take().and_then(|a| Arc::try_unwrap(a).ok()) {
                        local_scratch.push(buf);
                    }
                    drain_scratch(&mut local_scratch, engine);
                    return;
                }
                should_drain_scratch = true;
            }
        }
        if should_drain_scratch {
            // Unregister any idle fixed bounce buffer first, then return all
            // retained bounce buffers to `engine.buffers` so `read_buffers()`
            // stays > 0 while readers are open and drops to 0 when the last
            // reader closes.
            if inflight_fixed == 0 && !fixed_bounce_busy && fixed_bounce.is_some() {
                let held = fixed_bounce.take();
                fixed_dirty = true;
                if ring.supports_read_fixed() {
                    sync_registered_buffers(
                        &mut ring,
                        engine,
                        &fixed_bounce,
                        &mut fixed_table,
                        &mut registered_owners,
                        &mut registered_gen,
                        &mut fixed_dirty,
                    );
                }
                if let Some(buf) = held.and_then(|a| Arc::try_unwrap(a).ok()) {
                    local_scratch.push(buf);
                }
            }
            fixed_files.sweep_dead(&mut ring);
            drain_scratch(&mut local_scratch, engine);
        }

        // 5. Prepare & enqueue SQEs for every taken piece in this batch.
        for taken in batch_taken.drain(..) {
            let span = (taken.piece.end - taken.piece.start) as usize;
            let wanted = (taken.piece.end.min(taken.file.size).saturating_sub(taken.piece.start)) as usize;
            let (fd, direct, drop_after) = taken.file.fd_and_mode();

            let slot_idx = free_slots
                .pop()
                .expect("inflight_count < MAX_INFLIGHT guarantees a free slot");
            generation = (generation + 1) & 0x007F_FFFF_FFFF_FFFF;
            if generation == 0 {
                generation = 1;
            }
            let user_data = (generation << 8) | (slot_idx as u64);

            let mode = if taken.file.lands_straight(&taken.piece) {
                match taken.piece.parts.as_slice() {
                    [part] => OpMode::DirectSingle { sink: part.sink },
                    parts => {
                        let (arr, count) = build_iovecs(parts);
                        if count == 1 {
                            // Contiguous parts coalesced to a single span; use
                            // `DirectSingle` so registered buffers hit `READ_FIXED`.
                            let sink = NonNull::new(arr[0].iov_base.cast::<u8>())
                                .expect("non-null coalesced iovec base");
                            OpMode::DirectSingle { sink }
                        } else {
                            OpMode::DirectVectored {
                                iovecs: arr[..count].to_vec().into_boxed_slice(),
                                idx: 0,
                            }
                        }
                    }
                }
            } else if ring.supports_read_fixed() && !fixed_bounce_busy && span <= HUGEPAGE_SIZE {
                if fixed_bounce.is_none() {
                    fixed_bounce = Some(Arc::new(take_scratch(&mut local_scratch, engine, HUGEPAGE_SIZE)));
                    fixed_dirty = true;
                    if inflight_fixed == 0 {
                        sync_registered_buffers(
                            &mut ring,
                            engine,
                            &fixed_bounce,
                            &mut fixed_table,
                            &mut registered_owners,
                            &mut registered_gen,
                            &mut fixed_dirty,
                        );
                    }
                }
                fixed_bounce_busy = true;
                OpMode::FixedBounced(Arc::clone(fixed_bounce.as_ref().expect("initialized above")))
            } else {
                OpMode::Bounced(take_scratch(&mut local_scratch, engine, span))
            };

            let flight = Flight {
                path: taken.file.path.clone(),
                volume: taken.volume.id,
                offset: taken.piece.start,
                bytes: taken.piece.end - taken.piece.start,
                window: match taken.standing {
                    super::Standing::Parked => taken.volume.shape.due,
                    super::Standing::Streamed => taken.volume.shape.stream_due,
                    super::Standing::Ahead => taken.volume.shape.knee,
                },
                since: Instant::now(),
            };
            ctl.insert_flight(slot_idx, flight);

            let fixed_file_slot = if wanted > 0 {
                fixed_files.acquire(&mut ring, &taken.file, fd)
            } else {
                None
            };

            let mut op = InFlightOp {
                user_data,
                taken,
                fd,
                fixed_file_slot,
                span,
                wanted,
                done: 0,
                direct,
                drop_after,
                cancelling: false,
                is_fixed: false,
                submission: OpSubmission::Idle,
                mode,
            };

            if op.wanted == 0 {
                free_slots.push(slot_idx);
                finish_read(engine, ctl, op, &mut local_scratch, &mut fixed_bounce_busy, &mut fixed_files);
                continue;
            }

            match op.build_sqe(&fixed_table) {
                Ok((sqe, is_fixed)) => {
                    let sq_seq = ring.push_sqe(sqe).expect("sq_budget guaranteed SQ space");
                    op.submission = OpSubmission::Staged { sq_seq };
                    op.is_fixed = is_fixed;
                    if is_fixed {
                        inflight_fixed += 1;
                    }
                    slots[slot_idx] = Some(op);
                    inflight_count += 1;
                }
                Err(err) => {
                    free_slots.push(slot_idx);
                    complete_failure(
                        engine,
                        ctl,
                        op,
                        err.into(),
                        &mut local_scratch,
                        &mut fixed_bounce_busy,
                        &mut fixed_files,
                    );
                }
            }
        }

        // 6. Arm `eventfd` poll before sleeping so producer wakeups interrupt `io_uring_enter`.
        if !poll_armed && ring.sq_space() >= 1 {
            let poll_sqe = IoUringSqe {
                opcode: IORING_OP_POLL_ADD,
                fd: ctl.eventfd.as_raw_fd(),
                op_flags: libc::POLLIN as u32,
                user_data: WAKE_USER_DATA,
                ..IoUringSqe::default()
            };
            if ring.push_sqe(poll_sqe).is_some() {
                poll_armed = true;
            }
        }

        // 7. Single `io_uring_enter`: submit the entire batch and wait for >= 1 CQE
        //    (unless CQEs are already sitting in the CQ ring).
        let min_complete = u32::from(ring.cq_ready() == 0);
        if min_complete > 0 || ring.has_pending_sqes() {
            let res = ring.submit_and_wait(min_complete);
            promote_consumed_sqes(&ring, &mut slots);
            if let Err(err) = res {
                abort_ring_fatal(
                    engine,
                    ctl,
                    ring,
                    slots,
                    local_scratch,
                    registered_owners,
                    fixed_bounce,
                    err,
                );
                return;
            }
        }
    }
}

fn finish_read(
    engine: &Engine,
    ctl: &UringCtl,
    op: InFlightOp,
    local_scratch: &mut Vec<Buffer>,
    fixed_bounce_busy: &mut bool,
    fixed_files: &mut FixedFileTable,
) {
    if op.drop_after {
        if let Err(err) = op.taken.file.drop_cached_pages(op.taken.piece.start, op.taken.piece.end) {
            complete_failure(engine, ctl, op, err, local_scratch, fixed_bounce_busy, fixed_files);
            return;
        }
    }
    complete_success(engine, ctl, op, local_scratch, fixed_bounce_busy, fixed_files);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn io_uring_batched_raw_read_and_cancel() {
        if IoUring::probe().is_err() {
            return;
        }
        let path = std::env::temp_dir().join(format!("seismic-uring-raw-{}.bin", std::process::id()));
        let mut payload = vec![0u8; 64 * 1024];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xff) as u8;
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();
        let mut ring = IoUring::new(32).unwrap();

        // Submit 8 batched 4 KiB reads in a single `io_uring_enter` syscall.
        let mut bufs: Vec<Buffer> = (0..8).map(|_| Buffer::new(4096)).collect();
        for (i, buf) in bufs.iter_mut().enumerate() {
            let sqe = IoUringSqe {
                opcode: IORING_OP_READ,
                fd: file.as_raw_fd(),
                off: (i * 4096) as u64,
                addr: buf.bytes_mut().as_mut_ptr() as u64,
                len: 4096,
                user_data: (i as u64) + 100,
                ..IoUringSqe::default()
            };
            assert!(ring.push_sqe(sqe).is_some());
        }

        let mut completed = 0usize;
        let mut cqes = Vec::new();
        while completed < 8 {
            ring.submit_and_wait(1).unwrap();
            ring.drain_cqes(&mut cqes);
            for cqe in &cqes {
                assert_eq!(cqe.res, 4096, "unexpected CQE res for user_data {}", cqe.user_data);
                completed += 1;
            }
        }
        for (i, buf) in bufs.iter().enumerate() {
            // SAFETY: all 8 reads completed above.
            let got = unsafe { buf.bytes() };
            assert_eq!(got, &payload[i * 4096..(i + 1) * 4096]);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn io_uring_sq_consumed_separates_staged_from_inflight_and_wait_for_cqe_preserves_staged() {
        if IoUring::probe().is_err() {
            return;
        }
        let path = std::env::temp_dir().join(format!(
            "seismic-uring-quiesce-{}.bin",
            std::process::id()
        ));
        let payload = vec![0x5Au8; 8192];
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();
        let mut ring = IoUring::new(32).unwrap();

        // 1. Submit read #1 to the kernel (becomes InFlight).
        let mut buf1 = Buffer::new(4096);
        let sqe1 = IoUringSqe {
            opcode: IORING_OP_READ,
            fd: file.as_raw_fd(),
            off: 0,
            addr: buf1.bytes_mut().as_mut_ptr() as u64,
            len: 4096,
            user_data: 1001,
            ..IoUringSqe::default()
        };
        let seq1 = ring.push_sqe(sqe1).expect("sq space for read 1");
        assert!(!ring.sq_consumed(seq1), "staged SQE must not appear consumed before enter");
        ring.submit_and_wait(0).unwrap();
        assert!(ring.sq_consumed(seq1), "submitted SQE must be observed consumed after enter");

        // 2. Stage read #2 WITHOUT submitting it (remains Staged / never-submitted).
        let mut buf2 = Buffer::new(4096);
        buf2.bytes_mut().fill(0xA5);
        let sqe2 = IoUringSqe {
            opcode: IORING_OP_READ,
            fd: file.as_raw_fd(),
            off: 4096,
            addr: buf2.bytes_mut().as_mut_ptr() as u64,
            len: 4096,
            user_data: 1002,
            ..IoUringSqe::default()
        };
        let seq2 = ring.push_sqe(sqe2).expect("sq space for read 2");
        assert!(!ring.sq_consumed(seq2), "never-submitted SQE must remain unconsumed");
        assert!(ring.has_pending_sqes());

        // 3. Drain in-flight read #1 via `wait_for_cqe()` (`to_submit = 0`):
        //    must retire read #1 without submitting or touching staged read #2.
        let mut cqes = Vec::new();
        loop {
            ring.drain_cqes(&mut cqes);
            if !cqes.is_empty() {
                break;
            }
            ring.wait_for_cqe().unwrap();
        }
        assert_eq!(cqes.len(), 1);
        assert_eq!(cqes[0].user_data, 1001);
        assert_eq!(cqes[0].res, 4096);
        assert!(
            !ring.sq_consumed(seq2),
            "wait_for_cqe(to_submit=0) must never submit staged SQEs"
        );
        // SAFETY: read #1 completed and read #2 was never submitted.
        unsafe {
            assert_eq!(buf1.bytes(), &payload[..4096]);
            assert!(buf2.bytes().iter().all(|&b| b == 0xA5));
        }

        // 4. Drop ring before cleanup.
        drop(ring);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn io_uring_register_hugepage_buffers_and_read_fixed() {
        if IoUring::probe().is_err() {
            return;
        }
        let path = std::env::temp_dir().join(format!(
            "seismic-uring-read-fixed-{}.bin",
            std::process::id()
        ));
        let mut payload = vec![0u8; 64 * 1024];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 53 + 11) & 0xff) as u8;
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();
        let mut ring = IoUring::new(32).unwrap();
        if !ring.supports_read_fixed() {
            let _ = std::fs::remove_file(&path);
            return;
        }

        let buf = Buffer::new_hugepage(HUGEPAGE_SIZE);
        assert!(buf.is_hugepage_aligned());
        let (base, len) = buf.region();
        let iovecs = [libc::iovec {
            iov_base: base.as_ptr().cast::<libc::c_void>(),
            iov_len: len,
        }];
        if ring.register_buffers(&iovecs).is_err() {
            // Skip if RLIMIT_MEMLOCK prevents buffer registration in this environment.
            let _ = std::fs::remove_file(&path);
            return;
        }

        let table = FixedBufferTable::from_regions(&[(base, len)]);
        // Issue two interior READ_FIXED slices into the single registered 2 MiB hugepage.
        for i in 0..2usize {
            // SAFETY: offsets 0 and 32 KiB lie strictly within the 2 MiB buffer.
            let dst = unsafe { NonNull::new_unchecked(base.as_ptr().add(i * 32 * 1024)) };
            let ReadDispatch::Fixed(slice) = table.dispatch(dst, 32 * 1024) else {
                panic!("registered hugepage slice must dispatch via READ_FIXED");
            };
            let sqe = IoUringSqe {
                opcode: IORING_OP_READ_FIXED,
                fd: file.as_raw_fd(),
                off: (i * 32 * 1024) as u64,
                addr: slice.addr,
                len: slice.len,
                buf_index: slice.buf_index,
                user_data: 2000 + i as u64,
                ..IoUringSqe::default()
            };
            assert!(ring.push_sqe(sqe).is_some());
        }

        let mut completed = 0usize;
        let mut cqes = Vec::new();
        while completed < 2 {
            ring.submit_and_wait(1).unwrap();
            ring.drain_cqes(&mut cqes);
            for cqe in &cqes {
                assert_eq!(cqe.res, 32 * 1024);
                completed += 1;
            }
        }
        // SAFETY: both READ_FIXED ops completed above.
        assert_eq!(&unsafe { buf.bytes() }[..64 * 1024], &payload[..]);

        ring.unregister_buffers().unwrap();
        drop(ring);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn io_uring_pending_ring_handoff_single_issuer_defer_taskrun_and_fixed_files() {
        if IoUring::probe().is_err() {
            return;
        }
        let path = std::env::temp_dir().join(format!(
            "seismic-uring-fixed-file-{}.bin",
            std::process::id()
        ));
        let mut payload = vec![0u8; 32 * 1024];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 41 + 19) & 0xff) as u8;
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.sync_all().unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();
        // Create `PendingRing` on this thread and hand it off to a worker thread,
        // exercising `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_R_DISABLED`
        // + `IORING_REGISTER_ENABLE_RINGS` + `IORING_REGISTER_FILES` + `IOSQE_FIXED_FILE`.
        let pending = IoUring::new_pending(32).unwrap();
        let expected = payload.clone();
        let handle = std::thread::spawn(move || {
            let mut ring = pending.enable().expect("enable pending ring on worker thread");
            // `SINGLE_ISSUER` and `DEFER_TASKRUN` are always enabled or disabled together.
            assert_eq!(ring.has_single_issuer(), ring.has_defer_taskrun());

            ring.register_files_sparse(8).expect("register sparse fixed-file table");
            ring.update_registered_file(0, file.as_raw_fd())
                .expect("update fixed-file slot 0");

            let mut buf = Buffer::new(32 * 1024);
            let sqe = IoUringSqe {
                opcode: IORING_OP_READ,
                flags: IOSQE_FIXED_FILE,
                fd: 0, // fixed-file slot 0, not raw fd
                off: 0,
                addr: buf.bytes_mut().as_mut_ptr() as u64,
                len: 32 * 1024,
                user_data: 3001,
                ..IoUringSqe::default()
            };
            assert!(ring.push_sqe(sqe).is_some());
            ring.submit_and_wait(1).expect("submit fixed-file read");

            let mut cqes = Vec::new();
            ring.drain_cqes(&mut cqes);
            assert_eq!(cqes.len(), 1);
            assert_eq!(cqes[0].user_data, 3001);
            assert_eq!(cqes[0].res, 32 * 1024);
            // SAFETY: fixed-file read completed above.
            assert_eq!(unsafe { buf.bytes() }, expected.as_slice());

            ring.update_registered_file(0, -1).expect("clear fixed-file slot 0");
            ring.unregister_files().expect("unregister fixed files");
        });
        handle.join().expect("worker thread panicked");
        let _ = std::fs::remove_file(&path);
    }
}
