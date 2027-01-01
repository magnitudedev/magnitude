use super::file::Through;
use crate::Volume;
#[cfg(doc)]
use super::Reader;
use crate::Error;
use std::fs::File;
use std::io;
use std::path::Path;

/// The pages wholly within `length` bytes at `offset` of the file at `path`
/// that the file cache holds, and all those pages (`mincore` of a read-only
/// mapping of them, which faults none in). A page the range shares with the
/// bytes beside it is not the range's alone, so it is not counted.
#[cfg(unix)]
pub fn cached_pages(path: &Path, offset: u64, length: u64) -> Result<(u64, u64), Error> {
    use std::os::fd::AsRawFd;
    let file = File::open(path)?;
    // SAFETY: `sysconf` reads a constant of the system.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .map_err(|_| std::io::Error::last_os_error())?;
    let outside = || Error::Invalid("the range exceeds the host file domain".into());
    let end = offset.checked_add(length).ok_or_else(outside)? / page * page;
    let start = offset.checked_next_multiple_of(page).ok_or_else(outside)?;
    if end <= start {
        return Ok((0, 0));
    }
    let span = usize::try_from(end - start)
        .map_err(|_| Error::Invalid("the range exceeds the host address range".into()))?;
    let first = libc::off_t::try_from(start).map_err(|_| outside())?;
    let mut pages = vec![0; span.div_ceil(page as usize)];
    // SAFETY: a read-only shared mapping of an open file, unmapped before
    // returning; `pages` holds one entry per page of it.
    unsafe {
        let mapped = libc::mmap(
            std::ptr::null_mut(),
            span,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            first,
        );
        if mapped == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().into());
        }
        let read = libc::mincore(mapped, span, pages.as_mut_ptr());
        let error = std::io::Error::last_os_error();
        libc::munmap(mapped, span);
        if read != 0 {
            return Err(error.into());
        }
    }
    let cached = pages.iter().filter(|state| **state & 1 == 1).count();
    Ok((cached as u64, pages.len() as u64))
}

/// [`Reader::evict_cached`] of the `size` bytes of `file`.
pub(crate) fn evict(file: &File, size: u64) -> Result<(), Error> {
    Ok(drop_pages(file, 0, size)?)
}

/// [`cached_pages`] where the platform has no `mincore`.
#[cfg(not(unix))]
pub fn cached_pages(_path: &Path, _offset: u64, _length: u64) -> Result<(u64, u64), Error> {
    Err(Error::Invalid(
        "the file cache's pages are read only on unix".into(),
    ))
}

/// The processor seconds the calling thread has run.
#[cfg(unix)]
pub(crate) fn thread_cpu_seconds() -> Result<f64, Error> {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the clock writes the one `timespec` it is given.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) } != 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(time.tv_sec as f64 + time.tv_nsec as f64 * 1e-9)
}

#[cfg(windows)]
pub(crate) fn thread_cpu_seconds() -> Result<f64, Error> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let (mut creation, mut exit, mut kernel, mut user) = (
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
    );
    // SAFETY: the calling thread's pseudo-handle, and four `FILETIME`s
    // (each 100 ns ticks) the call writes.
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut creation, &mut exit, &mut kernel, &mut user) } == 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok((filetime_ticks(kernel) + filetime_ticks(user)) as f64 * 1e-7)
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn thread_cpu_seconds() -> Result<f64, Error> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}

/// The processor seconds every thread of the process has run.
#[cfg(unix)]
pub(crate) fn process_cpu_seconds() -> Result<f64, Error> {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the clock writes the one `timespec` it is given.
    if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) } != 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(time.tv_sec as f64 + time.tv_nsec as f64 * 1e-9)
}

#[cfg(windows)]
pub(crate) fn process_cpu_seconds() -> Result<f64, Error> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let (mut creation, mut exit, mut kernel, mut user) = (
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
    );
    // SAFETY: the process's pseudo-handle, and four `FILETIME`s (each
    // 100 ns ticks) the call writes.
    if unsafe { GetProcessTimes(GetCurrentProcess(), &mut creation, &mut exit, &mut kernel, &mut user) } == 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok((filetime_ticks(kernel) + filetime_ticks(user)) as f64 * 1e-7)
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn process_cpu_seconds() -> Result<f64, Error> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}

#[cfg(windows)]
fn filetime_ticks(time: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    u64::from(time.dwLowDateTime) | (u64::from(time.dwHighDateTime) << 32)
}

/// The volume `file` lies on.
#[cfg(unix)]
pub(crate) fn volume_key(file: &File) -> Result<Volume, Error> {
    use std::os::unix::fs::MetadataExt;
    Ok(Volume(file.metadata()?.dev()))
}

#[cfg(windows)]
pub(crate) fn volume_key(file: &File) -> Result<Volume, Error> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle};
    // SAFETY: `BY_HANDLE_FILE_INFORMATION` is a plain C struct of integers.
    let mut information: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a handle `file` owns, and a structure of the layout the call
    // writes.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut information) } == 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(Volume(u64::from(information.dwVolumeSerialNumber)))
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn volume_key(_file: &File) -> Result<Volume, Error> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}

/// A file handle configured for concurrent positional reads.
///
/// On Unix, wraps a standard [`File`] read via lock-free `pread` / `preadv`.
/// On Windows, wraps an [`std::os::windows::io::OwnedHandle`] opened exclusively
/// with `FILE_FLAG_OVERLAPPED` (omitting `FO_SYNCHRONOUS_IO`), so concurrent
/// reads from worker threads never serialize on `FileObject->Lock` in the NT
/// kernel, and synchronous `std::io::Read` / `FileExt::seek_read` calls are
/// unrepresentable by construction.
#[cfg(unix)]
#[derive(Debug)]
pub(crate) struct IoFile(File);

#[cfg(unix)]
impl IoFile {
    pub(crate) fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        use std::os::unix::fs::FileExt;
        self.0.read_at(buf, offset)
    }

    pub(crate) fn as_raw_fd(&self) -> std::os::fd::RawFd {
        use std::os::fd::AsRawFd;
        self.0.as_raw_fd()
    }

    pub(crate) fn reopen_cached(&self) -> io::Result<Self> {
        reopen(&self.0, false)
    }

    pub(crate) fn drop_pages(&self, start: u64, end: u64) -> io::Result<()> {
        drop_pages(&self.0, start, end)
    }

    pub(crate) fn evict(&self, size: u64) -> Result<(), Error> {
        evict(&self.0, size)
    }
}

#[cfg(windows)]
#[derive(Debug)]
pub(crate) struct IoFile(std::os::windows::io::OwnedHandle);

/// Maximum bytes requested in a single Windows overlapped `ReadFile` call:
/// 1 GiB fits comfortably in `u32`/`i32` and is a multiple of [`super::ALIGNMENT`],
/// preventing `FILE_FLAG_NO_BUFFERING` `ERROR_INVALID_PARAMETER` from clamping
/// a large slice to unaligned `u32::MAX`.
#[cfg(windows)]
const MAX_OVERLAPPED_READ: usize = 1 << 30;

#[cfg(windows)]
const _: () = {
    assert!(MAX_OVERLAPPED_READ > 0);
    assert!(MAX_OVERLAPPED_READ <= u32::MAX as usize);
    assert!(MAX_OVERLAPPED_READ.is_multiple_of(super::ALIGNMENT as usize));
};

#[cfg(windows)]
struct ThreadEvent(std::cell::Cell<windows_sys::Win32::Foundation::HANDLE>);

#[cfg(windows)]
impl ThreadEvent {
    const fn new() -> Self {
        Self(std::cell::Cell::new(std::ptr::null_mut()))
    }

    fn get(&self) -> io::Result<windows_sys::Win32::Foundation::HANDLE> {
        let handle = self.0.get();
        if !handle.is_null() {
            return Ok(handle);
        }
        // SAFETY: manual-reset (`bManualReset = 1`), initially nonsignaled,
        // unnamed event. `ReadFile` resets `OVERLAPPED.hEvent` internally
        // before beginning each I/O operation.
        let created = unsafe {
            windows_sys::Win32::System::Threading::CreateEventW(
                std::ptr::null(),
                1,
                0,
                std::ptr::null(),
            )
        };
        if created.is_null() {
            return Err(io::Error::last_os_error());
        }
        self.0.set(created);
        Ok(created)
    }
}

#[cfg(windows)]
impl Drop for ThreadEvent {
    fn drop(&mut self) {
        let handle = self.0.get();
        if !handle.is_null() {
            // SAFETY: `handle` was created by `CreateEventW` and is owned
            // solely by this thread-local slot.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
        }
    }
}

#[cfg(windows)]
thread_local! {
    static IO_EVENT: ThreadEvent = const { ThreadEvent::new() };
}

#[cfg(windows)]
fn with_io_event<T>(
    run: impl FnOnce(windows_sys::Win32::Foundation::HANDLE) -> io::Result<T>,
) -> io::Result<T> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    match IO_EVENT.try_with(ThreadEvent::get) {
        Ok(Ok(event)) => run(event),
        Ok(Err(error)) => Err(error),
        Err(_) => {
            // Fallback if invoked during thread-local destruction.
            // SAFETY: creates a manual-reset, nonsignaled, unnamed event.
            let created = unsafe {
                windows_sys::Win32::System::Threading::CreateEventW(
                    std::ptr::null(),
                    1,
                    0,
                    std::ptr::null(),
                )
            };
            if created.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `created` is a valid non-null handle owned exclusively here.
            let owned = unsafe { OwnedHandle::from_raw_handle(created) };
            run(owned.as_raw_handle())
        }
    }
}

#[cfg(windows)]
impl IoFile {
    pub(crate) fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::{
            GetLastError, ERROR_BROKEN_PIPE, ERROR_HANDLE_EOF, ERROR_IO_INCOMPLETE,
            ERROR_IO_PENDING,
        };
        use windows_sys::Win32::Storage::FileSystem::ReadFile;
        use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};

        if buf.is_empty() {
            return Ok(0);
        }
        let len = buf.len().min(MAX_OVERLAPPED_READ) as u32;
        let handle = self.0.as_raw_handle();

        with_io_event(|event| {
            // SAFETY: `OVERLAPPED` is a plain C struct; zero-initialization sets
            // `Internal`, `InternalHigh`, and offset fields to zero.
            let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
            overlapped.Anonymous.Anonymous.Offset = offset as u32;
            overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
            overlapped.hEvent = event;

            // SAFETY: `handle` is an open `FILE_FLAG_OVERLAPPED` handle owned by
            // `self`; `buf` is valid for `len` writable bytes and remains alive
            // until `GetOverlappedResult(..., 1)` confirms IRP completion;
            // `overlapped` remains pinned on this stack frame until completion.
            // Passing NULL for `lpNumberOfBytesRead` follows MSDN's requirement
            // for overlapped `ReadFile` calls.
            let ok = unsafe {
                ReadFile(
                    handle,
                    buf.as_mut_ptr(),
                    len,
                    std::ptr::null_mut(),
                    &mut overlapped,
                )
            };
            if ok == 0 {
                // SAFETY: `GetLastError` reads thread-local Win32 error state.
                match unsafe { GetLastError() } {
                    ERROR_IO_PENDING => {}
                    ERROR_HANDLE_EOF | ERROR_BROKEN_PIPE => return Ok(0),
                    code => return Err(io::Error::from_raw_os_error(code as i32)),
                }
            }

            let mut transferred = 0u32;
            // SAFETY: `handle` is alive (`&self`), `overlapped` is the struct
            // passed to `ReadFile` above, and `bWait = 1` blocks non-alertably
            // on `overlapped.hEvent` when pending (and reads `InternalHigh` in
            // userspace without waiting when `ReadFile` completed synchronously).
            let completed = unsafe { GetOverlappedResult(handle, &overlapped, &mut transferred, 1) };
            if completed == 0 {
                // SAFETY: `GetLastError` reads thread-local Win32 error state.
                let code = unsafe { GetLastError() };
                if code == ERROR_IO_INCOMPLETE {
                    // Unreachable with `bWait = 1` on a valid manual-reset event;
                    // abort rather than unwinding while the kernel could still
                    // reference stack-allocated `overlapped` or `buf`.
                    std::process::abort();
                }
                return match code {
                    ERROR_HANDLE_EOF | ERROR_BROKEN_PIPE => Ok(0),
                    code => Err(io::Error::from_raw_os_error(code as i32)),
                };
            }
            Ok(transferred as usize)
        })
    }

    pub(crate) fn reopen_cached(&self) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        reopen_handle(self.0.as_raw_handle(), false)
    }

    pub(crate) fn drop_pages(&self, _start: u64, _end: u64) -> io::Result<()> {
        Ok(())
    }

    pub(crate) fn evict(&self, _size: u64) -> Result<(), Error> {
        Ok(())
    }
}

#[cfg(not(any(unix, windows)))]
#[derive(Debug)]
pub(crate) struct IoFile(File);

#[cfg(not(any(unix, windows)))]
impl IoFile {
    pub(crate) fn read_at(&self, _buf: &mut [u8], _offset: u64) -> io::Result<usize> {
        Err(io::ErrorKind::Unsupported.into())
    }

    pub(crate) fn reopen_cached(&self) -> io::Result<Self> {
        Ok(Self(self.0.try_clone()?))
    }

    pub(crate) fn drop_pages(&self, _start: u64, _end: u64) -> io::Result<()> {
        Ok(())
    }

    pub(crate) fn evict(&self, _size: u64) -> Result<(), Error> {
        Ok(())
    }
}

/// How a cached reader reads `file`, a source's open file: sharing `file`'s
/// descriptor on Unix (lock-free `pread`), or reopening it with
/// `FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED` on Windows so concurrent
/// reads never serialize on `OpenFile`'s synchronous `FILE_OBJECT`.
#[cfg(windows)]
pub(crate) fn cached(file: &File) -> Result<Through, Error> {
    Ok(Through::Cache(reopen(file, false)?))
}

#[cfg(not(windows))]
pub(crate) fn cached(file: &File) -> Result<Through, Error> {
    Ok(Through::Cache(IoFile(file.try_clone()?)))
}

#[cfg(target_os = "linux")]
const ZFS_SUPER_MAGIC: u64 = 0x2fc1_2fc1;

/// True when `/sys/module/zfs/version` names OpenZFS `< 2.3`, which accepts
/// `open(..., O_DIRECT)` without `EINVAL` while still routing reads through
/// ZFS ARC.
#[cfg(any(target_os = "linux", test))]
fn openzfs_ignores_direct_io(version: &str) -> bool {
    let mut parts = version.trim().split('.');
    let Some(major) = parts.next().and_then(|part| part.parse::<u32>().ok()) else {
        return false;
    };
    let Some(minor_part) = parts.next() else {
        return false;
    };
    let digits_len = minor_part
        .bytes()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    let Some(minor) = (digits_len > 0)
        .then(|| minor_part[..digits_len].parse::<u32>().ok())
        .flatten()
    else {
        return false;
    };
    (major, minor) < (2, 3)
}

#[cfg(target_os = "linux")]
fn warn_if_openzfs_ignores_direct_io(file: &File, path: &Path) {
    use std::os::fd::AsRawFd;
    use std::sync::Once;
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `file` is an open descriptor and `stat` is a valid out-pointer.
    if unsafe { libc::fstatfs(file.as_raw_fd(), &mut stat) } != 0 {
        return;
    }
    if stat.f_type as u64 != ZFS_SUPER_MAGIC {
        return;
    }
    let Ok(version) = std::fs::read_to_string("/sys/module/zfs/version") else {
        return;
    };
    let version = version.trim();
    if !openzfs_ignores_direct_io(version) {
        return;
    }
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        tracing::warn!(
            path = %path.display(),
            zfs_version = version,
            "model file resides on ZFS with OpenZFS {version}, which ignores O_DIRECT and caches reads in ZFS ARC; \
             consider `zfs set primarycache=metadata` on the models dataset, capping `zfs_arc_max`, \
             or upgrading to OpenZFS >= 2.3"
        );
    });
}

/// How an uncached reader reads `file`, a source's open file: that file
/// opened again for reads without the cache, or, where its filesystem
/// refuses direct I/O (tmpfs, some overlays), through the cache with page
/// eviction.
#[cfg(target_os = "linux")]
pub(crate) fn uncached(file: &File, path: &Path) -> Result<Through, Error> {
    match reopen(file, true) {
        Ok(direct) => {
            warn_if_openzfs_ignores_direct_io(file, path);
            Ok(Through::direct(direct))
        }
        Err(error) if refuses_direct(&error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "direct I/O refused on open; falling back to cached reads with page eviction"
            );
            Ok(Through::Dropped(IoFile(file.try_clone()?)))
        }
        Err(error) => Err(error.into()),
    }
}

/// On Windows, both the direct path and the cached fallback open a fresh
/// `FILE_FLAG_OVERLAPPED` handle via `ReOpenFile` so concurrent threads never
/// serialize on `OpenFile`'s synchronous `FILE_OBJECT`.
#[cfg(windows)]
pub(crate) fn uncached(file: &File, path: &Path) -> Result<Through, Error> {
    match reopen(file, true) {
        Ok(direct) => Ok(Through::direct(direct)),
        Err(error) if refuses_direct(&error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "direct I/O refused on open; falling back to cached reads with page eviction"
            );
            Ok(Through::Dropped(reopen(file, false)?))
        }
        Err(error) => Err(error.into()),
    }
}

/// macOS opens the file again by its identity or its name (`reopen`); one
/// neither names any more (replaced or removed under its source) is read
/// through the cache, each read's pages dropped.
#[cfg(target_os = "macos")]
pub(crate) fn uncached(file: &File, path: &Path) -> Result<Through, Error> {
    match reopen(file, true) {
        Ok(direct) => Ok(Through::direct(direct)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "could not reopen file for direct I/O; falling back to cached reads with page eviction"
            );
            Ok(Through::Dropped(IoFile(file.try_clone()?)))
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub(crate) fn uncached(file: &File, path: &Path) -> Result<Through, Error> {
    tracing::warn!(
        path = %path.display(),
        "direct I/O unsupported on this platform; falling back to cached reads with page eviction"
    );
    Ok(Through::Dropped(IoFile(file.try_clone()?)))
}

/// Advise the kernel against read-ahead on `file` so cached reads never pull
/// unrequested neighbour pages into the page cache. Best-effort: sandbox
/// kernels or seccomp profiles refusing `posix_fadvise` keep the kernel's
/// default read-ahead and log once.
#[cfg(target_os = "linux")]
fn advise_random(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    static LOGGED: std::sync::Once = std::sync::Once::new();
    apply_advise_random(
        || {
            // SAFETY: advice on the whole of a descriptor the caller owns.
            let advised = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
            if advised == 0 {
                Ok(())
            } else {
                Err(io::Error::from_raw_os_error(advised))
            }
        },
        |error| {
            LOGGED.call_once(|| {
                tracing::warn!(
                    error = %error,
                    "POSIX_FADV_RANDOM unavailable; keeping default file read-ahead"
                );
            });
        },
    )
}

#[cfg(target_os = "linux")]
fn apply_advise_random(
    advise: impl FnOnce() -> io::Result<()>,
    on_refused: impl FnOnce(&io::Error),
) -> io::Result<()> {
    match advise() {
        Ok(()) => Ok(()),
        Err(error) if crate::waited::kernel_tuning_refused(&error) => {
            on_refused(&error);
            Ok(())
        }
        Err(error) => Err(error),
    }
}

/// Disable read-ahead on `file` so cached reads never pull unrequested
/// neighbour pages into the unified buffer cache.
#[cfg(target_os = "macos")]
fn advise_random(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: a flag on a descriptor the caller owns; F_RDAHEAD takes an int.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Enable `F_NOCACHE` on `file` so reads and writes bypass XNU's Unified Buffer
/// Cache (`external_page_count`).
#[cfg(target_os = "macos")]
fn set_nocache(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: a flag on a descriptor the caller owns; F_NOCACHE takes an int.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Whether bulk sequential streams on this platform rely on explicit post-I/O
/// cache eviction ([`release_file_cache`]) rather than an unaligned open-time
/// bypass ([`bypass_file_cache`]).
pub const STREAM_CACHE_NEEDS_RELEASE: bool = cfg!(target_os = "linux");

/// Configure an open file descriptor to bypass the OS file cache for bulk
/// sequential streaming (such as model downloads, copies, and full-file
/// integrity verification) where the OS supports unaligned cache bypass.
///
/// - macOS: sets `F_NOCACHE` and disables speculative read-ahead
///   (`F_RDAHEAD = 0`) so multi-GiB transfers never flood XNU's Unified Buffer
///   Cache (`external_page_count`).
/// - Other platforms: no-op (direct I/O requires strict block alignment; Linux
///   drops completed ranges via [`release_file_cache`]).
#[cfg(target_os = "macos")]
pub fn bypass_file_cache(file: &File) -> io::Result<()> {
    let nocache = set_nocache(file);
    let rdahead = advise_random(file);
    nocache.and(rdahead)
}

#[cfg(not(target_os = "macos"))]
pub fn bypass_file_cache(_file: &File) -> io::Result<()> {
    Ok(())
}

/// The file `file` has open, opened again (a new open file, whose flags are
/// its own): past the cache where `direct`, through it (advised random access)
/// where not. It is never what `file`'s path names now, which may be another
/// file.
#[cfg(target_os = "linux")]
pub(crate) fn reopen(file: &File, direct: bool) -> io::Result<IoFile> {
    use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
    // `/proc/self/fd/N` opens the file descriptor N has open.
    let reopened = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(if direct { libc::O_DIRECT } else { 0 })
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
    if !direct {
        advise_random(&reopened)?;
    }
    Ok(IoFile(reopened))
}

/// macOS opens no file by its descriptor, but by its identity: the
/// volume file system's path of its device and inode (`/.vol/<dev>/<ino>`),
/// whatever its path names now. A file system without that path (one not
/// APFS or HFS+) opens the descriptor's path (`F_GETPATH`) instead, refused
/// unless it is still the same file.
#[cfg(target_os = "macos")]
pub(crate) fn reopen(file: &File, direct: bool) -> io::Result<IoFile> {
    use std::os::{
        fd::AsRawFd,
        unix::{ffi::OsStrExt, fs::MetadataExt},
    };
    let open = file.metadata()?;
    let reopened = match File::open(format!("/.vol/{}/{}", open.dev(), open.ino())) {
        Ok(reopened) => reopened,
        Err(_) => {
            let mut path = [0 as libc::c_char; libc::PATH_MAX as usize];
            // SAFETY: `F_GETPATH` writes at most `PATH_MAX` bytes, the path
            // and its terminating NUL, into `path`.
            if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETPATH, path.as_mut_ptr()) } == -1 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `F_GETPATH` succeeded, so `path` holds a NUL-terminated
            // string.
            let path = unsafe { std::ffi::CStr::from_ptr(path.as_ptr()) };
            File::open(std::ffi::OsStr::from_bytes(path.to_bytes()))?
        }
    };
    let named = reopened.metadata()?;
    if (open.dev(), open.ino()) != (named.dev(), named.ino()) {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "the open file's path names another file",
        ));
    }
    if direct {
        set_nocache(&reopened)?;
    }
    // Disable read-ahead unconditionally so any residual XNU UBC/cluster
    // path on an `F_NOCACHE` descriptor never triggers sequential read-ahead.
    advise_random(&reopened)?;
    Ok(IoFile(reopened))
}

#[cfg(windows)]
pub(crate) fn reopen(file: &File, direct: bool) -> io::Result<IoFile> {
    use std::os::windows::io::AsRawHandle;
    reopen_handle(file.as_raw_handle(), direct)
}

#[cfg(windows)]
fn reopen_handle(
    original: windows_sys::Win32::Foundation::HANDLE,
    direct: bool,
) -> io::Result<IoFile> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        ReOpenFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_FLAG_RANDOM_ACCESS,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    const SHARE_ALL: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    let flags = FILE_FLAG_OVERLAPPED
        | if direct {
            FILE_FLAG_NO_BUFFERING
        } else {
            FILE_FLAG_RANDOM_ACCESS
        };
    // SAFETY: a reopen of a handle owned by the caller; `ReOpenFile` creates a
    // distinct kernel `FILE_OBJECT` without `FO_SYNCHRONOUS_IO` owned solely by
    // the returned `IoFile`.
    let handle = unsafe { ReOpenFile(original, GENERIC_READ, SHARE_ALL, flags) };
    if handle == INVALID_HANDLE_VALUE || handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `handle` is a valid, non-null handle nothing else owns.
    Ok(IoFile(unsafe { OwnedHandle::from_raw_handle(handle) }))
}

/// No direct I/O here: every reader's file already reads through the
/// cache, so a direct reopen is refused and any other shares `file`.
#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub(crate) fn reopen(file: &File, direct: bool) -> io::Result<IoFile> {
    if direct {
        return Err(io::ErrorKind::Unsupported.into());
    }
    Ok(IoFile(file.try_clone()?))
}

/// The file opened for reads through the cache, advised random access: the
/// cache reads ahead of no range. Every cached read of a model file opens it
/// so (a [`Reader`] and an [`crate::OpenFile`]): read-ahead past a
/// resident weight filled the cache with the expert stacks beside it, 5716
/// pages of a streamed load on a GB10.
#[cfg(target_os = "linux")]
pub(super) fn open_cached(path: &Path) -> io::Result<File> {
    let file = File::open(path)?;
    advise_random(&file)?;
    Ok(file)
}

/// [`open_cached`] on macOS: read-ahead off (`F_RDAHEAD` 0), which otherwise
/// fills the cache past a staged resident weight with the expert stacks
/// beside it, 1275 pages of an LFM2.5 8B load on an M4 Pro.
#[cfg(target_os = "macos")]
pub(super) fn open_cached(path: &Path) -> io::Result<File> {
    let file = File::open(path)?;
    advise_random(&file)?;
    Ok(file)
}

/// [`open_cached`] on Windows: opened for random access
/// (`FILE_FLAG_RANDOM_ACCESS`), so the cache manager reads ahead of no range.
#[cfg(windows)]
pub(super) fn open_cached(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_RANDOM_ACCESS;
    std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_RANDOM_ACCESS).open(path)
}

/// [`open_cached`] where no read-ahead control is known: the platform's own.
#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub(super) fn open_cached(path: &Path) -> io::Result<File> {
    File::open(path)
}

/// Whether `error` is a filesystem's refusal of direct I/O, rather than a
/// failure of the storage.
#[cfg(target_os = "linux")]
pub(crate) fn refuses_direct(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(libc::EINVAL | libc::EOPNOTSUPP))
}

#[cfg(windows)]
pub(crate) fn refuses_direct(error: &io::Error) -> bool {
    use windows_sys::Win32::Foundation::ERROR_INVALID_PARAMETER;
    error.raw_os_error() == Some(ERROR_INVALID_PARAMETER as i32)
}

/// `F_NOCACHE` has no alignment to refuse.
#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn refuses_direct(_error: &io::Error) -> bool {
    false
}

/// Whether a direct read straight into a caller-provided sink was rejected
/// because the sink's mapping cannot be pinned by direct I/O (such as a Vulkan
/// `vkMapMemory` `VM_IO`/`VM_PFNMAP` region, where Linux `O_DIRECT`
/// `get_user_pages` returns `EFAULT`). Bouncing through the worker's regular
/// aligned host scratch buffer keeps `O_DIRECT` active while landing the bytes
/// with a normal CPU copy.
#[cfg(unix)]
pub(crate) fn refuses_direct_sink(error: &io::Error) -> bool {
    error.raw_os_error() == Some(libc::EFAULT)
}

#[cfg(not(unix))]
pub(crate) fn refuses_direct_sink(_error: &io::Error) -> bool {
    false
}

#[cfg(target_os = "linux")]
fn fadvise_dontneed(file: &File, start: u64, length: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let (Ok(first), Ok(count)) = (libc::off_t::try_from(start), libc::off_t::try_from(length))
    else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the range exceeds the host file domain",
        ));
    };
    // SAFETY: advice on a range of a descriptor this caller owns.
    let code =
        unsafe { libc::posix_fadvise(file.as_raw_fd(), first, count, libc::POSIX_FADV_DONTNEED) };
    // posix_fadvise returns the error number itself, never setting errno.
    match code {
        0 => Ok(()),
        code => Err(io::Error::from_raw_os_error(code)),
    }
}

/// Hint the OS to drop clean cached pages in `start..end` (or `start..` to EOF
/// when `end` is `None`) after bulk streaming reads or synced writes, where the
/// OS did not already bypass the cache at open time ([`bypass_file_cache`]).
///
/// - Linux: issues `POSIX_FADV_DONTNEED`, tolerating sandbox/seccomp refusals.
/// - macOS / Windows / other: no-op (macOS already bypassed UBC via
///   `F_NOCACHE` in [`bypass_file_cache`]).
#[cfg(target_os = "linux")]
pub fn release_file_cache(file: &File, start: u64, end: Option<u64>) -> io::Result<()> {
    let length = match end {
        Some(end) if end <= start => return Ok(()),
        Some(end) => end - start,
        None => 0,
    };
    match fadvise_dontneed(file, start, length) {
        Ok(()) => Ok(()),
        Err(error) if crate::waited::kernel_tuning_refused(&error) => Ok(()),
        Err(error) => Err(error),
    }
}

#[cfg(not(target_os = "linux"))]
pub fn release_file_cache(_file: &File, _start: u64, _end: Option<u64>) -> io::Result<()> {
    Ok(())
}

/// Drops the file cache's pages of `start..end`, or the error that kept
/// them: pages left cached would be served from memory the reads were meant
/// not to fill.
#[cfg(target_os = "linux")]
pub(crate) fn drop_pages(file: &File, start: u64, end: u64) -> io::Result<()> {
    if end <= start {
        return Ok(());
    }
    fadvise_dontneed(file, start, end - start)
}

/// macOS drops a range's cached pages by invalidating them through a
/// mapping of them (`msync` with `MS_INVALIDATE`), which touches none.
#[cfg(target_os = "macos")]
pub(crate) fn drop_pages(file: &File, start: u64, end: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: `sysconf` reads a constant of the system.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).map_err(|_| io::Error::last_os_error())?;
    let first = start / page * page;
    if end <= first {
        return Ok(());
    }
    let outside = || io::Error::new(io::ErrorKind::InvalidInput, "the range exceeds the host address range");
    let span = usize::try_from(end - first).map_err(|_| outside())?;
    let offset = libc::off_t::try_from(first).map_err(|_| outside())?;
    // SAFETY: a read-only shared mapping of an open file, unmapped before
    // returning, whose pages are only invalidated, never touched.
    unsafe {
        let mapped = libc::mmap(std::ptr::null_mut(), span, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), offset);
        if mapped == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let invalidated = libc::msync(mapped, span, libc::MS_INVALIDATE);
        let error = io::Error::last_os_error();
        libc::munmap(mapped, span);
        if invalidated != 0 {
            return Err(error);
        }
    }
    Ok(())
}

/// Elsewhere reads have no cache of their own to drop.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(crate) fn drop_pages(_file: &File, _start: u64, _end: u64) -> io::Result<()> {
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::refuses_direct_sink;
    use std::io;

    #[test]
    fn refuses_direct_sink_matches_only_efault() {
        assert!(refuses_direct_sink(&io::Error::from_raw_os_error(libc::EFAULT)));
        assert!(!refuses_direct_sink(&io::Error::from_raw_os_error(libc::EINVAL)));
        assert!(!refuses_direct_sink(&io::Error::from_raw_os_error(libc::EIO)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn advise_random_tolerates_sandbox_refusals_and_propagates_real_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Once;

        let logged = Once::new();
        let log_count = AtomicUsize::new(0);
        for code in [
            libc::EINVAL,
            libc::EPERM,
            libc::EACCES,
            libc::ENOSYS,
            libc::EOPNOTSUPP,
        ] {
            super::apply_advise_random(
                || Err(io::Error::from_raw_os_error(code)),
                |_| {
                    logged.call_once(|| {
                        log_count.fetch_add(1, Ordering::Relaxed);
                    });
                },
            )
            .expect("sandbox refusal of POSIX_FADV_RANDOM must not fail open");
        }
        assert_eq!(log_count.load(Ordering::Relaxed), 1);

        let err = super::apply_advise_random(
            || Err(io::Error::from_raw_os_error(libc::EBADF)),
            |_| panic!("genuine descriptor error must not be treated as sandbox refusal"),
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EBADF));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn bypass_file_cache_keeps_written_and_read_pages_out_of_ubc() {
        use std::fs::OpenOptions;
        use std::io::{Read, Write};

        let size = 4 * 1024 * 1024usize;
        let chunk = vec![0x5Au8; 1024 * 1024];
        let path = std::env::temp_dir().join(format!(
            "seismic-io-bypass-cache-{}.bin",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);

        {
            let mut file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&path)
                .expect("create test file");
            super::bypass_file_cache(&file).expect("F_NOCACHE + F_RDAHEAD");
            for _ in 0..(size / chunk.len()) {
                file.write_all(&chunk).expect("write chunk");
            }
            file.sync_data().expect("sync written file");
        }

        let (cached_after_write, total_pages) =
            super::cached_pages(&path, 0, size as u64).expect("mincore after write");
        assert!(total_pages > 0);
        assert_eq!(
            cached_after_write, 0,
            "F_NOCACHE writes must not populate macOS UBC ({cached_after_write}/{total_pages} pages cached)"
        );

        {
            let mut file = std::fs::File::open(&path).expect("open for read");
            super::bypass_file_cache(&file).expect("F_NOCACHE + F_RDAHEAD on read");
            let mut sink = vec![0u8; 1024 * 1024];
            let mut read_total = 0usize;
            loop {
                let n = file.read(&mut sink).expect("read chunk");
                if n == 0 {
                    break;
                }
                read_total += n;
            }
            assert_eq!(read_total, size);
        }

        let (cached_after_read, _) =
            super::cached_pages(&path, 0, size as u64).expect("mincore after read");
        assert_eq!(
            cached_after_read, 0,
            "F_NOCACHE reads must not populate macOS UBC ({cached_after_read}/{total_pages} pages cached)"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn release_file_cache_drops_clean_pages_and_ignores_empty_range() {
        use std::fs::OpenOptions;
        use std::io::Write;

        let size = 1024 * 1024usize;
        let payload = vec![0xA5u8; size];
        let path = std::env::temp_dir().join(format!(
            "seismic-io-release-cache-{}.bin",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);

        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("create test file");
        file.write_all(&payload).expect("write payload");
        file.sync_data().expect("sync payload");

        // Empty range must be a safe no-op (not interpreted as POSIX len=0 to EOF).
        super::release_file_cache(&file, 4096, Some(4096)).expect("empty range no-op");
        super::release_file_cache(&file, 8192, Some(4096)).expect("inverted range no-op");

        // Whole-file release evicts clean pages from Linux page cache (skip on tmpfs
        // where POSIX_FADV_DONTNEED is a kernel no-op).
        super::release_file_cache(&file, 0, None).expect("release whole file");
        let (cached, total) =
            super::cached_pages(&path, 0, size as u64).expect("mincore after release");
        assert!(total > 0);
        // Only assert zero when the backing filesystem is not memory-backed tmpfs.
        let mut statfs: libc::statfs = unsafe { std::mem::zeroed() };
        let c_path = std::ffi::CString::new(path.to_str().expect("utf8 path")).expect("cstring");
        let is_tmpfs = unsafe { libc::statfs(c_path.as_ptr(), &mut statfs) } == 0
            && statfs.f_type == libc::TMPFS_MAGIC;
        if !is_tmpfs {
            assert_eq!(
                cached, 0,
                "POSIX_FADV_DONTNEED must drop synced pages on non-tmpfs ({cached}/{total} cached)"
            );
        }

        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::{cached, refuses_direct, reopen, uncached};
    use crate::disk::{SourceFile, Through, ALIGNMENT};
    use crate::Buffer;
    use std::fs::File;
    use std::io;
    use std::sync::Arc;
    use windows_sys::Win32::Foundation::{
        ERROR_ACCESS_DENIED, ERROR_HANDLE_EOF, ERROR_INVALID_PARAMETER,
    };

    #[test]
    fn refuses_direct_matches_only_invalid_parameter() {
        assert!(refuses_direct(&io::Error::from_raw_os_error(
            ERROR_INVALID_PARAMETER as i32
        )));
        assert!(!refuses_direct(&io::Error::from_raw_os_error(
            ERROR_ACCESS_DENIED as i32
        )));
        assert!(!refuses_direct(&io::Error::from_raw_os_error(
            ERROR_HANDLE_EOF as i32
        )));
    }

    #[test]
    fn overlapped_concurrent_reads_and_eof_handling() {
        let align = ALIGNMENT as usize;
        let blocks = 32usize;
        let tail = 137usize;
        let total = blocks * align + tail;
        let payload: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        let path = std::env::temp_dir().join(format!(
            "seismic-io-win-overlapped-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &payload).expect("write test fixture");

        let base = File::open(&path).expect("open base file");
        for direct in [true, false] {
            let io_file = Arc::new(reopen(&base, direct).expect("reopen overlapped handle"));

            // 1. Concurrent multi-thread reads on the SAME overlapped handle.
            std::thread::scope(|scope| {
                let mut threads = Vec::new();
                for tid in 0..16usize {
                    let io_file = Arc::clone(&io_file);
                    let payload = &payload;
                    threads.push(scope.spawn(move || {
                        let mut buf = Buffer::new(2 * align);
                        for round in 0..8usize {
                            let block = (tid + round * 3) % (blocks - 1);
                            let offset = (block * align) as u64;
                            let n = io_file
                                .read_at(buf.bytes_mut(), offset)
                                .expect("concurrent overlapped read");
                            assert_eq!(n, 2 * align);
                            assert_eq!(
                                buf.bytes_mut(),
                                &payload[offset as usize..offset as usize + 2 * align]
                            );
                        }
                    }));
                }
                for thread in threads {
                    thread.join().expect("worker join");
                }
            });

            // 2. Unaligned EOF tail block: aligned offset/length/buffer returns exact tail.
            let mut tail_buf = Buffer::new(align);
            let tail_offset = (blocks * align) as u64;
            let tail_read = io_file
                .read_at(tail_buf.bytes_mut(), tail_offset)
                .expect("eof tail read");
            assert_eq!(tail_read, tail);
            assert_eq!(&tail_buf.bytes_mut()[..tail], &payload[blocks * align..]);

            // 3. Past EOF: ERROR_HANDLE_EOF maps cleanly to Ok(0).
            let past_eof = io_file
                .read_at(tail_buf.bytes_mut(), ((blocks + 1) * align) as u64)
                .expect("past eof read");
            assert_eq!(past_eof, 0);

            // 4. Empty buffer returns Ok(0) without error.
            assert_eq!(io_file.read_at(&mut [], 0).expect("empty read"), 0);
        }

        // 5. Misaligned direct read triggers `refuses_direct` and falls back cleanly
        //    to an overlapped cached handle via `SourceFile::activate_direct_fallback`.
        let through = uncached(&base, &path).expect("uncached open");
        assert!(matches!(through, Through::Direct { .. }));
        let source = SourceFile {
            path: path.as_path().into(),
            size: total as u64,
            through,
        };
        let mut misaligned = vec![0u8; 512];
        // Unaligned offset (13) and length (512) fail FILE_FLAG_NO_BUFFERING with
        // ERROR_INVALID_PARAMETER -> automatic fallback to overlapped cached handle.
        source
            .read_block(13, &mut misaligned)
            .expect("fallback to overlapped cached read");
        assert_eq!(&misaligned[..], &payload[13..13 + 512]);

        // 6. `cached` opens an overlapped cached handle too.
        let cached_through = cached(&base).expect("cached open");
        let cached_source = SourceFile {
            path: path.as_path().into(),
            size: total as u64,
            through: cached_through,
        };
        let mut out = vec![0u8; 777];
        cached_source
            .read_block(123, &mut out)
            .expect("cached overlapped read");
        assert_eq!(&out[..], &payload[123..123 + 777]);

        drop(base);
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod zfs_version_tests {
    use super::openzfs_ignores_direct_io;

    #[test]
    fn openzfs_version_direct_io_support_classification() {
        assert!(openzfs_ignores_direct_io("2.1.11-1+deb12u1\n"));
        assert!(openzfs_ignores_direct_io("2.2.7-1"));
        assert!(openzfs_ignores_direct_io("0.8.6-1"));
        assert!(!openzfs_ignores_direct_io("2.3.0-1"));
        assert!(!openzfs_ignores_direct_io("2.4.2"));
        assert!(!openzfs_ignores_direct_io("3.0.0"));
        assert!(!openzfs_ignores_direct_io("unknown"));
        assert!(!openzfs_ignores_direct_io(""));
    }
}
