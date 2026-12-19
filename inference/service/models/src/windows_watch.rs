//! Native Windows IOCP `ReadDirectoryChangesW` filesystem watcher.
//!
//! Replaces `notify 8.2`'s `PollWatcher` (which recursively walks every configured root every 2 s
//! and logs `walkdir` `PermissionDenied` warnings on `$RECYCLE.BIN` and `System Volume Information`)
//! and eliminates both Win32 async-I/O bugs in `notify 8.2`'s `ReadDirectoryChangesW` backend by
//! construction:
//! 1. Passes `lpBytesReturned = ptr::null_mut()` for every overlapped `ReadDirectoryChangesW` call
//!    (never a stack temporary).
//! 2. Uses an I/O Completion Port (IOCP) on one dedicated `seismic_threads` worker thread that
//!    issues every `ReadDirectoryChangesW` call and, during `Drop`, calls `CancelIoEx` and drains
//!    every in-flight `OVERLAPPED` completion packet BEFORE closing handles or freeing buffers.

use std::path::{Path, PathBuf};

/// Byte length of the header before `FileName` in Win32 `FILE_NOTIFY_INFORMATION`:
/// `NextEntryOffset: u32` (0), `Action: u32` (4), `FileNameLength: u32` (8).
const NOTIFY_HEADER_BYTES: usize = 12;

/// Parses a `ReadDirectoryChangesW` output buffer (`FILE_NOTIFY_INFORMATION` linked records) into
/// full paths joined beneath `root`. Pure bounds-checked parsing with no `unsafe`.
pub(crate) fn parse_notify_buffer(
    root: &Path,
    buffer: &[u32],
    bytes_transferred: usize,
) -> Vec<PathBuf> {
    let valid_bytes = bytes_transferred.min(buffer.len().saturating_mul(std::mem::size_of::<u32>()));
    let mut paths = Vec::new();
    let mut offset = 0_usize;

    while offset.is_multiple_of(4) && offset.saturating_add(NOTIFY_HEADER_BYTES) <= valid_bytes {
        let word = offset / 4;
        let next_entry_offset = buffer[word] as usize;
        // buffer[word + 1] is `Action` (create/delete/modify/rename) — all non-access mutations
        // trigger reconciliation via `affected_paths`.
        let file_name_bytes = buffer[word + 2] as usize;
        let name_start = offset + NOTIFY_HEADER_BYTES;
        let Some(name_end) = name_start.checked_add(file_name_bytes) else {
            break;
        };
        if name_end > valid_bytes {
            break;
        }

        let code_units = file_name_bytes / 2;
        if code_units == 0 {
            paths.push(root.to_path_buf());
        } else {
            let mut wide = Vec::with_capacity(code_units);
            for idx in 0..code_units {
                let byte_pos = name_start + idx * 2;
                let w = buffer[byte_pos / 4];
                let unit = if byte_pos.is_multiple_of(4) {
                    (w & 0xFFFF) as u16
                } else {
                    (w >> 16) as u16
                };
                wide.push(unit);
            }
            paths.push(join_wide_relative(root, &wide));
        }

        if next_entry_offset == 0 {
            break;
        }
        if !next_entry_offset.is_multiple_of(4) {
            break;
        }
        let Some(next) = offset.checked_add(next_entry_offset) else {
            break;
        };
        if next <= offset || next >= valid_bytes {
            break;
        }
        offset = next;
    }

    paths
}

#[cfg(windows)]
fn join_wide_relative(root: &Path, wide: &[u16]) -> PathBuf {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;

    root.join(OsString::from_wide(wide))
}

#[cfg(not(windows))]
fn join_wide_relative(root: &Path, wide: &[u16]) -> PathBuf {
    // Normalize Windows `\` separators when exercising the parser on Unix hosts in unit tests.
    let relative = String::from_utf16_lossy(wide).replace('\\', "/");
    root.join(relative)
}

#[cfg(windows)]
mod platform {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::sync::Arc;

    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_IO_PENDING, ERROR_NOTIFY_ENUM_DIR, ERROR_OPERATION_ABORTED, FALSE,
        GetLastError, HANDLE, INVALID_HANDLE_VALUE, TRUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OVERLAPPED, FILE_LIST_DIRECTORY,
        FILE_NOTIFY_CHANGE_CREATION, FILE_NOTIFY_CHANGE_DIR_NAME, FILE_NOTIFY_CHANGE_FILE_NAME,
        FILE_NOTIFY_CHANGE_LAST_WRITE, FILE_NOTIFY_CHANGE_SIZE, FILE_NOTIFY_INFORMATION,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
        ReadDirectoryChangesW,
    };
    use windows_sys::Win32::System::IO::{
        CancelIoEx, CreateIoCompletionPort, GetQueuedCompletionStatus, OVERLAPPED,
        PostQueuedCompletionStatus,
    };
    use windows_sys::Win32::System::Threading::INFINITE;

    use super::parse_notify_buffer;

    const _: () = {
        assert!(std::mem::offset_of!(FILE_NOTIFY_INFORMATION, NextEntryOffset) == 0);
        assert!(std::mem::offset_of!(FILE_NOTIFY_INFORMATION, Action) == 4);
        assert!(std::mem::offset_of!(FILE_NOTIFY_INFORMATION, FileNameLength) == 8);
        assert!(std::mem::offset_of!(FILE_NOTIFY_INFORMATION, FileName) == 12);
    };

    /// 64 KiB heap-allocated `u32`-aligned buffer per watched directory (guarantees DWORD alignment
    /// for `FILE_NOTIFY_INFORMATION` and keeps stack frames small).
    const BUFFER_U32_LEN: usize = 16_384;

    /// Reserved completion key posted by `Drop` to initiate graceful drain & shutdown.
    const SHUTDOWN_KEY: usize = 0;

    /// Mutations we care about (intentionally omits `FILE_NOTIFY_CHANGE_LAST_ACCESS` so pure reads
    /// never fire watch events).
    const NOTIFY_FILTER: u32 = FILE_NOTIFY_CHANGE_FILE_NAME
        | FILE_NOTIFY_CHANGE_DIR_NAME
        | FILE_NOTIFY_CHANGE_LAST_WRITE
        | FILE_NOTIFY_CHANGE_SIZE
        | FILE_NOTIFY_CHANGE_CREATION;

    /// One directory to watch on Windows.
    #[derive(Debug, Clone)]
    pub(crate) struct WatchRequest {
        pub(crate) path: PathBuf,
        pub(crate) recursive: bool,
    }

    /// Owning wrapper around a Win32 I/O Completion Port handle.
    struct IocpHandle(HANDLE);

    // SAFETY: Win32 IOCP handles are explicitly thread-safe (`PostQueuedCompletionStatus` on the
    // caller thread and `GetQueuedCompletionStatus` on the worker thread).
    unsafe impl Send for IocpHandle {}
    unsafe impl Sync for IocpHandle {}

    impl IocpHandle {
        fn new() -> io::Result<Self> {
            // SAFETY: Creating a standalone completion port with `INVALID_HANDLE_VALUE` and 1
            // concurrent thread.
            let handle =
                unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 1) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self(handle))
        }

        fn raw(&self) -> HANDLE {
            self.0
        }
    }

    impl Drop for IocpHandle {
        fn drop(&mut self) {
            // SAFETY: `self.0` is a valid non-null IOCP handle owned exclusively by this `Arc`.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }

    /// Owning wrapper around a watched directory `HANDLE` (used only on the IOCP worker thread).
    struct DirHandle(HANDLE);

    impl DirHandle {
        fn open(path: &Path) -> io::Result<Self> {
            let metadata = std::fs::metadata(path)?;
            if !metadata.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::NotADirectory,
                    format!("watch target is not a directory: {}", path.display()),
                ));
            }
            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: `wide` is a valid null-terminated UTF-16 path; flags open an existing
            // directory for overlapped `ReadDirectoryChangesW` with full sharing so files and the
            // directory itself can be read, written, renamed, or deleted freely.
            let handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    FILE_LIST_DIRECTORY,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED,
                    ptr::null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            Ok(Self(handle))
        }

        fn raw(&self) -> HANDLE {
            self.0
        }
    }

    impl Drop for DirHandle {
        fn drop(&mut self) {
            // SAFETY: `self.0` is a valid open directory handle with all overlapped I/O drained.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }

    /// Heap-pinned I/O state passed to the kernel during `ReadDirectoryChangesW`.
    struct WatchIo {
        overlapped: OVERLAPPED,
        buffer: Box<[u32]>,
    }

    /// State for one watched directory owned exclusively by the IOCP worker thread.
    ///
    /// Invariant: `self.pending == true` iff there is exactly one uncollected IOCP completion
    /// packet in-flight or queued for `self.io`. While `self.pending == true`, Rust never forms
    /// any `&WatchIo` or `&mut WatchIo` reference.
    struct WatchSlot {
        handle: Option<DirHandle>,
        root: PathBuf,
        recursive: bool,
        pending: bool,
        io: *mut WatchIo,
    }

    impl WatchSlot {
        fn open_and_arm(
            request: WatchRequest,
            iocp: &IocpHandle,
            key: usize,
        ) -> io::Result<Self> {
            let handle = DirHandle::open(&request.path)?;
            // SAFETY: Associates `handle` with `iocp` using unique non-zero completion key `key`.
            let associated =
                unsafe { CreateIoCompletionPort(handle.raw(), iocp.raw(), key, 0) };
            if associated.is_null() {
                return Err(io::Error::last_os_error());
            }
            let io = Box::into_raw(Box::new(WatchIo {
                // SAFETY: `OVERLAPPED` is a plain C struct; zero-initialization is required by Win32.
                overlapped: unsafe { std::mem::zeroed() },
                buffer: vec![0_u32; BUFFER_U32_LEN].into_boxed_slice(),
            }));
            let mut slot = Self {
                handle: Some(handle),
                root: request.path,
                recursive: request.recursive,
                pending: false,
                io,
            };
            slot.arm()?;
            Ok(slot)
        }

        fn arm(&mut self) -> io::Result<()> {
            debug_assert!(!self.pending, "cannot re-arm while I/O is already pending");
            let handle = self
                .handle
                .as_ref()
                .expect("invariant violated: WatchSlot handle present while armed")
                .raw();
            // SAFETY: `self.pending == false`, so this thread has exclusive ownership of `self.io`.
            let io = unsafe { &mut *self.io };
            io.overlapped = unsafe { std::mem::zeroed() };
            let buffer_len_bytes = (io.buffer.len() * std::mem::size_of::<u32>()) as u32;
            let watch_subtree = if self.recursive { TRUE } else { FALSE };
            let overlapped_ptr: *mut OVERLAPPED = &mut io.overlapped;
            let buffer_ptr: *mut c_void = io.buffer.as_mut_ptr().cast::<c_void>();

            // SAFETY:
            // - `handle` was opened with `FILE_FLAG_OVERLAPPED` and `FILE_LIST_DIRECTORY` on this
            //   worker thread and associated with the IOCP.
            // - `buffer_ptr` points to a heap-allocated, 4-byte-aligned 64 KiB buffer that will
            //   not be accessed or freed until the IOCP delivers this operation's completion.
            // - `lpBytesReturned` is NULL (required for asynchronous overlapped calls; avoids the
            //   dangling stack pointer bug in `notify 8.2`).
            // - `overlapped_ptr` points to a heap-pinned `OVERLAPPED` valid until completion.
            let ok = unsafe {
                ReadDirectoryChangesW(
                    handle,
                    buffer_ptr,
                    buffer_len_bytes,
                    watch_subtree,
                    NOTIFY_FILTER,
                    ptr::null_mut(),
                    overlapped_ptr,
                    None,
                )
            };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                if err != ERROR_IO_PENDING {
                    return Err(io::Error::from_raw_os_error(err as i32));
                }
            }
            self.pending = true;
            Ok(())
        }

        fn cancel(&self) {
            if self.pending
                && let Some(handle) = &self.handle
            {
                // SAFETY: Cancels all pending overlapped I/O on `handle`. Does not touch `self.io`.
                unsafe {
                    CancelIoEx(handle.raw(), ptr::null());
                }
            }
        }

        fn read_completed_paths(&mut self, bytes_transferred: u32) -> Vec<PathBuf> {
            debug_assert!(!self.pending, "cannot read buffer while I/O is pending");
            if bytes_transferred == 0 {
                // Win32 reports 0 bytes transferred when the kernel notification buffer overflows.
                // Emit the watched root so the caller safely reconciles the entire location.
                return vec![self.root.clone()];
            }
            // SAFETY: `self.pending == false`, so the kernel has finished writing into `buffer`.
            let io = unsafe { &*self.io };
            let paths = parse_notify_buffer(&self.root, &io.buffer, bytes_transferred as usize);
            if paths.is_empty() {
                vec![self.root.clone()]
            } else {
                paths
            }
        }
    }

    impl Drop for WatchSlot {
        fn drop(&mut self) {
            debug_assert!(
                !self.pending,
                "invariant violated: WatchSlot dropped while ReadDirectoryChangesW I/O is pending"
            );
            // Close the directory handle first, then free the heap-allocated `OVERLAPPED` + buffer.
            drop(self.handle.take());
            // SAFETY: `self.io` was created via `Box::into_raw` and `self.pending == false`
            // guarantees no kernel IRP still references it.
            unsafe {
                drop(Box::from_raw(self.io));
            }
        }
    }

    /// Native Windows IOCP watcher managing all watched locations on one dedicated worker thread.
    pub(crate) struct WindowsWatcher {
        iocp: Option<Arc<IocpHandle>>,
        worker: Option<std::thread::JoinHandle<()>>,
    }

    impl WindowsWatcher {
        /// Starts watching every directory in `requests` using a single IOCP worker thread.
        ///
        /// Every `ReadDirectoryChangesW` call is issued on the dedicated worker thread (so an
        /// exiting caller thread can never cause Windows to cancel pending IRPs) and all initial
        /// watches are armed BEFORE this function returns. Returns per-request `io::Result<()>`
        /// aligned 1:1 with `requests`.
        pub(crate) fn start(
            requests: Vec<WatchRequest>,
            on_paths: impl Fn(Vec<PathBuf>) + Send + 'static,
        ) -> io::Result<(Self, Vec<io::Result<()>>)> {
            if requests.is_empty() {
                return Ok((
                    Self {
                        iocp: None,
                        worker: None,
                    },
                    Vec::new(),
                ));
            }

            let iocp = Arc::new(IocpHandle::new()?);
            let worker_iocp = Arc::clone(&iocp);
            let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Vec<io::Result<()>>>(1);

            let worker = seismic_threads::spawn("windows-model-watch", move || {
                run_worker(worker_iocp, requests, init_tx, on_paths);
            })?;

            let results = init_rx.recv().map_err(|_| {
                io::Error::other("Windows directory watcher thread exited during initialization")
            })?;

            Ok((
                Self {
                    iocp: Some(iocp),
                    worker: Some(worker),
                },
                results,
            ))
        }
    }

    impl Drop for WindowsWatcher {
        fn drop(&mut self) {
            if let Some(iocp) = &self.iocp {
                // Signal the worker thread to cancel all pending watches and drain every
                // in-flight completion packet before exiting.
                // SAFETY: `iocp.raw()` is valid; `SHUTDOWN_KEY` with null overlapped is our
                // explicit shutdown sentinel.
                unsafe {
                    PostQueuedCompletionStatus(iocp.raw(), 0, SHUTDOWN_KEY, ptr::null());
                }
            }
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            // Drop `iocp` only after the worker thread has completely exited.
            self.iocp.take();
        }
    }

    fn run_worker(
        iocp: Arc<IocpHandle>,
        requests: Vec<WatchRequest>,
        init_tx: std::sync::mpsc::SyncSender<Vec<io::Result<()>>>,
        on_paths: impl Fn(Vec<PathBuf>) + Send + 'static,
    ) {
        let mut watches: HashMap<usize, WatchSlot> = HashMap::with_capacity(requests.len());
        let mut results = Vec::with_capacity(requests.len());

        for (index, request) in requests.into_iter().enumerate() {
            let key = index + 1; // 0 is reserved for `SHUTDOWN_KEY`.
            match WatchSlot::open_and_arm(request, &iocp, key) {
                Ok(slot) => {
                    watches.insert(key, slot);
                    results.push(Ok(()));
                }
                Err(error) => {
                    results.push(Err(error));
                }
            }
        }

        let _ = init_tx.send(results);

        if watches.is_empty() {
            return;
        }

        let mut shutting_down = false;

        loop {
            if shutting_down && !watches.values().any(|slot| slot.pending) {
                break;
            }

            let mut bytes_transferred: u32 = 0;
            let mut completion_key: usize = 0;
            let mut overlapped: *mut OVERLAPPED = ptr::null_mut();

            // SAFETY: All out-pointers are valid stack locals; `iocp` remains alive for the
            // lifetime of this function.
            let ok = unsafe {
                GetQueuedCompletionStatus(
                    iocp.raw(),
                    &mut bytes_transferred,
                    &mut completion_key,
                    &mut overlapped,
                    INFINITE,
                )
            };

            if ok == 0 && overlapped.is_null() {
                // No completion packet was dequeued (e.g. IOCP error). Exit only when safe.
                if !watches.values().any(|slot| slot.pending) {
                    break;
                }
                continue;
            }

            if ok != 0 && completion_key == SHUTDOWN_KEY && overlapped.is_null() {
                if !shutting_down {
                    shutting_down = true;
                    for slot in watches.values() {
                        slot.cancel();
                    }
                }
                continue;
            }

            let Some(slot) = watches.get_mut(&completion_key) else {
                continue;
            };

            // The kernel has completed the overlapped operation for `slot`.
            slot.pending = false;

            if shutting_down {
                continue;
            }

            if ok == 0 {
                let err = unsafe { GetLastError() };
                if err == ERROR_NOTIFY_ENUM_DIR {
                    let root = slot.root.clone();
                    let rearm = slot.arm();
                    on_paths(vec![root.clone()]);
                    if let Err(rearm_err) = rearm {
                        tracing::debug!(
                            path = %root.display(),
                            error = %rearm_err,
                            "Windows directory watch re-arm failed after overflow; closing watch"
                        );
                        watches.remove(&completion_key);
                    }
                } else {
                    let root = slot.root.clone();
                    // Close the handle immediately (e.g. if the watched directory was deleted or
                    // the volume was ejected) and trigger a rescan + rewatch.
                    watches.remove(&completion_key);
                    if err != ERROR_OPERATION_ABORTED {
                        tracing::debug!(
                            path = %root.display(),
                            os_error = err,
                            "Windows directory watch ended with OS error; triggering rescan"
                        );
                    }
                    on_paths(vec![root]);
                }
                continue;
            }

            let paths = slot.read_completed_paths(bytes_transferred);
            let root = slot.root.clone();
            let rearm = slot.arm();
            if !paths.is_empty() {
                on_paths(paths);
            }
            if let Err(rearm_err) = rearm {
                tracing::debug!(
                    path = %root.display(),
                    error = %rearm_err,
                    "Windows directory watch re-arm failed; closing watch and triggering rescan"
                );
                watches.remove(&completion_key);
                on_paths(vec![root]);
            }
        }

        // Every remaining watch has `pending == false`; dropping `watches` closes every handle
        // and frees every `WatchIo` cleanly with zero in-flight kernel I/O.
        drop(watches);
    }
}

#[cfg(windows)]
pub(crate) use platform::{WatchRequest, WindowsWatcher};

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_notify_records(entries: &[(u32, &str)]) -> (Vec<u32>, usize) {
        let mut bytes = Vec::<u8>::new();
        for (index, (action, name)) in entries.iter().enumerate() {
            let start = bytes.len();
            let wide: Vec<u16> = name.encode_utf16().collect();
            let name_bytes = wide.len() * 2;
            let raw_len = NOTIFY_HEADER_BYTES + name_bytes;
            let aligned_len = (raw_len + 3) & !3;
            let next_offset = if index + 1 < entries.len() {
                aligned_len as u32
            } else {
                0
            };

            bytes.extend_from_slice(&next_offset.to_ne_bytes());
            bytes.extend_from_slice(&action.to_ne_bytes());
            bytes.extend_from_slice(&(name_bytes as u32).to_ne_bytes());
            for unit in wide {
                bytes.extend_from_slice(&unit.to_ne_bytes());
            }
            while bytes.len() - start < aligned_len {
                bytes.push(0);
            }
        }
        let valid_bytes = bytes.len();
        let mut words = Vec::with_capacity(valid_bytes.div_ceil(4));
        for chunk in bytes.chunks(4) {
            let mut arr = [0_u8; 4];
            arr[..chunk.len()].copy_from_slice(chunk);
            words.push(u32::from_ne_bytes(arr));
        }
        (words, valid_bytes)
    }

    #[test]
    fn parses_chained_file_notify_information_entries_including_unicode() {
        let root = Path::new(if cfg!(windows) { r"M:\" } else { "/mnt/m" });
        let (buf, len) = encode_notify_records(&[
            (1, r"models\qwen-Q4_K_M.gguf"),
            (4, r"models\old-name.gguf"),
            (5, r"models\日本語-モデル.gguf"),
        ]);
        let parsed = parse_notify_buffer(root, &buf, len);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0], root.join("models").join("qwen-Q4_K_M.gguf"));
        assert_eq!(parsed[1], root.join("models").join("old-name.gguf"));
        assert_eq!(parsed[2], root.join("models").join("日本語-モデル.gguf"));
    }

    #[test]
    fn parser_handles_truncated_and_empty_buffers_safely() {
        let root = Path::new("/models");
        assert!(parse_notify_buffer(root, &[], 0).is_empty());
        assert!(parse_notify_buffer(root, &[0, 1, 2], 8).is_empty());

        // FileNameLength claims more bytes than valid_bytes -> stops safely without panic.
        let malformed = [0_u32, 1_u32, 1024_u32, 0x0061_0062];
        assert!(parse_notify_buffer(root, &malformed, 16).is_empty());

        // Empty filename falls back to reporting the watched root itself.
        let (buf, len) = encode_notify_records(&[(3, "")]);
        assert_eq!(parse_notify_buffer(root, &buf, len), vec![root.to_path_buf()]);
    }
}
