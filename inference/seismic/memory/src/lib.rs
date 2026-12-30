//! Seismic's memory from the embedder's view: the ledger entries every
//! allocation is charged to ([`entry`]), each store's granule pool the
//! expert bank's records and the KV slabs live in ([`pool`]), and host
//! blocks ([`HostBlock`]): one plain allocation of the OS each, backed whole
//! as it is made and returned whole as it drops, in large pages where a
//! device reads it over its link; and program code ([`CodePages`]): pages
//! written once, then executable.

pub mod entry;
pub mod placement;
pub mod pool;
pub use pool::SlabFill;

/// Alignment of the base of every workspace buffer placed in a graph arena.
pub const BUFFER_ALIGNMENT: u64 = 256;

use std::cell::Cell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock, PoisonError};

thread_local! {
    /// Nesting depth of no-blocking-allocation scopes on this thread.
    static NO_BLOCKING_ALLOC_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// RAII guard marking a scope on the current thread where blocking memory
/// allocations, frees, driver locks, and pool locks are forbidden.
pub struct NoBlockingAllocationGuard {
    _not_send: PhantomData<*const ()>,
}

/// Enter a no-blocking-allocation scope on this thread.
pub fn enter_no_blocking_allocation() -> NoBlockingAllocationGuard {
    NO_BLOCKING_ALLOC_DEPTH.with(|depth| depth.set(depth.get() + 1));
    NoBlockingAllocationGuard { _not_send: PhantomData }
}

impl Drop for NoBlockingAllocationGuard {
    fn drop(&mut self) {
        NO_BLOCKING_ALLOC_DEPTH.with(|depth| {
            let current = depth.get();
            debug_assert!(current > 0, "NoBlockingAllocationGuard depth underflow");
            depth.set(current - 1);
        });
    }
}

/// Assert that the current thread is not inside a no-blocking-allocation
/// scope.
#[track_caller]
pub fn assert_blocking_allocation_allowed(operation: &str) {
    let depth = NO_BLOCKING_ALLOC_DEPTH.with(Cell::get);
    assert!(
        depth == 0,
        "invariant violated: {operation} called inside a no-blocking-allocation scope"
    );
}

/// Why a host allocation could not be made: the only real failure of a
/// host buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationFailure {
    /// The size and alignment do not form a valid host layout.
    Unrepresentable,
    /// The host allocator refused.
    OutOfMemory,
    /// The host did not report its page size, which blocks are whole
    /// numbers of.
    PageUnknown,
    /// The kernel refused to back the allocation in large pages it reports
    /// having.
    LargePagesRefused,
}

impl std::fmt::Display for AllocationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unrepresentable => {
                f.write_str("CPU allocation size is not representable on the host")
            }
            Self::OutOfMemory => f.write_str("CPU allocation failed"),
            Self::PageUnknown => f.write_str("the host page size could not be read"),
            Self::LargePagesRefused => f.write_str("the host refused large pages it reports having"),
        }
    }
}

/// The pages a [`HostBlock`] asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageSize {
    /// The host page: memory the host itself reads (the CPU backend's).
    Host,
    /// Large pages where the block is whole ones and the host has them:
    /// host memory a device reads over its link through an IOMMU (CUDA's
    /// registered host pages).
    Large,
}

/// One host block: a plain allocation of the OS (an anonymous mapping, a
/// `VirtualAlloc`), every page backed and zero before it is handed out and
/// none wired, returned to the OS whole and at once as it drops. Nothing of
/// it is reserved ahead or released piecewise: a block is the unit memory
/// leaves the process in.
///
/// A block of whole large pages (Linux's transparent huge page) asking for
/// them is backed by them, at an address aligned to one: a device reading
/// host memory over its link through an IOMMU that maps the pages it pins
/// one by one (DMA translation) pays a translation per small page it
/// touches. Measured on an RTX 3090 host (Xeon E5-2696 v3, VT-d in DMA-FQ
/// mode, PCIe gen 3), zero-copy reads and the copy engine alike: 4 KiB
/// pages copy at 10.7 GB/s and fall to 6.1 GB/s when 328 blocks read
/// 4 x 512 B a warp at once (1.0 GB/s in 32 B reads), where 2 MiB pages
/// copy and read at 12.4 GB/s in every pattern; on a 2990WX (AMD-Vi,
/// DMA-FQ) and an EPYC 7313 (identity) the two are equal.
pub struct HostBlock {
    base: NonNull<u8>,
    bytes: usize,
    /// Where the block is whole large pages: the large page size it is tracked
    /// under in [`live_large_blocks`] ([`large_page_backing`]).
    large_page: Option<usize>,
}

// The block is plain memory owned by this struct; its bytes are accessed
// under the holder's discipline.
unsafe impl Send for HostBlock {}
unsafe impl Sync for HostBlock {}

/// The host's large page (Linux's transparent huge page, its PMD size),
/// decided once: none where the kernel has no transparent huge pages or
/// refuses `MADV_HUGEPAGE`. A probe that could not run is the error, decided
/// again at the next call.
fn large_page() -> Result<Option<usize>, AllocationFailure> {
    static LARGE: OnceLock<Option<usize>> = OnceLock::new();
    if let Some(&large) = LARGE.get() {
        return Ok(large);
    }
    let large = host::large_page()?;
    Ok(*LARGE.get_or_init(|| large))
}

/// The span of one last-level page table: the host page squared over a
/// page-table entry (2 MiB on 4 KiB pages, 32 MiB on 16 KiB, 512 MiB on
/// 64 KiB), which is the kernel's PMD size, its transparent huge page.
fn table_span(page: usize) -> usize {
    page * (page / std::mem::size_of::<u64>())
}

/// The unit a device registers host memory in (CUDA's registered host
/// blocks over a link): the large page, which a block of them is then
/// backed in. Where the host has none it is a size choice only, not a
/// measured one: the span of one last-level page table ([`table_span`]),
/// as many registrations as large pages would take; no host without large
/// pages was measured.
pub fn registration_granule() -> Result<u64, AllocationFailure> {
    let page = host::page()?;
    Ok(large_page()?.unwrap_or(table_span(page)) as u64)
}

/// Bytes of every live block that asks for large pages
/// ([`PageSize::Large`]: host memory devices read over their link) and is
/// whole ones, backed in large pages and in small ones: what the process's
/// large-page backing came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LargePageBacking {
    pub large_bytes: u64,
    pub small_bytes: u64,
}

/// Live `PageSize::Large` whole-large-page blocks: `base -> (bytes, large_page)`.
/// Maintained in O(1) on [`HostBlock::allocate`] and [`HostBlock::drop`] so
/// allocation never walks `/proc/self/smaps`; [`large_page_backing`] measures
/// all live blocks in one single `/proc/self/smaps` pass on demand.
fn live_large_blocks() -> &'static Mutex<HashMap<usize, (usize, usize)>> {
    static LIVE: OnceLock<Mutex<HashMap<usize, (usize, usize)>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The process's [`LargePageBacking`] now, measured lazily in a single
/// `/proc/self/smaps` pass across all live large-page blocks.
pub fn large_page_backing() -> LargePageBacking {
    let mut ranges: Vec<(usize, usize, usize)> = {
        let live = live_large_blocks().lock().unwrap_or_else(PoisonError::into_inner);
        live.iter().map(|(&base, &(bytes, large))| (base, bytes, large)).collect()
    };
    if ranges.is_empty() {
        return LargePageBacking::default();
    }
    ranges.sort_unstable_by_key(|&(base, _, _)| base);
    host::measure_large_page_backing(&ranges)
}

/// Linux `/sys/kernel/mm/transparent_hugepage/defrag` policy.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThpDefrag {
    Never,
    Defer,
    Madvise,
    DeferMadvise,
    Always,
    Unknown,
}

/// Advice applied to a whole-large-page [`HostBlock`] on Linux so faulting
/// never enters synchronous kernel THP compaction (`compact_zone` / direct
/// reclaim under `mm->mmap_lock`).
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HugePageAdvice {
    /// `MADV_HUGEPAGE`: opportunistic 2 MiB pages with no synchronous
    /// compaction (`defrag` is `never` or `defer`).
    Prefer,
    /// No advice: avoids opting into synchronous compaction under
    /// `defrag = madvise | defer+madvise | unknown`.
    Default,
    /// `MADV_NOHUGEPAGE`: opts out of global synchronous compaction under
    /// `defrag = always`.
    Avoid,
}

#[cfg(any(target_os = "linux", test))]
impl ThpDefrag {
    /// Parse the active `[token]` from `/sys/kernel/mm/transparent_hugepage/defrag`.
    fn parse(content: &str) -> Self {
        let active = content
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix('[').and_then(|s| s.strip_suffix(']')));
        match active {
            Some("never") => Self::Never,
            Some("defer") => Self::Defer,
            Some("madvise") => Self::Madvise,
            Some("defer+madvise") => Self::DeferMadvise,
            Some("always") => Self::Always,
            _ => Self::Unknown,
        }
    }

    /// The `madvise` policy for a large-page block under this defrag mode.
    fn advice(self) -> HugePageAdvice {
        match self {
            Self::Never | Self::Defer => HugePageAdvice::Prefer,
            Self::Madvise | Self::DeferMadvise | Self::Unknown => HugePageAdvice::Default,
            Self::Always => HugePageAdvice::Avoid,
        }
    }
}

/// Whether a host read's `error` is its source missing (`ENOENT`,
/// `ENOTDIR`, `ENOSYS`, `EOPNOTSUPP`; Windows' file, path or function not
/// found or not supported) or refused (`EACCES`, `EPERM`, `EROFS`; Windows'
/// access denied, a privilege not held): either way the reader goes to the
/// reading's next source. The one rule every host reader shares; any other
/// error is no answer of the source's but an invariant violation.
pub fn unanswered(error: &std::io::Error) -> bool {
    use std::io::ErrorKind::{NotADirectory, NotFound, PermissionDenied, ReadOnlyFilesystem, Unsupported};
    if matches!(error.kind(), NotFound | PermissionDenied | ReadOnlyFilesystem | Unsupported | NotADirectory) {
        return true;
    }
    #[cfg(unix)]
    let codes = [libc::ENOSYS, libc::EOPNOTSUPP];
    #[cfg(windows)]
    let codes = [
        windows_sys::Win32::Foundation::ERROR_INVALID_FUNCTION as i32,
        windows_sys::Win32::Foundation::ERROR_NOT_SUPPORTED as i32,
        windows_sys::Win32::Foundation::ERROR_PRIVILEGE_NOT_HELD as i32,
    ];
    error.raw_os_error().is_some_and(|code| codes.contains(&code))
}

/// The host page, which every block is a whole number of.
pub fn host_page() -> Result<u64, AllocationFailure> {
    host::page().map(|page| page as u64)
}

impl HostBlock {
    /// A block of `bytes` (at least one) in whole host pages, in pages of
    /// `pages`, every page backed and zero, none wired.
    pub fn allocate(bytes: u64, pages: PageSize) -> Result<Self, AllocationFailure> {
        let page = host::page()?;
        let bytes = usize::try_from(bytes)
            .ok()
            .and_then(|bytes| bytes.max(1).checked_next_multiple_of(page))
            .ok_or(AllocationFailure::Unrepresentable)?;
        let large_page = large_page()?.filter(|&large| pages == PageSize::Large && bytes % large == 0);
        let base = host::map(bytes, large_page.unwrap_or(page))?;
        // Unmapped by its drop from here, whatever fails.
        let mut block = Self { base, bytes, large_page: None };
        #[cfg(target_os = "linux")]
        if large_page.is_some() {
            match host::thp_defrag().advice() {
                HugePageAdvice::Prefer => unsafe { host::prefer_large(base.as_ptr(), bytes)? },
                HugePageAdvice::Default => {}
                HugePageAdvice::Avoid => unsafe { host::avoid_large(base.as_ptr(), bytes) },
            }
        }
        fault_in(base, bytes, page);
        if let Some(large_page) = large_page {
            let mut live = live_large_blocks().lock().unwrap_or_else(PoisonError::into_inner);
            let prev = live.insert(base.as_ptr() as usize, (bytes, large_page));
            debug_assert!(prev.is_none(), "live HostBlock address already registered");
            block.large_page = Some(large_page);
        }
        Ok(block)
    }

    pub fn base(&self) -> NonNull<u8> {
        self.base
    }

    /// Its bytes: whole pages, at least those asked for.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// How many of its large pages the kernel backed large, where it is
    /// whole large pages asked for as such (none otherwise).
    #[cfg(all(test, target_os = "linux"))]
    fn large_pages(&self) -> Option<usize> {
        let large = self.large_page?;
        let backing = host::measure_large_page_backing(&[(self.base.as_ptr() as usize, self.bytes, large)]);
        Some((backing.large_bytes / large as u64) as usize)
    }
}

impl Drop for HostBlock {
    fn drop(&mut self) {
        if self.large_page.is_some() {
            // Remove before unmapping so the OS cannot hand the same virtual
            // address to another `HostBlock::allocate` while we still hold the
            // entry.
            let mut live = live_large_blocks().lock().unwrap_or_else(PoisonError::into_inner);
            live.remove(&(self.base.as_ptr() as usize));
        }
        unsafe { host::unmap(self.base, self.bytes) };
    }
}

/// Pages holding one program's code, still writable: its image is written
/// ([`CodePages::image`]), then the pages are sealed executable
/// ([`CodePages::seal`]) and never written again. Returned to the OS whole
/// as they drop. Nothing is backed until written.
pub struct CodePages {
    base: NonNull<u8>,
    bytes: usize,
}

/// Program code sealed executable: read-only, at a fixed address, until it
/// drops.
pub struct ExecutablePages(CodePages);

// The pages are plain memory owned by the value: written only through
// `&mut` while writable, immutable once executable.
unsafe impl Send for CodePages {}
unsafe impl Sync for CodePages {}

impl CodePages {
    /// Readable, writable zero pages covering `bytes` (at least one), at a
    /// host page.
    pub fn allocate(bytes: usize) -> Result<Self, AllocationFailure> {
        let page = host::page()?;
        let bytes = bytes.max(1).checked_next_multiple_of(page).ok_or(AllocationFailure::Unrepresentable)?;
        Ok(Self { base: host::map(bytes, page)?, bytes })
    }

    /// The address the code executes at.
    pub fn base(&self) -> NonNull<u8> {
        self.base
    }

    /// The writable image: whole pages, at least the bytes asked for.
    pub fn image(&mut self) -> &mut [u8] {
        // SAFETY: the pages are mapped writable and owned by this value.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.bytes) }
    }

    /// Make the pages readable and executable, no longer writable. Where
    /// the host enforces branch-target landing pads (aarch64 BTI on Linux),
    /// `branch_targets` marks the pages guarded: their code has the pads.
    /// The caller has made instruction fetch agree with the written image.
    /// The OS's refusal is the error; the pages are then released.
    pub fn seal(self, branch_targets: bool) -> std::io::Result<ExecutablePages> {
        // SAFETY: the whole mapping, owned by this value.
        unsafe { host::seal_executable(self.base, self.bytes, branch_targets)? };
        Ok(ExecutablePages(self))
    }
}

impl ExecutablePages {
    /// The address the code executes at.
    pub fn base(&self) -> NonNull<u8> {
        self.0.base
    }
}

impl Drop for CodePages {
    fn drop(&mut self) {
        // SAFETY: every entry into executable pages is held by the owner of
        // the `ExecutablePages`, so none outlives the mapping.
        unsafe { host::unmap(self.base, self.bytes) };
    }
}

/// An owned transient byte buffer for large host staging, transform, and
/// quantization buffers that must return physical pages to the OS immediately
/// on drop rather than lingering in the system `malloc` allocator (for example
/// macOS 26/27 XZone `libmalloc`, where `free()` and
/// `malloc_zone_pressure_relief` retain multi-GB freed weight buffers in
/// `phys_footprint`).
///
/// Buffers smaller than [`Self::MMAP_THRESHOLD`] (1 MiB) use a plain `Vec<u8>`
/// to avoid syscall overhead on tiny tensors; buffers at or above
/// [`Self::MMAP_THRESHOLD`] allocate anonymous OS pages directly (`mmap` /
/// `munmap` on Unix, `VirtualAlloc` / `VirtualFree` on Windows) so dropping
/// immediately releases their physical pages back to the kernel.
pub struct TransientBuffer {
    storage: TransientStorage,
    len: usize,
}

enum TransientStorage {
    Heap(Vec<u8>),
    Mapped { base: NonNull<u8>, mapped_len: usize },
}

// Plain owned bytes accessed only through `&self` / `&mut self`.
unsafe impl Send for TransientBuffer {}
unsafe impl Sync for TransientBuffer {}

impl TransientBuffer {
    /// Buffers of at least this byte length are backed directly by OS
    /// anonymous pages rather than the system heap allocator.
    pub const MMAP_THRESHOLD: usize = 1 << 20;

    /// An empty buffer with zero allocation.
    pub const fn new() -> Self {
        Self {
            storage: TransientStorage::Heap(Vec::new()),
            len: 0,
        }
    }

    /// A zero-initialized buffer of `len` bytes.
    ///
    /// For `len >= Self::MMAP_THRESHOLD`, maps anonymous zero pages directly
    /// from the OS without touching the system `malloc` heap or pre-faulting.
    pub fn zeroed(len: usize) -> Result<Self, AllocationFailure> {
        if len < Self::MMAP_THRESHOLD {
            let mut vec = Vec::new();
            vec.try_reserve_exact(len)
                .map_err(|_| AllocationFailure::OutOfMemory)?;
            vec.resize(len, 0);
            return Ok(Self {
                storage: TransientStorage::Heap(vec),
                len,
            });
        }
        let (base, mapped_len) = Self::map_pages(len)?;
        Ok(Self {
            storage: TransientStorage::Mapped { base, mapped_len },
            len,
        })
    }

    /// An empty buffer pre-allocated to hold at least `capacity` bytes without
    /// reallocating.
    pub fn with_capacity(capacity: usize) -> Result<Self, AllocationFailure> {
        if capacity < Self::MMAP_THRESHOLD {
            let mut vec = Vec::new();
            vec.try_reserve_exact(capacity)
                .map_err(|_| AllocationFailure::OutOfMemory)?;
            return Ok(Self {
                storage: TransientStorage::Heap(vec),
                len: 0,
            });
        }
        let (base, mapped_len) = Self::map_pages(capacity)?;
        Ok(Self {
            storage: TransientStorage::Mapped { base, mapped_len },
            len: 0,
        })
    }

    /// Copy `src` into a fresh `TransientBuffer`.
    pub fn from_slice(src: &[u8]) -> Result<Self, AllocationFailure> {
        let mut buf = Self::zeroed(src.len())?;
        buf.copy_from_slice(src);
        Ok(buf)
    }

    fn map_pages(min_bytes: usize) -> Result<(NonNull<u8>, usize), AllocationFailure> {
        let page = host::page()?;
        let mapped_len = min_bytes
            .max(1)
            .checked_next_multiple_of(page)
            .ok_or(AllocationFailure::Unrepresentable)?;
        let base = host::map(mapped_len, page)?;
        Ok((base, mapped_len))
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        match &self.storage {
            TransientStorage::Heap(vec) => vec.capacity(),
            TransientStorage::Mapped { mapped_len, .. } => *mapped_len,
        }
    }

    /// Whether this buffer is currently backed directly by OS anonymous pages
    /// rather than the system heap allocator.
    pub fn is_mapped(&self) -> bool {
        matches!(self.storage, TransientStorage::Mapped { .. })
    }

    pub fn as_slice(&self) -> &[u8] {
        match &self.storage {
            TransientStorage::Heap(vec) => &vec[..self.len],
            TransientStorage::Mapped { base, .. } => {
                // SAFETY: `self.len <= mapped_len` and the mapping is owned by `self`
                // and zero-initialized by the OS on allocation.
                unsafe { std::slice::from_raw_parts(base.as_ptr(), self.len) }
            }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.storage {
            TransientStorage::Heap(vec) => &mut vec[..self.len],
            TransientStorage::Mapped { base, .. } => {
                // SAFETY: `self.len <= mapped_len` and `&mut self` grants exclusive access.
                unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), self.len) }
            }
        }
    }

    /// Append `src` to this buffer, seamlessly promoting from heap to OS pages
    /// if the total length reaches [`Self::MMAP_THRESHOLD`].
    pub fn extend_from_slice(&mut self, src: &[u8]) -> Result<(), AllocationFailure> {
        if src.is_empty() {
            return Ok(());
        }
        let next_len = self
            .len
            .checked_add(src.len())
            .ok_or(AllocationFailure::Unrepresentable)?;
        match &mut self.storage {
            TransientStorage::Heap(vec) if next_len < Self::MMAP_THRESHOLD => {
                vec.try_reserve(src.len())
                    .map_err(|_| AllocationFailure::OutOfMemory)?;
                vec.extend_from_slice(src);
                self.len = next_len;
                return Ok(());
            }
            TransientStorage::Mapped { base, mapped_len } if next_len <= *mapped_len => {
                // SAFETY: `self.len + src.len() <= mapped_len`; `base` is exclusively owned
                // and disjoint from `src`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        base.as_ptr().add(self.len),
                        src.len(),
                    );
                }
                self.len = next_len;
                return Ok(());
            }
            _ => {}
        }
        let target_cap = next_len.max(self.capacity().saturating_mul(2));
        let (base, mapped_len) = Self::map_pages(target_cap)?;
        let mut next = Self {
            storage: TransientStorage::Mapped { base, mapped_len },
            len: next_len,
        };
        let existing = self.as_slice();
        // SAFETY: `base` is a fresh mapping of `mapped_len >= next_len`, disjoint from
        // `existing` and `src`.
        unsafe {
            if !existing.is_empty() {
                std::ptr::copy_nonoverlapping(existing.as_ptr(), base.as_ptr(), existing.len());
            }
            std::ptr::copy_nonoverlapping(src.as_ptr(), base.as_ptr().add(existing.len()), src.len());
        }
        // Swapping drops the previous buffer immediately (unmapping any old `Mapped` storage).
        std::mem::swap(self, &mut next);
        Ok(())
    }

    /// Convert into a heap `Vec<u8>`. Prefer borrowing `&[u8]` where possible
    /// so large buffers never touch the system heap allocator.
    pub fn into_vec(mut self) -> Vec<u8> {
        match &mut self.storage {
            TransientStorage::Heap(vec) => {
                self.len = 0;
                std::mem::take(vec)
            }
            TransientStorage::Mapped { .. } => self.as_slice().to_vec(),
        }
    }
}

impl Default for TransientBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl std::ops::Deref for TransientBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for TransientBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for TransientBuffer {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for TransientBuffer {
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for TransientBuffer {
    fn drop(&mut self) {
        if let TransientStorage::Mapped { base, mapped_len } = self.storage {
            // SAFETY: `base` and `mapped_len` came from `host::map` and are unmapped once here.
            unsafe { host::unmap(base, mapped_len) };
        }
    }
}

impl std::fmt::Debug for TransientBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransientBuffer")
            .field("len", &self.len)
            .field("capacity", &self.capacity())
            .field("mapped", &self.is_mapped())
            .finish()
    }
}

impl PartialEq for TransientBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for TransientBuffer {}

impl PartialEq<[u8]> for TransientBuffer {
    fn eq(&self, other: &[u8]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<&[u8]> for TransientBuffer {
    fn eq(&self, other: &&[u8]) -> bool {
        self.as_slice() == *other
    }
}

impl PartialEq<Vec<u8>> for TransientBuffer {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<TransientBuffer> for Vec<u8> {
    fn eq(&self, other: &TransientBuffer) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// Round `bytes` up to a positive multiple of `page`, returning `None` if
/// `bytes == 0`, `page == 0`, or the product overflows `usize`.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
fn align_to_page(bytes: usize, page: usize) -> Option<usize> {
    if bytes == 0 || page == 0 {
        return None;
    }
    let rem = bytes % page;
    if rem == 0 {
        Some(bytes)
    } else {
        bytes.checked_add(page - rem)
    }
}

/// Page-aligned anonymous host memory bound to a Linux NUMA node via `mbind`.
///
/// Dropping unmaps the region; if an external DMA or pinning API fails to
/// unregister the mapping, call [`Self::quarantine`] so the virtual address
/// range is permanently retained instead of being unmapped and recycled.
pub struct NumaAnonymousMapping {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for NumaAnonymousMapping {}
unsafe impl Sync for NumaAnonymousMapping {}

impl NumaAnonymousMapping {
    /// Allocate at least `bytes` rounded up to the OS page size, bind to
    /// `numa_node` (`MPOL_BIND`), and fault every physical page to zero.
    /// Returns `None` outside supported Linux targets, for out-of-range NUMA
    /// nodes, or if the kernel refuses the mapping or `mbind`.
    pub fn allocate_on_node(bytes: usize, numa_node: u32) -> Option<Self> {
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            host::map_numa_bound(bytes, numa_node).map(|(ptr, len)| Self { ptr, len })
        }
        #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
        {
            let _ = (bytes, numa_node);
            None
        }
    }

    /// Host pointer to the start of the zero-faulted mapping.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Page-aligned byte length of the mapping.
    pub fn mapped_len(&self) -> usize {
        self.len
    }

/// Permanently retain the mapping without unmapping it.
    pub fn quarantine(self) {
        std::mem::forget(self);
    }
}

impl Drop for NumaAnonymousMapping {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` come from `host::map_numa_bound`
        // and have not been unmapped or quarantined.
        unsafe { host::unmap(self.ptr, self.len) };
    }
}

/// One virtual address view of a [`SharedHostMapping`].
///
/// Multiple views of the same [`SharedHostMapping`] have distinct host virtual
/// addresses backed by the same physical RAM pages, allowing each GPU context
/// to register its own local device-mapped host range while sharing physical
/// storage across contexts.
pub struct SharedHostView {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for SharedHostView {}
unsafe impl Sync for SharedHostView {}

impl SharedHostView {
    /// Host pointer to the start of this virtual mapping.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Page-aligned byte length of this virtual mapping.
    pub fn mapped_len(&self) -> usize {
        self.len
    }

    /// Permanently retain the mapping without unmapping it (used if an
    /// external DMA/pinning API fails to unregister the range).
    pub fn quarantine(self) {
        std::mem::forget(self);
    }
}

impl Drop for SharedHostView {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` come from `host::map_shared_view`
        // and have not been unmapped or quarantined.
        unsafe { host::unmap_shared_view(self.ptr, self.len) };
    }
}

/// Page-aligned host memory backed by an OS shared memory object (`memfd` on
/// Linux, pagefile section on Windows) that supports creating distinct virtual
/// address aliases ([`Self::map_alias`]) over the same physical RAM pages.
pub struct SharedHostMapping {
    backing: host::SharedBacking,
    primary: SharedHostView,
}

unsafe impl Send for SharedHostMapping {}
unsafe impl Sync for SharedHostMapping {}

impl SharedHostMapping {
    /// Allocate at least `bytes` rounded up to the OS page size, bind to
    /// `numa_node` on a best-effort basis where supported, and zero-fault
    /// every physical page. Returns `None` if the OS refuses shared mappings.
    pub fn allocate(bytes: usize, numa_node: Option<u32>) -> Option<Self> {
        let (backing, ptr, len) = host::allocate_shared(bytes, numa_node)?;
        Some(Self {
            backing,
            primary: SharedHostView { ptr, len },
        })
    }

    /// Host pointer to the start of the primary mapping.
    pub fn as_ptr(&self) -> *mut u8 {
        self.primary.as_ptr()
    }

    /// Page-aligned byte length of the mapping.
    pub fn mapped_len(&self) -> usize {
        self.primary.mapped_len()
    }

    /// Map a distinct virtual address alias backed by the exact same physical
    /// RAM pages as this allocation.
    pub fn map_alias(&self) -> Option<SharedHostView> {
        let ptr = host::map_shared_alias(&self.backing, self.primary.len)?;
        Some(SharedHostView {
            ptr,
            len: self.primary.len,
        })
    }

    /// Permanently retain the primary virtual mapping without unmapping it.
    pub fn quarantine(self) {
        let Self { backing, primary } = self;
        drop(backing);
        primary.quarantine();
    }
}

/// Free-RAM cushion above a block's size required to fan `fault_in` across
/// multiple threads on Linux: below this margin, faulting will drive kernel
/// page-cache or ZFS ARC reclaim, where a multi-core thundering herd collides
/// on direct-reclaim / `zfs_arc_shrinker_limit` locks before background
/// reclaimers (`kswapd`, `arc_reap_zthr`) can drain.
#[cfg(target_os = "linux")]
const RECLAIM_FREE_MARGIN: usize = 256 << 20;

/// Chunk size between cooperative yields when faulting sequentially against a
/// throttled kernel shrinker (e.g. OpenZFS 2.1/2.2 `zfs_arc_shrinker_limit > 0`).
const THROTTLED_RECLAIM_CHUNK_BYTES: usize = 16 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FaultPlan {
    threads: usize,
    yield_every_pages: Option<usize>,
}

/// Choose faulting concurrency for a block of `bytes` (`page`-byte pages).
/// `reclaim_pressure` is `None` when `MemFree` comfortably covers the block
/// (or on non-Linux hosts), `Some(false)` when faulting must drive standard
/// reclaim, and `Some(true)` when a throttled shrinker (OpenZFS 2.1/2.2) is
/// active under low `MemFree`.
fn fault_plan(
    bytes: usize,
    page: usize,
    max_threads: usize,
    reclaim_pressure: Option<bool>,
) -> FaultPlan {
    let items = bytes / page;
    if let Some(throttled_shrinker) = reclaim_pressure {
        let yield_every_pages = throttled_shrinker
            .then(|| (THROTTLED_RECLAIM_CHUNK_BYTES / page).max(1));
        return FaultPlan {
            threads: 1,
            yield_every_pages,
        };
    }
    let threads = max_threads
        .min(items)
        .min(bytes / MIN_PARALLEL_BYTES_PER_THREAD)
        .max(1);
    FaultPlan {
        threads,
        yield_every_pages: None,
    }
}

/// Back every page of a fresh block of `bytes`, whole pages of `page`
/// bytes starting at a page, at once: a write to the first byte of each
/// makes the kernel back it with a zero page, so from a page-aligned start
/// every page, the last included, is written. Faulted in parallel when free
/// RAM comfortably covers the block so zeroing goes at memory speed; falls
/// back to single-threaded (and chunk-yielding under a throttled ZFS shrinker)
/// when faulting must drive reclaim, preventing a multi-core direct-reclaim
/// thundering herd. The ledger counts a block from the moment it is made, so a
/// block backed later would read as other programs' memory falling and then
/// rising.
fn fault_in(start: NonNull<u8>, bytes: usize, page: usize) {
    // The block's address, which every thread writes its own part of,
    // contiguous pages each.
    let base = start.as_ptr() as usize;
    assert!(
        base % page == 0 && bytes % page == 0,
        "invariant violated: a block of {bytes} bytes at {base:#x} is not whole {page}-byte pages"
    );
    let reclaim_pressure = if bytes >= 2 * MIN_PARALLEL_BYTES_PER_THREAD {
        host::fault_reclaim_pressure(bytes)
    } else {
        None
    };
    let plan = fault_plan(bytes, page, seismic_threads::share().get(), reclaim_pressure);
    let pages = bytes / page;
    if plan.threads == 1 {
        let yield_every = plan.yield_every_pages;
        for index in 0..pages {
            // SAFETY: within the fresh block, which this call alone touches;
            // zero is what it reads.
            unsafe { std::ptr::write_volatile((base + index * page) as *mut u8, 0) };
            if let Some(chunk) = yield_every {
                if index + 1 < pages && (index + 1) % chunk == 0 {
                    std::thread::yield_now();
                }
            }
        }
        return;
    }
    parallel_with_threads(pages, plan.threads, |first, end| {
        for index in first..end {
            // SAFETY: within the fresh block, which this call alone touches,
            // each part on its own thread; zero is what it reads.
            unsafe { std::ptr::write_volatile((base + index * page) as *mut u8, 0) };
        }
    });
}

/// Minimum bytes per thread when faulting a block in parallel:
/// blocks under twice this size (4 MiB) run inline on the calling thread with
/// zero thread-spawn overhead, and larger blocks scale at most one thread per
/// 2 MiB up to `seismic_threads::share()`.
const MIN_PARALLEL_BYTES_PER_THREAD: usize = 2 << 20;

/// Run `work` over `[0, items)` in contiguous parts across `threads` threads:
/// inline on the calling thread when one thread suffices, with the calling
/// thread running the first slice and falling back inline for any remaining
/// slices if the host refuses to start a thread.
fn parallel_with_threads(items: usize, threads: usize, work: impl Fn(usize, usize) + Sync) {
    if threads <= 1 {
        return work(0, items);
    }
    let part = items.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut first = part;
        while first < items {
            let end = (first + part).min(items);
            let work = &work;
            if seismic_threads::spawn_scoped(scope, "memory-split", move || work(first, end)).is_err() {
                work(first, items);
                break;
            }
            first = end;
        }
        work(0, part);
    });
}

/// Host virtual memory for blocks: one anonymous mapping each.
#[cfg(unix)]
mod host {
    use super::AllocationFailure;
    use std::ptr::NonNull;

    pub(super) fn page() -> Result<usize, AllocationFailure> {
        usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .map_err(|_| AllocationFailure::PageUnknown)
    }

    #[cfg(target_os = "linux")]
    pub(super) fn fault_reclaim_pressure(bytes: usize) -> Option<bool> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mem_free = parse_mem_free_bytes(&meminfo)?;
        let needed = (bytes as u64).saturating_add(super::RECLAIM_FREE_MARGIN as u64);
        if mem_free >= needed {
            return None;
        }
        let throttled = std::fs::read_to_string("/sys/module/zfs/parameters/zfs_arc_shrinker_limit")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .is_some_and(|limit| limit > 0);
        Some(throttled)
    }

    #[cfg(target_os = "linux")]
    pub(super) fn parse_mem_free_bytes(meminfo: &str) -> Option<u64> {
        meminfo
            .lines()
            .find_map(|line| line.strip_prefix("MemFree:"))
            .and_then(|value| value.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
            .and_then(|kib| kib.checked_mul(1024))
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn fault_reclaim_pressure(_bytes: usize) -> Option<bool> {
        None
    }

    /// The kernel's transparent huge page size.
    #[cfg(target_os = "linux")]
    const THP_SIZE: &str = "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size";

    /// The kernel's transparent huge page defragmentation policy.
    #[cfg(target_os = "linux")]
    const THP_DEFRAG: &str = "/sys/kernel/mm/transparent_hugepage/defrag";

    /// Read `/sys/kernel/mm/transparent_hugepage/defrag` once per process.
    #[cfg(target_os = "linux")]
    pub(super) fn thp_defrag() -> super::ThpDefrag {
        static DEFRAG: std::sync::OnceLock<super::ThpDefrag> = std::sync::OnceLock::new();
        *DEFRAG.get_or_init(|| match std::fs::read_to_string(THP_DEFRAG) {
            Ok(content) => super::ThpDefrag::parse(&content),
            Err(_) => super::ThpDefrag::Unknown,
        })
    }

    /// The transparent huge page size `read` of [`THP_SIZE`] gives on a
    /// host of `page`: the size it reads; where it is missing (a kernel
    /// without transparent huge pages, a sandbox's `/sys`) or refused, the
    /// PMD size the kernel's page tables fix ([`super::table_span`]).
    ///
    /// # Panics
    /// Where the size present does not parse, or the read fails otherwise.
    #[cfg(target_os = "linux")]
    pub(super) fn thp_size(read: std::io::Result<String>, page: usize) -> usize {
        match read {
            Ok(size) => size.trim().parse().unwrap_or_else(|error| panic!("invariant violated: {THP_SIZE} reads {size:?}: {error}")),
            Err(error) if super::unanswered(&error) => super::table_span(page),
            Err(error) => panic!("invariant violated: {THP_SIZE}: {error}"),
        }
    }

    /// The large page transparent huge pages back memory in ([`thp_size`]),
    /// where the kernel accepts `MADV_HUGEPAGE`: probed on a block of its
    /// own. None where the kernel refuses the range large pages (`EINVAL`
    /// from a kernel without transparent huge pages, or a filter refusing
    /// the call).
    #[cfg(target_os = "linux")]
    pub(super) fn large_page() -> Result<Option<usize>, AllocationFailure> {
        let large = thp_size(std::fs::read_to_string(THP_SIZE), page()?);
        let base = map(large, large)?;
        let supported = unsafe {
            let supported = prefer_large(base.as_ptr(), large).is_ok();
            unmap(base, large);
            supported
        };
        Ok(supported.then_some(large))
    }
    #[cfg(not(target_os = "linux"))]
    pub(super) fn large_page() -> Result<Option<usize>, AllocationFailure> {
        Ok(None)
    }

    /// Map `bytes` of readable, writable zero pages, nothing backed yet, at
    /// a multiple of `align` (a whole number of pages): the excess of a
    /// larger mapping is returned on both sides.
    pub(super) fn map(bytes: usize, align: usize) -> Result<NonNull<u8>, AllocationFailure> {
        let page = page()?;
        let span = bytes.checked_add(align - page).ok_or(AllocationFailure::Unrepresentable)?;
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(AllocationFailure::OutOfMemory);
        }
        let lead = (align - base as usize % align) % align;
        unsafe {
            if lead > 0 {
                libc::munmap(base, lead);
            }
            if span - lead > bytes {
                libc::munmap(base.cast::<u8>().add(lead + bytes).cast(), span - lead - bytes);
            }
        }
        Ok(NonNull::new(unsafe { base.cast::<u8>().add(lead) }).expect("mmap never returns null on success"))
    }

    /// Have the mapped `[start, start + bytes)`, whole large pages, fault
    /// in them where the kernel has them (`MADV_HUGEPAGE`).
    #[cfg(target_os = "linux")]
    pub(super) unsafe fn prefer_large(start: *mut u8, bytes: usize) -> Result<(), AllocationFailure> {
        match unsafe { libc::madvise(start.cast(), bytes, libc::MADV_HUGEPAGE) } {
            0 => Ok(()),
            _ => Err(AllocationFailure::LargePagesRefused),
        }
    }

    /// Opt out of transparent huge pages for `[start, start + bytes)` so a
    /// global `defrag = always` kernel policy never triggers synchronous
    /// compaction during `fault_in`. Best-effort: kernels without THP ignore it.
    #[cfg(target_os = "linux")]
    pub(super) unsafe fn avoid_large(start: *mut u8, bytes: usize) {
        let _ = unsafe { libc::madvise(start.cast(), bytes, libc::MADV_NOHUGEPAGE) };
    }

    /// Measure large-page and small-page backing for `ranges` — sorted,
    /// non-overlapping `(base, bytes, large_page)` entries — in a single pass
    /// over `/proc/self/smaps`. If `/proc/self/smaps` cannot be opened, every
    /// tracked range is counted as small-page backed.
    #[cfg(target_os = "linux")]
    pub(super) fn measure_large_page_backing(ranges: &[(usize, usize, usize)]) -> super::LargePageBacking {
        if ranges.is_empty() {
            return super::LargePageBacking::default();
        }
        let Ok(file) = std::fs::File::open("/proc/self/smaps") else {
            let small_bytes = ranges.iter().map(|&(_, bytes, _)| bytes as u64).sum();
            return super::LargePageBacking { large_bytes: 0, small_bytes };
        };
        parse_smaps_large_pages_batch(std::io::BufReader::new(file), ranges)
    }

    /// Parse `AnonHugePages:` entries from `smaps` for all sorted,
    /// non-overlapping `ranges` (`(base, bytes, large_page)`) in one pass and
    /// return the aggregate [`super::LargePageBacking`].
    #[cfg(target_os = "linux")]
    pub(super) fn parse_smaps_large_pages_batch(
        mut reader: impl std::io::BufRead,
        ranges: &[(usize, usize, usize)],
    ) -> super::LargePageBacking {
        if ranges.is_empty() {
            return super::LargePageBacking::default();
        }
        let max_end = ranges
            .iter()
            .map(|&(base, bytes, _)| base.saturating_add(bytes))
            .max()
            .unwrap_or(0);
        let mut anon_huge_bytes = vec![0usize; ranges.len()];
        let mut cursor = 0usize;
        let mut current_vma: Option<(usize, usize)> = None;
        let mut line = String::new();
        while let Ok(read) = reader.read_line(&mut line) {
            if read == 0 {
                break;
            }
            if let Some(first) = line.split_whitespace().next() {
                if !first.ends_with(':') {
                    current_vma = None;
                    if let Some((start_hex, end_hex)) = first.split_once('-') {
                        if let (Ok(vma_start), Ok(vma_end)) = (
                            usize::from_str_radix(start_hex, 16),
                            usize::from_str_radix(end_hex, 16),
                        ) {
                            if vma_start >= max_end {
                                break;
                            }
                            while cursor < ranges.len()
                                && ranges[cursor].0.saturating_add(ranges[cursor].1) <= vma_start
                            {
                                cursor += 1;
                            }
                            if cursor < ranges.len() && ranges[cursor].0 < vma_end {
                                current_vma = Some((vma_start, vma_end));
                            }
                        }
                    }
                } else if let Some((vma_start, vma_end)) = current_vma {
                    if let Some(rest) = line.strip_prefix("AnonHugePages:") {
                        if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok()) {
                            let huge_bytes = kb.saturating_mul(1024);
                            let vma_len = vma_end.saturating_sub(vma_start);
                            for (&(base, bytes, _), huge_acc) in
                                ranges[cursor..].iter().zip(&mut anon_huge_bytes[cursor..])
                            {
                                if base >= vma_end {
                                    break;
                                }
                                let end = base.saturating_add(bytes);
                                if vma_start >= base && vma_end <= end {
                                    *huge_acc = huge_acc.saturating_add(huge_bytes);
                                } else if vma_len > 0 {
                                    let overlap = vma_end.min(end).saturating_sub(vma_start.max(base));
                                    let share =
                                        ((huge_bytes as u128 * overlap as u128) / vma_len as u128) as usize;
                                    *huge_acc = huge_acc.saturating_add(share);
                                }
                            }
                        }
                    }
                }
            }
            line.clear();
        }
        let mut large_bytes = 0u64;
        let mut small_bytes = 0u64;
        for (&(_, bytes, large), &huge) in ranges.iter().zip(&anon_huge_bytes) {
            let total_pages = bytes / large;
            let large_pages = (huge / large).min(total_pages);
            let small_pages = total_pages - large_pages;
            large_bytes += (large_pages * large) as u64;
            small_bytes += (small_pages * large) as u64;
        }
        super::LargePageBacking { large_bytes, small_bytes }
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn measure_large_page_backing(_ranges: &[(usize, usize, usize)]) -> super::LargePageBacking {
        unreachable!("only Linux reports large pages")
    }

    /// Make the mapped `[base, base + bytes)` readable and executable,
    /// guarded where `branch_targets` asks and the host enforces it.
    pub(super) unsafe fn seal_executable(base: NonNull<u8>, bytes: usize, branch_targets: bool) -> std::io::Result<()> {
        let protection = libc::PROT_READ | libc::PROT_EXEC | guarded(branch_targets);
        match unsafe { libc::mprotect(base.as_ptr().cast(), bytes, protection) } {
            0 => Ok(()),
            _ => Err(std::io::Error::last_os_error()),
        }
    }

    /// The protection guarding branch targets (aarch64 BTI) of code that
    /// has landing pads, where the host enforces it.
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    fn guarded(branch_targets: bool) -> libc::c_int {
        const PROT_BTI: libc::c_int = 0x10;
        if branch_targets && std::arch::is_aarch64_feature_detected!("bti") { PROT_BTI } else { 0 }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    fn guarded(_: bool) -> libc::c_int {
        0
    }

    /// Unmap a whole block, returning its pages at once.
    pub(super) unsafe fn unmap(base: NonNull<u8>, bytes: usize) {
        unsafe { libc::munmap(base.as_ptr().cast(), bytes) };
    }

    #[cfg(target_os = "linux")]
    pub(super) struct SharedBacking(std::os::fd::OwnedFd);

    #[cfg(not(target_os = "linux"))]
    pub(super) struct SharedBacking(std::convert::Infallible);

    #[cfg(target_os = "linux")]
    pub(super) fn allocate_shared(
        bytes: usize,
        numa_node: Option<u32>,
    ) -> Option<(SharedBacking, NonNull<u8>, usize)> {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        const MFD_CLOEXEC: libc::c_uint = 1;
        let page = page().ok()?;
        let map_len = super::align_to_page(bytes, page)?;
        let len_off = libc::off_t::try_from(map_len).ok()?;
        let raw_fd = unsafe {
            libc::syscall(
                libc::SYS_memfd_create,
                c"seismic-host".as_ptr(),
                MFD_CLOEXEC,
            )
        };
        if raw_fd < 0 {
            return None;
        }
        // SAFETY: `SYS_memfd_create` returned a fresh valid file descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd as libc::c_int) };
        if unsafe { libc::ftruncate(fd.as_raw_fd(), len_off) } != 0 {
            return None;
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        let Some(non_null) = NonNull::new(ptr.cast::<u8>()) else {
            unsafe {
                libc::munmap(ptr, map_len);
            }
            return None;
        };
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if let Some(node) = numa_node {
            if node < libc::c_ulong::BITS {
                const MPOL_BIND: libc::c_int = 2;
                const MPOL_MF_STRICT_MOVE: libc::c_uint = 1 | 2;
                let mask: libc::c_ulong = 1 << node;
                let maxnode: libc::c_ulong = (libc::c_ulong::BITS as libc::c_ulong) + 1;
                // Best-effort NUMA policy: containers without `CAP_SYS_NICE`
                // return `EPERM`, which must not disable shared alias mappings.
                let _ = unsafe {
                    libc::syscall(
                        libc::SYS_mbind,
                        ptr,
                        map_len,
                        MPOL_BIND,
                        &mask as *const libc::c_ulong,
                        maxnode,
                        MPOL_MF_STRICT_MOVE,
                    )
                };
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = numa_node;
        // Fault every physical page before callers pin or alias it.
        unsafe {
            std::ptr::write_bytes(non_null.as_ptr(), 0, map_len);
        }
        Some((SharedBacking(fd), non_null, map_len))
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn allocate_shared(
        _bytes: usize,
        _numa_node: Option<u32>,
    ) -> Option<(SharedBacking, NonNull<u8>, usize)> {
        None
    }

    #[cfg(target_os = "linux")]
    pub(super) fn map_shared_alias(backing: &SharedBacking, len: usize) -> Option<NonNull<u8>> {
        use std::os::fd::AsRawFd;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                backing.0.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        let Some(non_null) = NonNull::new(ptr.cast::<u8>()) else {
            unsafe {
                libc::munmap(ptr, len);
            }
            return None;
        };
        Some(non_null)
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn map_shared_alias(backing: &SharedBacking, _len: usize) -> Option<NonNull<u8>> {
        match backing.0 {}
    }

    pub(super) unsafe fn unmap_shared_view(base: NonNull<u8>, bytes: usize) {
        unsafe { libc::munmap(base.as_ptr().cast(), bytes) };
    }

    /// Map at least `bytes` (rounded up to the OS page size via
    /// `sysconf(_SC_PAGESIZE)`), bind to `numa_node` with `SYS_mbind(MPOL_BIND)`,
    /// and zero-fault every physical page on that node.
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(super) fn map_numa_bound(bytes: usize, numa_node: u32) -> Option<(NonNull<u8>, usize)> {
        const MPOL_BIND: libc::c_int = 2;
        const MPOL_MF_STRICT_MOVE: libc::c_uint = 1 | 2;

        if numa_node >= libc::c_ulong::BITS {
            return None;
        }
        let page = page().ok()?;
        let map_len = super::align_to_page(bytes, page)?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        let Some(non_null) = NonNull::new(ptr.cast::<u8>()) else {
            unsafe {
                libc::munmap(ptr, map_len);
            }
            return None;
        };
        let mask: libc::c_ulong = 1 << numa_node;
        let maxnode: libc::c_ulong = (libc::c_ulong::BITS as libc::c_ulong) + 1;
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                ptr,
                map_len,
                MPOL_BIND,
                &mask as *const libc::c_ulong,
                maxnode,
                MPOL_MF_STRICT_MOVE,
            )
        };
        if rc != 0 {
            unsafe {
                libc::munmap(ptr, map_len);
            }
            return None;
        }
        // Fault every physical page on `numa_node` before callers pin it.
        unsafe {
            std::ptr::write_bytes(non_null.as_ptr(), 0, map_len);
        }
        Some((non_null, map_len))
    }
}

#[cfg(windows)]
mod host {
    use super::AllocationFailure;
    use std::ptr::NonNull;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        VirtualProtect,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    /// Commit granularity: the system's page size.
    pub(super) fn page() -> Result<usize, AllocationFailure> {
        let mut info = std::mem::MaybeUninit::<SYSTEM_INFO>::uninit();
        // SAFETY: `GetSystemInfo` fills the whole structure and cannot fail.
        let info = unsafe {
            GetSystemInfo(info.as_mut_ptr());
            info.assume_init()
        };
        usize::try_from(info.dwPageSize).map_err(|_| AllocationFailure::PageUnknown)
    }

    /// Windows backs no block in large pages.
    pub(super) fn large_page() -> Result<Option<usize>, AllocationFailure> {
        Ok(None)
    }

    pub(super) fn fault_reclaim_pressure(_bytes: usize) -> Option<bool> {
        None
    }

    /// One committed allocation of `bytes`, reading zero, at the page:
    /// an allocation's own alignment covers it.
    pub(super) fn map(bytes: usize, align: usize) -> Result<NonNull<u8>, AllocationFailure> {
        assert_eq!(align, page()?, "a Windows block aligns to its page");
        let base = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        NonNull::new(base.cast()).ok_or(AllocationFailure::OutOfMemory)
    }

    pub(super) fn measure_large_page_backing(_ranges: &[(usize, usize, usize)]) -> super::LargePageBacking {
        unreachable!("only Linux reports large pages")
    }

    /// Make the committed `[base, base + bytes)` readable and executable.
    /// Windows enforces no branch-target landing pads.
    pub(super) unsafe fn seal_executable(base: NonNull<u8>, bytes: usize, _branch_targets: bool) -> std::io::Result<()> {
        let mut previous = 0;
        match unsafe { VirtualProtect(base.as_ptr().cast(), bytes, PAGE_EXECUTE_READ, &mut previous) } {
            0 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        }
    }

    /// Release a whole block, returning its pages at once.
    pub(super) unsafe fn unmap(base: NonNull<u8>, _bytes: usize) {
        unsafe { VirtualFree(base.as_ptr().cast(), 0, MEM_RELEASE) };
    }

    pub(super) struct SharedBacking(windows_sys::Win32::Foundation::HANDLE);

    impl Drop for SharedBacking {
        fn drop(&mut self) {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.0);
            }
        }
    }

    pub(super) fn allocate_shared(
        bytes: usize,
        _numa_node: Option<u32>,
    ) -> Option<(SharedBacking, NonNull<u8>, usize)> {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS,
        };

        let page = page().ok()?;
        let map_len = super::align_to_page(bytes, page)?;
        let len_u64 = u64::try_from(map_len).ok()?;
        let hi = (len_u64 >> 32) as u32;
        let lo = (len_u64 & 0xffff_ffff) as u32;
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                hi,
                lo,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            return None;
        }
        let backing = SharedBacking(handle);
        let view: MEMORY_MAPPED_VIEW_ADDRESS =
            unsafe { MapViewOfFile(backing.0, FILE_MAP_ALL_ACCESS, 0, 0, map_len) };
        let non_null = NonNull::new(view.Value.cast::<u8>())?;
        unsafe {
            std::ptr::write_bytes(non_null.as_ptr(), 0, map_len);
        }
        Some((backing, non_null, map_len))
    }

    pub(super) fn map_shared_alias(backing: &SharedBacking, len: usize) -> Option<NonNull<u8>> {
        use windows_sys::Win32::System::Memory::{
            FILE_MAP_ALL_ACCESS, MapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS,
        };
        let view: MEMORY_MAPPED_VIEW_ADDRESS =
            unsafe { MapViewOfFile(backing.0, FILE_MAP_ALL_ACCESS, 0, 0, len) };
        NonNull::new(view.Value.cast::<u8>())
    }

    pub(super) unsafe fn unmap_shared_view(base: NonNull<u8>, _bytes: usize) {
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: base.as_ptr().cast(),
            });
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// Environment marker set when this test binary re-executes itself in a
    /// single-threaded child process to observe `/proc/self/maps` around
    /// `host::map` with exclusive ownership of the process's virtual address
    /// space (no concurrent `libtest` workers, thread stacks, glibc arenas, or
    /// sibling `mmap` tests racing into the freshly unmapped alignment excess).
    const TRIM_CHECK_CHILD_ENV: &str = "SEISMIC_MEMORY_ISOLATED_MAP_TRIM_CHILD";

    /// Read every mapped `[start, end)` range of `/proc/self/maps` in address
    /// order into pre-allocated buffers so observing maps while `host::map` is
    /// live cannot itself trigger heap `mmap`s.
    fn read_mappings_into(raw: &mut String, out: &mut Vec<(usize, usize)>) {
        use std::io::Read;
        raw.clear();
        let mut file = std::fs::File::open("/proc/self/maps").expect("open /proc/self/maps");
        file.read_to_string(raw).expect("read /proc/self/maps");
        out.clear();
        for line in raw.lines() {
            if let Some((start, end)) = line.split_whitespace().next().and_then(|r| r.split_once('-')) {
                if let (Ok(s), Ok(e)) = (usize::from_str_radix(start, 16), usize::from_str_radix(end, 16)) {
                    out.push((s, e));
                }
            }
        }
    }

    /// Every mapped `[start, end)` range of `/proc/self/maps`, in address order.
    fn mappings() -> Vec<(usize, usize)> {
        let mut raw = String::new();
        let mut out = Vec::new();
        read_mappings_into(&mut raw, &mut out);
        out
    }

    /// Whether every address in `[lo, hi)` is covered by `maps` (sorted by start).
    fn covered(lo: usize, hi: usize, maps: &[(usize, usize)]) -> bool {
        let mut cursor = lo;
        for &(start, end) in maps {
            if end <= cursor {
                continue;
            }
            if start > cursor {
                return false;
            }
            cursor = end;
            if cursor >= hi {
                return true;
            }
        }
        cursor >= hi
    }

    /// Whether every address in `[lo, hi)` that is mapped in `after` was already
    /// mapped in `before`. Unlike asserting exact VMA bounds on `/proc/self/maps`,
    /// this remains valid when the kernel merges `[base, end)` with an adjacent
    /// pre-existing anonymous VMA (e.g. a glibc arena when `defrag = madvise`
    /// leaves `VM_HUGEPAGE` unset) and also catches untrimmed excess even when
    /// `madvise` splits the block into its own VMA.
    fn no_new_mapping_in(lo: usize, hi: usize, before: &[(usize, usize)], after: &[(usize, usize)]) -> bool {
        for &(start, end) in after {
            let s = start.max(lo);
            let e = end.min(hi);
            if s < e && !covered(s, e, before) {
                return false;
            }
        }
        true
    }

    /// Held by each test that reads the process's [`large_page_backing`],
    /// which every large-page block counts into: one at a time.
    fn counting() -> std::sync::MutexGuard<'static, ()> {
        static COUNTING: std::sync::Mutex<()> = std::sync::Mutex::new(());
        COUNTING.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Verify `host::map` itself trims the alignment excess on both sides,
    /// tolerating kernel VMA merging with any pre-existing adjacent anonymous
    /// mapping. Must run inside an isolated `--test-threads=1` child process
    /// so no concurrent thread can `mmap` into the freshly unmapped excess VA
    /// ranges between `host::map`'s `munmap` calls and the `/proc/self/maps`
    /// snapshot.
    fn assert_host_map_trims_excess(large: usize) {
        let page = host::page().unwrap();
        let pages = 3;
        let bytes = pages * large;
        let excess = large - page;

        // Warm up and over-allocate buffers so reading `/proc/self/maps` while
        // `raw` is live performs zero heap allocations (and therefore zero
        // glibc `mmap`s).
        let mut raw_text = String::with_capacity(64 * 1024);
        let mut before_map = Vec::with_capacity(1024);
        let mut during_map = Vec::with_capacity(1024);
        read_mappings_into(&mut raw_text, &mut before_map);
        raw_text.reserve(16 * 1024);
        during_map.reserve(before_map.len() + 64);

        // Hold allocations and spacers larger than `span = bytes + excess`
        // across probes so successive mappings cannot fit in prior trimmed
        // holes and land at distinct offsets modulo `large`:
        // - no spacer after an aligned block: `lead = excess`, `tail = 0`
        // - spacer `span + 3 * page`: `lead = page`, `tail = excess - page`
        // - spacer `span + 2 * page`: `lead = 0`, `tail = excess`
        // This deterministically exercises both leading and trailing trimming.
        let span = bytes + excess;
        let mut held: Vec<(NonNull<u8>, usize)> = Vec::with_capacity(8);
        for (probe, spacer_len) in [0, 0, span + 3 * page, span + 2 * page].into_iter().enumerate() {
            if spacer_len > 0 {
                let spacer = host::map(spacer_len, page).unwrap();
                held.push((spacer, spacer_len));
            }
            read_mappings_into(&mut raw_text, &mut before_map);
            let raw = host::map(bytes, large).unwrap();
            let raw_base = raw.as_ptr() as usize;
            let raw_end = raw_base + bytes;
            read_mappings_into(&mut raw_text, &mut during_map);

            assert_eq!(raw_base % large, 0, "probe {probe}: aligned to a large page");
            assert!(covered(raw_base, raw_end, &during_map), "probe {probe}: the whole mapping is present");
            assert!(
                no_new_mapping_in(raw_base.saturating_sub(excess), raw_base, &before_map, &during_map)
                    && no_new_mapping_in(raw_end, raw_end.saturating_add(excess), &before_map, &during_map),
                "probe {probe}: the excess is returned on both sides (base={raw_base:#x}, end={raw_end:#x}, excess={excess:#x})"
            );

            held.push((raw, bytes));
        }
        for (ptr, len) in held {
            unsafe { host::unmap(ptr, len) };
        }
    }

    /// A block of whole large pages lies at a large page, its excess
    /// returned on both sides, and each of its large pages is counted large or
    /// small, uncounted as it drops.
    #[test]
    fn large_page_blocks_are_aligned_trimmed_and_counted() {
        let Some(large) = large_page().unwrap() else {
            eprintln!("no large pages on this host");
            return;
        };
        if std::env::var_os(TRIM_CHECK_CHILD_ENV).is_some() {
            assert_host_map_trims_excess(large);
            return;
        }

        // Run the `/proc/self/maps` excess-trimming check in an isolated
        // single-threaded child process so concurrent test threads (`libtest`
        // workers, thread stacks, allocator arenas, or sibling `mmap` tests)
        // cannot race into the freshly unmapped alignment excess.
        let exe = std::env::current_exe().expect("current test binary path");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "tests::large_page_blocks_are_aligned_trimmed_and_counted",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(TRIM_CHECK_CHILD_ENV, "1")
            .output()
            .expect("spawn isolated child process for host::map trim check");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "isolated host::map trim verification failed (status={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );

        let _counting = counting();
        let pages = 3;
        let bytes = pages * large;
        let before = large_page_backing();
        let block = HostBlock::allocate(bytes as u64, PageSize::Large).unwrap();
        let base = block.base().as_ptr() as usize;
        assert_eq!(base % large, 0, "aligned to a large page");
        assert!(covered(base, base + bytes, &mappings()), "the whole block is mapped");
        let after = large_page_backing();
        let counted = (after.large_bytes - before.large_bytes) + (after.small_bytes - before.small_bytes);
        assert_eq!(counted, bytes as u64, "every large page is counted once");
        assert_eq!(block.large_pages().unwrap() as u64 * large as u64, after.large_bytes - before.large_bytes);
        // The pages read zero and take writes.
        unsafe {
            assert_eq!(*block.base().as_ptr().add(2 * large), 0);
            block.base().as_ptr().add(2 * large).write(7);
        }
        drop(block);
        assert_eq!(large_page_backing(), before, "a dropped block is uncounted");
    }

    #[test]
    fn no_new_mapping_in_tolerates_merged_vmas_and_catches_untrimmed_excess() {
        let base = 0x1000_0000usize;
        let bytes = 6usize << 20;
        let end = base + bytes;
        let excess = (2usize << 20) - 4096;
        let pre_right = (end, end + 0x21000);
        let pre_left = (base - 0x10000, base);

        // Pre-existing right VMA merged with `[base, end)`: no new mapping outside `[base, end)`.
        assert!(no_new_mapping_in(base - excess, base, &[pre_right], &[(base, pre_right.1)]));
        assert!(no_new_mapping_in(end, end + excess, &[pre_right], &[(base, pre_right.1)]));

        // Pre-existing left and right VMAs both merged with `[base, end)`.
        let both_before = [pre_left, pre_right];
        let both_after = [(pre_left.0, pre_right.1)];
        assert!(no_new_mapping_in(base - excess, base, &both_before, &both_after));
        assert!(no_new_mapping_in(end, end + excess, &both_before, &both_after));

        // Untrimmed left excess (merged into block VMA): rejected.
        assert!(!no_new_mapping_in(base - excess, base, &[], &[(base - 0x4000, end)]));

        // Untrimmed right excess (split into its own VMA by `madvise`): rejected.
        assert!(!no_new_mapping_in(end, end + excess, &[], &[(base, end), (end, end + 0x4000)]));
    }

    /// The transparent huge page size is `hpage_pmd_size`'s; where it is
    /// missing or refused, the PMD size: the page squared over an 8-byte
    /// page-table entry.
    #[test]
    fn a_missing_thp_size_is_the_pmd_size() {
        use std::io::{Error, ErrorKind};
        assert_eq!(host::thp_size(Ok("2097152\n".into()), 4096), 2 << 20);
        assert_eq!(host::thp_size(Err(Error::from(ErrorKind::NotFound)), 4096), 2 << 20);
        assert_eq!(host::thp_size(Err(Error::from(ErrorKind::PermissionDenied)), 16384), 32 << 20);
        assert_eq!(host::thp_size(Err(Error::from(ErrorKind::NotFound)), 65536), 512 << 20);
    }

    /// A block that is not whole large pages, or that asks for host pages,
    /// lies at the host page and counts nothing.
    #[test]
    fn small_blocks_count_nothing() {
        let _counting = counting();
        let page = host::page().unwrap();
        let large = large_page().unwrap().unwrap_or(page);
        for (bytes, pages) in [(page, PageSize::Large), (large, PageSize::Host)] {
            let before = large_page_backing();
            let block = HostBlock::allocate((4 * bytes) as u64, pages).unwrap();
            assert!(block.large_pages().is_none());
            assert_eq!(large_page_backing(), before);
        }
    }

    #[test]
    fn smaps_parser_counts_exact_split_and_merged_vmas() {
        let large = 2usize << 20;
        let smaps = "\
10000000-10600000 rw-p 00000000 00:00 0
Size:               6144 kB
AnonHugePages:      4096 kB
VmFlags: rd wr mr mw me ac hg sd
20000000-20200000 rw-p 00000000 00:00 0
Size:               2048 kB
AnonHugePages:      2048 kB
20200000-20400000 rw-p 00000000 00:00 0
Size:               2048 kB
AnonHugePages:         0 kB
30000000-30800000 rw-p 00000000 00:00 0
Size:               8192 kB
AnonHugePages:      8192 kB
";
        let l = large as u64;
        // Exact single VMA with 2 of 3 huge pages backed.
        assert_eq!(
            host::parse_smaps_large_pages_batch(smaps.as_bytes(), &[(0x1000_0000, 3 * large, large)]),
            LargePageBacking { large_bytes: 2 * l, small_bytes: l },
        );
        // Two split VMAs covering a 2-large-page block: 1 huge + 0 huge.
        assert_eq!(
            host::parse_smaps_large_pages_batch(smaps.as_bytes(), &[(0x2000_0000, 2 * large, large)]),
            LargePageBacking { large_bytes: l, small_bytes: l },
        );
        // Merged VMA twice as large as the block: proportionally attributed and never exceeds block's pages.
        assert_eq!(
            host::parse_smaps_large_pages_batch(smaps.as_bytes(), &[(0x3000_0000, 2 * large, large)]),
            LargePageBacking { large_bytes: 2 * l, small_bytes: 0 },
        );
        // Unmapped address range counts all pages as small.
        assert_eq!(
            host::parse_smaps_large_pages_batch(smaps.as_bytes(), &[(0x4000_0000, 2 * large, large)]),
            LargePageBacking { large_bytes: 0, small_bytes: 2 * l },
        );
        // Single-pass batch across all ranges, including two adjacent blocks sharing a merged VMA.
        assert_eq!(
            host::parse_smaps_large_pages_batch(
                smaps.as_bytes(),
                &[
                    (0x1000_0000, 3 * large, large),
                    (0x2000_0000, 2 * large, large),
                    (0x3000_0000, 2 * large, large),
                    (0x3040_0000, 2 * large, large),
                    (0x4000_0000, 2 * large, large),
                ],
            ),
            LargePageBacking { large_bytes: 7 * l, small_bytes: 4 * l },
        );
    }

    #[test]
    fn large_page_backing_tracks_multiple_live_blocks_and_drops_to_zero() {
        let _counting = counting();
        let Some(large) = large_page().unwrap() else {
            eprintln!("no large pages on this host");
            return;
        };
        let before = large_page_backing();
        let a = HostBlock::allocate((2 * large) as u64, PageSize::Large).unwrap();
        let b = HostBlock::allocate((3 * large) as u64, PageSize::Large).unwrap();
        let both = large_page_backing();
        let counted_both = (both.large_bytes - before.large_bytes) + (both.small_bytes - before.small_bytes);
        assert_eq!(counted_both, (5 * large) as u64, "both live blocks counted in one smaps pass");
        drop(a);
        let only_b = large_page_backing();
        let counted_b = (only_b.large_bytes - before.large_bytes) + (only_b.small_bytes - before.small_bytes);
        assert_eq!(counted_b, (3 * large) as u64, "dropping first block removes only its bytes");
        drop(b);
        assert_eq!(large_page_backing(), before, "dropping all blocks returns backing to baseline");
    }
}

#[cfg(test)]
mod thp_policy_tests {
    use super::{HugePageAdvice, ThpDefrag};

    #[test]
    fn thp_defrag_parser_maps_every_policy_to_non_blocking_advice() {
        assert_eq!(ThpDefrag::parse("[never]"), ThpDefrag::Never);
        assert_eq!(ThpDefrag::Never.advice(), HugePageAdvice::Prefer);

        assert_eq!(ThpDefrag::parse("[defer]"), ThpDefrag::Defer);
        assert_eq!(ThpDefrag::Defer.advice(), HugePageAdvice::Prefer);

        assert_eq!(ThpDefrag::parse("always defer defer+madvise [madvise] never\n"), ThpDefrag::Madvise);
        assert_eq!(ThpDefrag::Madvise.advice(), HugePageAdvice::Default);

        assert_eq!(ThpDefrag::parse("always defer [defer+madvise] madvise never"), ThpDefrag::DeferMadvise);
        assert_eq!(ThpDefrag::DeferMadvise.advice(), HugePageAdvice::Default);

        assert_eq!(ThpDefrag::parse("[always] defer defer+madvise madvise never"), ThpDefrag::Always);
        assert_eq!(ThpDefrag::Always.advice(), HugePageAdvice::Avoid);

        assert_eq!(ThpDefrag::parse(""), ThpDefrag::Unknown);
        assert_eq!(ThpDefrag::Unknown.advice(), HugePageAdvice::Default);
    }

    #[test]
    fn align_to_page_handles_arbitrary_page_sizes_and_overflow() {
        use super::{align_to_page, NumaAnonymousMapping};

        assert_eq!(align_to_page(0, 4096), None);
        assert_eq!(align_to_page(4096, 0), None);
        assert_eq!(align_to_page(1, 4096), Some(4096));
        assert_eq!(align_to_page(4096, 4096), Some(4096));
        assert_eq!(align_to_page(4097, 65536), Some(65536));
        assert_eq!(align_to_page(65536, 65536), Some(65536));
        assert_eq!(align_to_page(65537, 65536), Some(131072));
        assert_eq!(align_to_page(usize::MAX, 4096), None);
        assert_eq!(NumaAnonymousMapping::allocate_on_node(0, 0).map(|_| ()), None);
        assert_eq!(NumaAnonymousMapping::allocate_on_node(4096, 64).map(|_| ()), None);
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn shared_host_mapping_aliases_share_physical_pages() {
        use super::SharedHostMapping;

        assert!(SharedHostMapping::allocate(0, None).is_none());
        let shared = SharedHostMapping::allocate(512, None).expect("shared host mapping");
        assert!(shared.mapped_len() >= 4096);
        let alias = shared.map_alias().expect("shared alias");
        assert_ne!(shared.as_ptr(), alias.as_ptr(), "alias must have a distinct virtual address");
        assert_eq!(shared.mapped_len(), alias.mapped_len());

        // Writes through primary are immediately visible through alias and vice versa.
        unsafe {
            assert_eq!(std::ptr::read_volatile(shared.as_ptr().cast::<u32>()), 0);
            assert_eq!(std::ptr::read_volatile(alias.as_ptr().cast::<u32>()), 0);
            std::ptr::write_volatile(shared.as_ptr().cast::<u32>(), 0xDEAD_BEEF);
            assert_eq!(std::ptr::read_volatile(alias.as_ptr().cast::<u32>()), 0xDEAD_BEEF);
            std::ptr::write_volatile(alias.as_ptr().add(64).cast::<u32>(), 0xCAFE_BABE);
            assert_eq!(std::ptr::read_volatile(shared.as_ptr().add(64).cast::<u32>()), 0xCAFE_BABE);
        }
    }

    #[test]
    fn transient_buffer_uses_heap_below_threshold_and_os_pages_above() {
        use super::TransientBuffer;

        let empty = TransientBuffer::zeroed(0).unwrap();
        assert!(empty.is_empty());
        assert!(!empty.is_mapped());

        let mut small = TransientBuffer::zeroed(64 * 1024).unwrap();
        assert_eq!(small.len(), 64 * 1024);
        assert!(!small.is_mapped());
        assert!(small.iter().all(|&b| b == 0));
        small[0] = 0x11;
        small[64 * 1024 - 1] = 0x22;
        assert_eq!(small[0], 0x11);
        assert_eq!(small[64 * 1024 - 1], 0x22);

        let large_len = TransientBuffer::MMAP_THRESHOLD + 12345;
        let mut large = TransientBuffer::zeroed(large_len).unwrap();
        assert_eq!(large.len(), large_len);
        assert!(large.is_mapped());
        assert!(large.capacity() >= large_len);
        assert_eq!(large[0], 0);
        assert_eq!(large[large_len - 1], 0);
        for (i, byte) in large.iter_mut().enumerate() {
            *byte = (i.wrapping_mul(31).wrapping_add(7)) as u8;
        }
        for (i, &byte) in large.iter().enumerate() {
            assert_eq!(byte, (i.wrapping_mul(31).wrapping_add(7)) as u8);
        }
        drop(large);
    }

    #[test]
    fn transient_buffer_extend_promotes_and_grows_across_threshold() {
        use super::TransientBuffer;

        let mut buf = TransientBuffer::with_capacity(1024).unwrap();
        assert!(!buf.is_mapped());

        let half = TransientBuffer::MMAP_THRESHOLD / 2 + 37;
        let chunk_a = vec![0xAAu8; half];
        let chunk_b = vec![0x55u8; half];
        let chunk_c = vec![0x33u8; TransientBuffer::MMAP_THRESHOLD * 2];

        buf.extend_from_slice(&chunk_a).unwrap();
        assert!(!buf.is_mapped());
        assert_eq!(buf.len(), half);

        // Crossing MMAP_THRESHOLD promotes Heap -> Mapped seamlessly.
        buf.extend_from_slice(&chunk_b).unwrap();
        assert!(buf.is_mapped());
        assert_eq!(buf.len(), half * 2);
        assert!(buf[..half].iter().all(|&b| b == 0xAA));
        assert!(buf[half..].iter().all(|&b| b == 0x55));

        // Growing a Mapped buffer beyond its current mapping reallocates and unmaps cleanly.
        buf.extend_from_slice(&chunk_c).unwrap();
        assert!(buf.is_mapped());
        assert_eq!(buf.len(), half * 2 + chunk_c.len());
        assert!(buf[..half].iter().all(|&b| b == 0xAA));
        assert!(buf[half..half * 2].iter().all(|&b| b == 0x55));
        assert!(buf[half * 2..].iter().all(|&b| b == 0x33));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn transient_buffer_returns_physical_pages_immediately_on_macos() {
        use super::TransientBuffer;

        fn phys_footprint() -> u64 {
            const RUSAGE_INFO_V4: libc::c_int = 4;
            const PHYS_FOOTPRINT: usize = 2 + 7;
            unsafe extern "C" {
                fn proc_pid_rusage(
                    pid: libc::c_int,
                    flavor: libc::c_int,
                    buffer: *mut libc::c_void,
                ) -> libc::c_int;
            }
            let mut usage = [0u64; 2 + 35];
            let rc = unsafe {
                proc_pid_rusage(
                    std::process::id() as libc::c_int,
                    RUSAGE_INFO_V4,
                    usage.as_mut_ptr().cast(),
                )
            };
            assert_eq!(rc, 0, "proc_pid_rusage must succeed");
            usage[PHYS_FOOTPRINT]
        }

        const SIZE: usize = 64 << 20; // 64 MiB
        let before = phys_footprint();
        let mut buf = TransientBuffer::zeroed(SIZE).unwrap();
        assert!(buf.is_mapped());
        // Touch every 4 KiB page with non-zero data so XNU physically backs all 64 MiB.
        for offset in (0..SIZE).step_by(4096) {
            buf[offset] = ((offset >> 12) as u8).wrapping_add(1);
        }
        let during = phys_footprint();
        assert!(
            during >= before + (SIZE as u64 / 2),
            "expected phys_footprint to rise while 64 MiB buffer is live (before={before}, during={during})"
        );
        drop(buf);
        let after = phys_footprint();
        // Unmapping returns all 64 MiB immediately (allow small slack for parallel test threads).
        assert!(
            after + (SIZE as u64 / 2) <= during,
            "dropping 64 MiB TransientBuffer must return physical pages immediately on macOS (before={before}, during={during}, after={after})"
        );
    }

    #[test]
    fn fault_plan_falls_back_to_sequential_and_chunk_yield_under_reclaim_pressure() {
        use super::{FaultPlan, THROTTLED_RECLAIM_CHUNK_BYTES, fault_plan};

        const PAGE: usize = 4096;
        const BLOCK: usize = 64 << 20;

        // Abundant free RAM (`None`): fans out in parallel with no yields.
        assert_eq!(
            fault_plan(BLOCK, PAGE, 16, None),
            FaultPlan {
                threads: 16,
                yield_every_pages: None,
            }
        );

        // Low free RAM (`Some(false)`): single-threaded so faulting never
        // launches a multi-core direct-reclaim thundering herd.
        assert_eq!(
            fault_plan(BLOCK, PAGE, 16, Some(false)),
            FaultPlan {
                threads: 1,
                yield_every_pages: None,
            }
        );

        // Low free RAM + throttled shrinker (`Some(true)`, e.g. OpenZFS 2.1/2.2):
        // single-threaded with cooperative yields every 16 MiB chunk.
        assert_eq!(
            fault_plan(BLOCK, PAGE, 16, Some(true)),
            FaultPlan {
                threads: 1,
                yield_every_pages: Some(THROTTLED_RECLAIM_CHUNK_BYTES / PAGE),
            }
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_parse_mem_free_bytes_reads_meminfo_kib() {
        let meminfo = "MemTotal:       268435456 kB\nMemFree:         12345678 kB\nMemAvailable:   200000000 kB\n";
        assert_eq!(
            super::host::parse_mem_free_bytes(meminfo),
            Some(12_345_678u64 * 1024)
        );
        assert_eq!(super::host::parse_mem_free_bytes("MemTotal: 1024 kB\n"), None);
    }
}
