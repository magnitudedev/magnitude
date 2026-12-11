//! What a read lands in.

use std::ptr::NonNull;

/// Memory a read lands in: a stable region of bytes, whose alignment is its
/// base address's. A request holds each of its ranges' destinations
/// ([`crate::Range`]) until its last piece has ended, whatever becomes of
/// its handle, so a read into memory already freed has no expression.
///
/// # Safety
/// [`region`](Self::region) names the same bytes for the value's whole life,
/// and they are valid for writes while it lives.
pub unsafe trait Destination: Send + Sync {
    /// The region's first byte and its length.
    fn region(&self) -> (NonNull<u8>, usize);
}

/// Staging headroom needed beside any payload length so an arbitrary
/// unaligned file range `[offset, offset + length)` can land in an
/// [`crate::ALIGNMENT`]-aligned direct read without a bounce copy: up to
/// `ALIGNMENT - 1` leading bytes before `offset` and `ALIGNMENT - 1`
/// trailing bytes after `offset + length`.
pub const ALIGNED_HEADROOM: usize = 2 * crate::ALIGNMENT as usize;

/// 2 MiB hugepage size used for Linux staging/flight buffers to avoid 4 KiB
/// IOMMU/IOTLB thrashing during high-bandwidth NVMe `O_DIRECT` + GPU DMA.
pub const HUGEPAGE_SIZE: usize = 2 * 1024 * 1024;

/// Which hugepage mechanism backs a Linux `mmap`-allocated [`Buffer`].
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HugepageBacking {
    /// Explicit static 2 MiB hugepages (`MAP_HUGETLB`).
    Hugetlb,
    /// Transparent hugepages (`2 MiB`-aligned anonymous `mmap` + `MADV_HUGEPAGE`).
    Transparent,
}

/// How a [`Buffer`]'s memory was allocated, so [`Drop`] releases it with the
/// matching deallocator.
enum Backing {
    /// Standard heap allocation via `std::alloc::alloc_zeroed`.
    Heap(std::alloc::Layout),
    /// Anonymous `mmap` region on Linux (`MAP_HUGETLB` or 2 MiB-aligned THP).
    #[cfg(target_os = "linux")]
    Mmap {
        map_len: usize,
        hugepage: HugepageBacking,
    },
}

/// A heap or hugepage-backed destination: `length` bytes whose base address is
/// at least [`crate::ALIGNMENT`]-aligned (and [`HUGEPAGE_SIZE`]-aligned on
/// Linux for hugepage-backed allocations).
pub struct Buffer {
    base: NonNull<u8>,
    backing: Backing,
    length: usize,
}

// SAFETY: it owns its allocation; access to its bytes is governed by `&`/`&mut`
// and, for reads in flight, by [`Buffer::bytes`]'s contract.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

#[cfg(target_os = "linux")]
fn allocate_hugepage_linux(length: usize) -> Option<(NonNull<u8>, Backing)> {
    let map_len = length.max(1).checked_next_multiple_of(HUGEPAGE_SIZE)?;

    // 1. Try explicit 2 MiB static hugepages (`MAP_HUGETLB | MAP_HUGE_2MB`).
    // SAFETY: anonymous private mapping; kernel returns 2 MiB-aligned zeroed
    // memory on success or `MAP_FAILED` when static hugepages are unavailable.
    let hugetlb = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB | libc::MAP_HUGE_2MB,
            -1,
            0,
        )
    };
    if hugetlb != libc::MAP_FAILED {
        if let Some(base) = NonNull::new(hugetlb.cast::<u8>()) {
            if (base.as_ptr() as usize).is_multiple_of(HUGEPAGE_SIZE) {
                return Some((
                    base,
                    Backing::Mmap {
                        map_len,
                        hugepage: HugepageBacking::Hugetlb,
                    },
                ));
            }
        }
        // Unexpected alignment; unmap and fall through cleanly.
        // SAFETY: `hugetlb` was just returned by `mmap` with `map_len`.
        unsafe { libc::munmap(hugetlb, map_len) };
    }

    // 2. Fallback: over-map anonymous memory, trim unaligned prefix/suffix to
    //    guarantee exact 2 MiB alignment, and advise `MADV_HUGEPAGE` for THP.
    let over_len = map_len.checked_add(HUGEPAGE_SIZE)?;
    // SAFETY: anonymous private mapping of `over_len` bytes.
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            over_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return None;
    }
    let raw_addr = raw as usize;
    let aligned_addr = raw_addr.next_multiple_of(HUGEPAGE_SIZE);
    let prefix = aligned_addr - raw_addr;
    let suffix = (raw_addr + over_len) - (aligned_addr + map_len);
    if prefix > 0 {
        // SAFETY: `[raw, aligned_addr)` is a page-aligned prefix of the mapping.
        unsafe { libc::munmap(raw, prefix) };
    }
    if suffix > 0 {
        // SAFETY: `[aligned_addr + map_len, raw + over_len)` is a page-aligned suffix.
        unsafe { libc::munmap((aligned_addr + map_len) as *mut libc::c_void, suffix) };
    }
    let aligned_ptr = aligned_addr as *mut libc::c_void;
    // Best-effort THP hint; failure (e.g. THP disabled) still leaves a valid
    // 2 MiB-aligned zeroed mapping.
    // SAFETY: `[aligned_ptr, aligned_ptr + map_len)` is our valid mapping.
    unsafe {
        let _ = libc::madvise(aligned_ptr, map_len, libc::MADV_HUGEPAGE);
    }
    let base = NonNull::new(aligned_ptr.cast::<u8>())?;
    Some((
        base,
        Backing::Mmap {
            map_len,
            hugepage: HugepageBacking::Transparent,
        },
    ))
}

impl Buffer {
    fn alloc_heap(length: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(length.max(1), crate::ALIGNMENT as usize).expect("a buffer's layout");
        // SAFETY: the layout's size is nonzero.
        let base = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self { base, backing: Backing::Heap(layout), length }
    }

    pub fn new(length: usize) -> Self {
        #[cfg(target_os = "linux")]
        if length >= HUGEPAGE_SIZE {
            if let Some((base, backing)) = allocate_hugepage_linux(length) {
                return Self { base, backing, length };
            }
        }
        Self::alloc_heap(length)
    }

    /// Allocate a `2 MiB`-aligned hugepage-backed staging buffer on Linux
    /// (`MAP_HUGETLB` when available, falling back cleanly to `2 MiB`-aligned
    /// `mmap` + `madvise(MADV_HUGEPAGE)`), preserving the native platform
    /// aligned heap allocator on macOS (`16 KiB` UMA) and other platforms.
    pub fn new_hugepage(length: usize) -> Self {
        #[cfg(target_os = "linux")]
        if let Some((base, backing)) = allocate_hugepage_linux(length) {
            return Self { base, backing, length };
        }
        Self::alloc_heap(length)
    }

    /// A heap/staging destination with [`ALIGNED_HEADROOM`] extra bytes beyond
    /// `payload_length`, so any unaligned range of `payload_length` bytes
    /// lands directly via [`crate::AlignedRange`] with zero bounce copy.
    pub fn with_headroom(payload_length: usize) -> Self {
        Self::new(payload_length.checked_add(ALIGNED_HEADROOM).expect("buffer length with headroom overflow"))
    }

    /// Whether this buffer's base address is aligned to [`HUGEPAGE_SIZE`] (2 MiB).
    pub fn is_hugepage_aligned(&self) -> bool {
        (self.base.as_ptr() as usize).is_multiple_of(HUGEPAGE_SIZE)
    }

    /// Which Linux hugepage mechanism backs this buffer, or `None` if heap-backed.
    #[cfg(target_os = "linux")]
    pub fn hugepage_backing(&self) -> Option<HugepageBacking> {
        match self.backing {
            Backing::Mmap { hugepage, .. } => Some(hugepage),
            Backing::Heap(_) => None,
        }
    }

    /// Its length in bytes.
    pub fn len(&self) -> usize {
        self.length
    }

    /// Whether it holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Its bytes.
    ///
    /// # Safety
    /// No request that reads into it is in flight: each has ended
    /// ([`crate::Handle::wait`]).
    pub unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: `length` initialized bytes it owns, written by no read now.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr(), self.length) }
    }

    /// Its bytes, held alone.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `length` initialized bytes it owns, borrowed alone.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.length) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        match self.backing {
            Backing::Heap(layout) => {
                // SAFETY: allocated with this layout in `alloc_heap`.
                unsafe { std::alloc::dealloc(self.base.as_ptr(), layout) };
            }
            #[cfg(target_os = "linux")]
            Backing::Mmap { map_len, .. } => {
                // SAFETY: mapped with `map_len` (a multiple of `HUGEPAGE_SIZE`) in
                // `allocate_hugepage_linux`.
                unsafe { libc::munmap(self.base.as_ptr().cast(), map_len) };
            }
        }
    }
}

// SAFETY: its allocation never moves or changes length while it lives.
unsafe impl Destination for Buffer {
    fn region(&self) -> (NonNull<u8>, usize) {
        (self.base, self.length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_new_and_hugepage_alignment_and_zero_init() {
        let mut small = Buffer::new(4096);
        assert_eq!(small.len(), 4096);
        assert_eq!((small.region().0.as_ptr() as usize) % (crate::ALIGNMENT as usize), 0);
        assert!(small.bytes_mut().iter().all(|&b| b == 0));

        let mut hp_small = Buffer::new_hugepage(8192);
        assert_eq!(hp_small.len(), 8192);
        assert_eq!((hp_small.region().0.as_ptr() as usize) % (crate::ALIGNMENT as usize), 0);
        assert!(hp_small.bytes_mut().iter().all(|&b| b == 0));
        hp_small.bytes_mut()[0] = 0xAB;
        hp_small.bytes_mut()[8191] = 0xCD;
        assert_eq!(hp_small.bytes_mut()[0], 0xAB);
        assert_eq!(hp_small.bytes_mut()[8191], 0xCD);

        #[cfg(target_os = "linux")]
        {
            assert!(hp_small.is_hugepage_aligned(), "Linux new_hugepage must be 2 MiB aligned");
            assert!(hp_small.hugepage_backing().is_some());
        }

        let mut large = Buffer::new(HUGEPAGE_SIZE);
        assert_eq!(large.len(), HUGEPAGE_SIZE);
        assert_eq!((large.region().0.as_ptr() as usize) % (crate::ALIGNMENT as usize), 0);
        assert_eq!(large.bytes_mut()[0], 0);
        assert_eq!(large.bytes_mut()[HUGEPAGE_SIZE - 1], 0);
        large.bytes_mut()[0] = 0x11;
        large.bytes_mut()[HUGEPAGE_SIZE - 1] = 0x22;
        assert_eq!(large.bytes_mut()[0], 0x11);
        assert_eq!(large.bytes_mut()[HUGEPAGE_SIZE - 1], 0x22);

        #[cfg(target_os = "linux")]
        {
            assert!(large.is_hugepage_aligned(), "Linux 2 MiB Buffer::new must be 2 MiB aligned");
            assert!(large.hugepage_backing().is_some());
        }
    }

    #[test]
    fn buffer_new_hugepage_zero_len_does_not_panic() {
        let buf = Buffer::new_hugepage(0);
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
        #[cfg(target_os = "linux")]
        assert!(buf.is_hugepage_aligned());
    }
}
