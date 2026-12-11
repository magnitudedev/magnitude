//! Registered fixed-buffer table and staging-pool registry for Linux `io_uring`
//! `IORING_REGISTER_BUFFERS` / `IORING_OP_READ_FIXED`.
//!
//! Callers register long-lived staging/flight pool [`Destination`] regions via
//! [`register_staging_buffers`], receiving an RAII [`RegisteredBuffers`] guard.
//! On Linux `io_uring`, the ring thread synchronizes the registered table with
//! the kernel and dispatches reads landing inside any registered slice via
//! `IORING_OP_READ_FIXED`, falling back cleanly to `IORING_OP_READ` /
//! `IORING_OP_READV` for unregistered external buffers.

use crate::Destination;
use std::collections::BTreeMap;
#[cfg(any(target_os = "linux", test))]
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

/// Maximum number of `iovec` entries registered with `IORING_REGISTER_BUFFERS`
/// (matches Linux `UIO_MAXIOV`).
#[cfg(any(target_os = "linux", test))]
pub(crate) const MAX_REGISTERED_BUFFERS: usize = 1024;

/// A validated slice inside a buffer registered with `IORING_REGISTER_BUFFERS`,
/// ready for `IORING_OP_READ_FIXED`.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FixedSlice {
    /// Index in the registered `iovec` table (`IoUringSqe::buf_index`).
    pub(crate) buf_index: u16,
    /// Exact start address within the registered buffer (`IoUringSqe::addr`).
    pub(crate) addr: u64,
    /// Byte length to read (`IoUringSqe::len`).
    pub(crate) len: u32,
}

/// Dispatch decision for a single-buffer `io_uring` read.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadDispatch {
    /// Target slice lies wholly within a registered buffer; use `IORING_OP_READ_FIXED`.
    Fixed(FixedSlice),
    /// Target slice is unregistered (or exceeds `u32::MAX`); fall back to `IORING_OP_READ`.
    Unregistered,
}

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FixedEntry {
    start: usize,
    end: usize,
    buf_index: u16,
}

/// Sorted lookup table of registered buffer regions (`[start, end) -> buf_index`)
/// for `O(log N)` dispatch of `IORING_OP_READ_FIXED` vs `IORING_OP_READ`.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Debug, Default)]
pub(crate) struct FixedBufferTable {
    entries: Vec<FixedEntry>,
}

#[cfg(any(target_os = "linux", test))]
impl FixedBufferTable {
    /// Build a lookup table from the exact `(base, len)` regions passed to
    /// `IORING_REGISTER_BUFFERS`, preserving each region's original index as
    /// `buf_index`.
    pub(crate) fn from_regions(regions: &[(NonNull<u8>, usize)]) -> Self {
        let mut entries = Vec::with_capacity(regions.len().min(MAX_REGISTERED_BUFFERS));
        for (idx, &(base, len)) in regions.iter().take(MAX_REGISTERED_BUFFERS).enumerate() {
            if len == 0 {
                continue;
            }
            let start = base.as_ptr() as usize;
            let Some(end) = start.checked_add(len) else {
                continue;
            };
            entries.push(FixedEntry {
                start,
                end,
                buf_index: idx as u16,
            });
        }
        entries.sort_unstable_by_key(|e| (e.start, e.end));
        Self { entries }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Look up `[ptr, ptr + len)` in the registered table.
    pub(crate) fn lookup(&self, ptr: NonNull<u8>, len: usize) -> Option<FixedSlice> {
        if len == 0 || self.entries.is_empty() {
            return None;
        }
        let len_u32 = u32::try_from(len).ok()?;
        let start = ptr.as_ptr() as usize;
        let end = start.checked_add(len)?;
        // First index with `entry.start > start`.
        let idx = self.entries.partition_point(|e| e.start <= start);
        if idx == 0 {
            return None;
        }
        let entry = self.entries[idx - 1];
        if end <= entry.end {
            Some(FixedSlice {
                buf_index: entry.buf_index,
                addr: start as u64,
                len: len_u32,
            })
        } else {
            None
        }
    }

    /// Choose `IORING_OP_READ_FIXED` when `[ptr, ptr + len)` lies inside a
    /// registered buffer, or `Unregistered` (`IORING_OP_READ`) otherwise.
    pub(crate) fn dispatch(&self, ptr: NonNull<u8>, len: usize) -> ReadDispatch {
        match self.lookup(ptr, len) {
            Some(slice) => ReadDispatch::Fixed(slice),
            None => ReadDispatch::Unregistered,
        }
    }
}

/// Thread-safe registry of caller-owned staging pools currently registered for
/// `IORING_REGISTER_BUFFERS`.
#[derive(Default)]
pub(crate) struct FixedBufferRegistry {
    inner: Mutex<RegistryInner>,
}

#[derive(Default)]
struct RegistryInner {
    next_id: u64,
    generation: u64,
    groups: BTreeMap<u64, Vec<Arc<dyn Destination>>>,
}

impl FixedBufferRegistry {
    /// Register a group of staging [`Destination`]s, returning its handle ID.
    pub(crate) fn register(&self, buffers: Vec<Arc<dyn Destination>>) -> u64 {
        let mut inner = self.inner.lock().expect("fixed buffer registry");
        inner.next_id += 1;
        let id = inner.next_id;
        inner.generation += 1;
        inner.groups.insert(id, buffers);
        id
    }

    /// Unregister the group previously returned by [`Self::register`].
    pub(crate) fn unregister(&self, id: u64) {
        let mut inner = self.inner.lock().expect("fixed buffer registry");
        if inner.groups.remove(&id).is_some() {
            inner.generation += 1;
        }
    }

    /// Monotonic generation bumped on every registration or unregistration.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn generation(&self) -> u64 {
        self.inner.lock().expect("fixed buffer registry").generation
    }

    /// Snapshot `(generation, owners)` for kernel buffer registration.
    /// Holding the returned `Arc<dyn Destination>`s guarantees the underlying
    /// memory stays mapped and pinned until the ring unregisters them.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn snapshot(&self) -> (u64, Vec<Arc<dyn Destination>>) {
        let inner = self.inner.lock().expect("fixed buffer registry");
        let total: usize = inner.groups.values().map(Vec::len).sum();
        let mut owners = Vec::with_capacity(total);
        for group in inner.groups.values() {
            owners.extend(group.iter().cloned());
        }
        (inner.generation, owners)
    }
}

/// RAII registration of staging buffers with the read engine's `io_uring`
/// fixed-buffer table (`IORING_REGISTER_BUFFERS`).
///
/// While this guard is alive, direct `io_uring` reads landing inside any of the
/// registered [`Destination`] regions automatically use `IORING_OP_READ_FIXED`.
/// Dropping it schedules unregistration and releases the engine's references
/// once in-flight fixed reads complete.
///
/// On non-Linux platforms (or when `io_uring` is inactive), this is a
/// lightweight no-op that preserves the same RAII contract.
pub struct RegisteredBuffers {
    id: u64,
}

impl std::fmt::Debug for RegisteredBuffers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredBuffers").field("id", &self.id).finish()
    }
}

impl Drop for RegisteredBuffers {
    fn drop(&mut self) {
        super::engine::unregister_staging_buffers(self.id);
    }
}

/// Register staging/flight pool [`Destination`]s with the read engine for
/// Linux `io_uring` `IORING_REGISTER_BUFFERS` / `IORING_OP_READ_FIXED`.
pub fn register_staging_buffers(buffers: Vec<Arc<dyn Destination>>) -> RegisteredBuffers {
    let id = super::engine::register_staging_buffers_inner(buffers);
    RegisteredBuffers { id }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Buffer;

    #[test]
    fn fixed_table_lookup_and_dispatch_exact_subslice_and_boundaries() {
        let b0 = Buffer::new(64 * 1024);
        let b1 = Buffer::new(128 * 1024);
        let b2 = Buffer::new(64 * 1024);
        let unregistered = Buffer::new(64 * 1024);

        let regions = [b0.region(), b1.region(), b2.region()];
        let table = FixedBufferTable::from_regions(&regions);
        assert_eq!(table.len(), 3);

        // Exact full-buffer matches preserve original registration index even after sorting.
        for (expected_idx, &(base, len)) in regions.iter().enumerate() {
            assert_eq!(
                table.dispatch(base, len),
                ReadDispatch::Fixed(FixedSlice {
                    buf_index: expected_idx as u16,
                    addr: base.as_ptr() as u64,
                    len: len as u32,
                })
            );
        }

        // Interior sub-slice inside b1.
        let (b1_base, b1_len) = b1.region();
        // SAFETY: offset 4096 is strictly within b1.
        let sub_ptr = unsafe { NonNull::new_unchecked(b1_base.as_ptr().add(4096)) };
        assert_eq!(
            table.dispatch(sub_ptr, 8192),
            ReadDispatch::Fixed(FixedSlice {
                buf_index: 1,
                addr: sub_ptr.as_ptr() as u64,
                len: 8192,
            })
        );

        // Slice ending at exact end of b1 succeeds; 1 byte past end falls back to Unregistered.
        assert_eq!(
            table.dispatch(sub_ptr, b1_len - 4096),
            ReadDispatch::Fixed(FixedSlice {
                buf_index: 1,
                addr: sub_ptr.as_ptr() as u64,
                len: (b1_len - 4096) as u32,
            })
        );
        assert_eq!(table.dispatch(sub_ptr, b1_len - 4096 + 1), ReadDispatch::Unregistered);

        // Zero-length and unregistered external buffers fall back cleanly.
        assert_eq!(table.dispatch(b1_base, 0), ReadDispatch::Unregistered);
        let (unreg_base, unreg_len) = unregistered.region();
        assert_eq!(table.dispatch(unreg_base, unreg_len), ReadDispatch::Unregistered);

        // Overflowing length falls back cleanly.
        assert_eq!(table.dispatch(b1_base, usize::MAX), ReadDispatch::Unregistered);
    }

    #[test]
    fn fixed_table_handles_adjacent_regions_without_confusion() {
        // Slice one buffer into two adjacent registered regions.
        let slab = Buffer::new(128 * 1024);
        let (base, _) = slab.region();
        // SAFETY: `slab` is 128 KiB long.
        let mid = unsafe { NonNull::new_unchecked(base.as_ptr().add(64 * 1024)) };
        let table = FixedBufferTable::from_regions(&[(base, 64 * 1024), (mid, 64 * 1024)]);

        assert_eq!(
            table.dispatch(base, 64 * 1024),
            ReadDispatch::Fixed(FixedSlice {
                buf_index: 0,
                addr: base.as_ptr() as u64,
                len: 64 * 1024,
            })
        );
        assert_eq!(
            table.dispatch(mid, 64 * 1024),
            ReadDispatch::Fixed(FixedSlice {
                buf_index: 1,
                addr: mid.as_ptr() as u64,
                len: 64 * 1024,
            })
        );
        // Spanning across the boundary between two adjacent registered buffers must fall back.
        // SAFETY: 60 KiB offset + 8 KiB length is within `slab`.
        let straddle = unsafe { NonNull::new_unchecked(base.as_ptr().add(60 * 1024)) };
        assert_eq!(table.dispatch(straddle, 8 * 1024), ReadDispatch::Unregistered);
    }

    #[test]
    fn fixed_registry_tracks_generation_and_snapshot_lifecycle() {
        let registry = FixedBufferRegistry::default();
        assert_eq!(registry.generation(), 0);
        assert_eq!(registry.snapshot().1.len(), 0);

        let b0: Arc<dyn Destination> = Arc::new(Buffer::new_hugepage(64 * 1024));
        let b1: Arc<dyn Destination> = Arc::new(Buffer::new_hugepage(64 * 1024));

        let id_a = registry.register(vec![b0.clone()]);
        assert_eq!(registry.generation(), 1);
        let (gen_a, snap_a) = registry.snapshot();
        assert_eq!(gen_a, 1);
        assert_eq!(snap_a.len(), 1);

        let id_b = registry.register(vec![b1.clone()]);
        assert_eq!(registry.generation(), 2);
        let (gen_b, snap_b) = registry.snapshot();
        assert_eq!(gen_b, 2);
        assert_eq!(snap_b.len(), 2);

        registry.unregister(id_a);
        assert_eq!(registry.generation(), 3);
        let (gen_c, snap_c) = registry.snapshot();
        assert_eq!(gen_c, 3);
        assert_eq!(snap_c.len(), 1);
        assert_eq!(snap_c[0].region(), b1.region());

        registry.unregister(id_b);
        assert_eq!(registry.generation(), 4);
        assert!(registry.snapshot().1.is_empty());
    }
}
