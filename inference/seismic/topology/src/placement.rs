//! Buffer contracts and the one placement rule.
//!
//! A contract states what each agent may do with a buffer. [`place`] turns
//! a buffer's contract and an executor's kinds into the kinds the buffer is
//! allocated from, from storage attributes alone: it never branches on a
//! backend, vendor, driver or model, and reads no rate. It runs when a
//! revision is built, and a backend runs it over its own kinds for the
//! storage it allocates for itself.

use crate::kind::{HostReads, KindMemory, KindReport, Reach};

/// What each agent may do with a buffer, which sets the kinds it may lie in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Contract {
    /// Device work reads and writes it in bulk; the host never touches it.
    DeviceOnly,
    /// The host only writes it, and device work reads it: graph inputs,
    /// flight rings, record tables.
    Upload,
    /// The host and device work read and write it in bulk: staging, a host
    /// tier, a bank the host writes in place, outputs the host reads.
    Shared,
    /// The host and device work load and store it a coherent word at a time:
    /// timelines, park and answer words, maps, directories.
    Words,
}

impl Contract {
    /// How many contracts there are.
    pub const COUNT: usize = 4;
    /// Every contract, in declaration order.
    pub const ALL: [Self; Self::COUNT] =
        [Self::DeviceOnly, Self::Upload, Self::Shared, Self::Words];
}

/// A device-local heap of at most this many bytes that the host maps is a
/// window onto the device's memory (a BAR without ReBAR), which counts as
/// host RAM.
pub const WINDOW_BYTES: u64 = 256 << 20;

/// Where `kind` lies, in the order the rule prefers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Lies {
    /// In the device's own memory.
    Own,
    /// In host RAM.
    Host,
    /// In a small window onto the device's memory, which counts as host RAM
    /// and is spent after it.
    Window,
}

fn lies(kind: &KindReport) -> Lies {
    match kind.memory {
        KindMemory::DeviceMemory => Lies::Own,
        KindMemory::HostRam => Lies::Host,
        KindMemory::Heap { device_local, bytes, .. } => {
            match (
                device_local,
                kind.reach != Reach::Device && bytes <= WINDOW_BYTES,
            ) {
                (false, _) => Lies::Host,
                (true, true) => Lies::Window,
                (true, false) => Lies::Own,
            }
        }
    }
}

/// Whether `kind` lies in a small host-visible device-local BAR window
/// (`Lies::Window`), which counts as host RAM rather than the device's own
/// memory.
pub(crate) fn is_window(kind: &KindReport) -> bool {
    lies(kind) == Lies::Window
}

/// Whether `heap` is a secondary small host-visible device-local BAR window
/// heap: every kind on `heap` is [`Lies::Window`], and at least one non-window
/// kind exists elsewhere on the device. Such a heap aliases the primary
/// `DEVICE_LOCAL` carve-out (or host RAM) and is never placed into by
/// [`place`], so both topology capacity accounting (`reports.rs`) and Vulkan
/// `Allocation` (`device_info.rs`) exclude it regardless of whether the
/// primary `DEVICE_LOCAL` carve-out exceeds [`WINDOW_BYTES`] (e.g. 256 MiB
/// Ryzen 5 7530U APUs, Issue #539) or is larger (e.g. 12 GiB Radeon 780M,
/// Issue #458).
pub fn is_secondary_window_heap(kinds: &[KindReport], heap: usize) -> bool {
    if !kinds.iter().any(|kind| !is_window(kind)) {
        return false;
    }
    let mut saw_heap = false;
    for kind in kinds {
        if matches!(kind.memory, KindMemory::Heap { index, .. } if index == heap) {
            saw_heap = true;
            if !is_window(kind) {
                return false;
            }
        }
    }
    saw_heap
}

/// Whether `heap` participates in a unified (`memory_is_host`) device's usable
/// memory capacity and live budget: it backs at least one reported storage kind
/// (excluding empty heaps and protected/unusable-only heaps whose memory types
/// were omitted by the backend, e.g. Qualcomm Adreno X2-90 protected heap 1,
/// Issue #670) and is not a secondary small BAR window heap.
pub fn is_usable_unified_heap(kinds: &[KindReport], heap: usize) -> bool {
    let has_kind = kinds
        .iter()
        .any(|kind| matches!(kind.memory, KindMemory::Heap { index, .. } if index == heap));
    has_kind && !is_secondary_window_heap(kinds, heap)
}

/// Whether the contract's agents reach `kind`'s bytes as it requires. A
/// `DeviceOnly` buffer of a device whose memory is its own lies in that
/// memory. `Upload`, `Shared`, and `Words` require a coherent host mapping
/// (`Reach::Mapped { .. }`); [`place`] restricts `Shared` and `Words` to
/// [`HostReads::Cached`] whenever any cached kind is present, falling back to
/// coherent [`HostReads::Uncached`] only on devices without cached-coherent
/// memory (e.g., Intel Meteor Lake / Arrow Lake non-LLC ANV or single-heap
/// vGPUs).
fn reachable(
    kind: &KindReport,
    memory_is_host: bool,
    contract: Contract,
) -> bool {
    match contract {
        Contract::DeviceOnly => memory_is_host || lies(kind) == Lies::Own,
        Contract::Upload | Contract::Shared | Contract::Words => {
            matches!(kind.reach, Reach::Mapped { .. })
        }
    }
}

/// The identifiers of the kinds a buffer of `contract` is allocated from,
/// in order, among `kinds` of a device whose memory is the host's or its
/// own, on the heaps their memory names (none on another backend); an
/// allocation lands on the first with room. Empty when no kind is admitted.
///
/// 1. `Shared` and `Words` restrict to [`HostReads::Cached`] kinds whenever
///    any exist, falling back to coherent [`HostReads::Uncached`] only when
///    none exist.
/// 2. The least reach the contract needs: `DeviceOnly` takes kinds the host
///    cannot map first.
/// 3. Locality: normally the device's own memory first, then host RAM, then a
///    small window. On a discrete device (`!memory_is_host`) falling back to
///    uncached `Shared` or `Words`, host RAM is preferred over the device's
///    own memory (then a small window) so shared buffers stay in host RAM
///    when a host heap exists instead of occupying ReBAR VRAM.
/// 4. Ties keep the backend's order.
///
/// One kind is kept per memory: a device whose memory is its own has the
/// first, and one whose memory is the host's the first on each heap.
pub fn place(
    kinds: &[KindReport],
    memory_is_host: bool,
    contract: Contract,
) -> Vec<u32> {
    let mut placed = kinds
        .iter()
        .filter(|kind| reachable(kind, memory_is_host, contract))
        .collect::<Vec<_>>();
    let prefers_cached = matches!(contract, Contract::Shared | Contract::Words);
    let has_cached = prefers_cached
        && placed
            .iter()
            .any(|kind| kind.reach == Reach::Mapped { reads: HostReads::Cached });
    if has_cached {
        placed.retain(|kind| kind.reach == Reach::Mapped { reads: HostReads::Cached });
    }
    let uncached_discrete_shared = prefers_cached && !has_cached && !memory_is_host;
    placed.sort_by_key(|kind| {
        let locality = match (uncached_discrete_shared, lies(kind)) {
            (true, Lies::Host) => 0,
            (true, Lies::Own) => 1,
            (true, Lies::Window) => 2,
            (false, Lies::Own) => 0,
            (false, Lies::Host) => 1,
            (false, Lies::Window) => 2,
        };
        (
            contract == Contract::DeviceOnly && kind.reach != Reach::Device,
            locality,
        )
    });
    if !memory_is_host {
        placed.truncate(1);
    }
    if placed.iter().any(|kind| lies(kind) != Lies::Window) {
        placed.retain(|kind| lies(kind) != Lies::Window);
    }
    let mut memories = Vec::new();
    placed.retain(|kind| {
        let memory = match kind.memory {
            KindMemory::Heap { index, .. } => Some(index),
            KindMemory::DeviceMemory | KindMemory::HostRam => None,
        };
        let first = !memories.contains(&memory);
        memories.push(memory);
        first
    });
    placed.into_iter().map(|kind| kind.id).collect()
}

/// Whether `executor` on `topology` mirrors `Region::Upload` from pinned host
/// memory into device-local VRAM (`Contract::DeviceOnly`) before GPU kernels
/// read it: discrete CUDA GPUs (`BackendName::Cuda` whose physical device owns
/// discrete memory across PCIe, matching runtime `!service.memory_is_host()`).
pub fn mirrors_upload_to_device(
    topology: &crate::DeviceTopology,
    executor: &crate::Executor,
) -> bool {
    if executor.backend() != seismic_lang::registry::BackendName::Cuda {
        return false;
    }
    if topology
        .physical_device(executor.physical())
        .is_some_and(|physical| physical.memory() == crate::DeviceMemory::Host)
    {
        return false;
    }
    let host_ram = topology.host_ram().id();
    !executor.paths(Contract::DeviceOnly).iter().any(|id| {
        topology
            .access_path(*id)
            .expect("placement belongs to its topology")
            .store()
            == host_ram
    })
}
